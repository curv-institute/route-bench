#!/usr/bin/env python3
"""
ROUTE-Bench Evaluation Harness

Evaluates language models on the ROUTE-Bench benchmark with comprehensive metrics
for quality, routing, and long-context performance.
"""

import argparse
import json
import re
import os
from pathlib import Path
from dataclasses import dataclass, field
from typing import List, Dict, Any, Optional, Tuple
from collections import defaultdict
import numpy as np
import pandas as pd
from tqdm import tqdm

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer


@dataclass
class ModelOutput:
    """Parsed model output."""
    raw: str
    answer: Optional[str] = None
    evidence_docs: List[str] = field(default_factory=list)
    evidence_memory: List[str] = field(default_factory=list)
    tool_calls: List[Dict[str, str]] = field(default_factory=list)
    parse_success: bool = False


@dataclass
class ExampleResult:
    """Result for a single example."""
    example_id: str
    skill: str
    evidence_position: float

    # Ground truth
    gt_answer: str
    gt_evidence_docs: List[str]
    gt_evidence_memory: List[str]
    gt_tool_trace: List[Dict[str, str]]

    # Predictions
    pred_answer: Optional[str]
    pred_evidence_docs: List[str]
    pred_evidence_memory: List[str]
    pred_tool_calls: List[Dict[str, str]]

    # Metrics
    answer_correct: bool = False
    grounded_correct: bool = False
    tool_trace_correct: bool = False
    evidence_recall: float = 0.0
    tool_underuse: bool = False
    tool_overuse: bool = False


def parse_model_output(raw_output: str) -> ModelOutput:
    """
    Parse model output in expected format:
    FINAL: <answer>
    EVIDENCE: <doc_ids>, <mem_ids>
    TOOLS: <tool_calls or empty>
    """
    result = ModelOutput(raw=raw_output)

    # Extract FINAL answer
    final_match = re.search(r'FINAL:\s*(.+?)(?:\n|EVIDENCE:|TOOLS:|$)', raw_output, re.IGNORECASE | re.DOTALL)
    if final_match:
        result.answer = final_match.group(1).strip()

    # Extract EVIDENCE
    evidence_match = re.search(r'EVIDENCE:\s*(.+?)(?:\n|TOOLS:|$)', raw_output, re.IGNORECASE | re.DOTALL)
    if evidence_match:
        evidence_str = evidence_match.group(1).strip()
        # Parse doc IDs (D###)
        doc_ids = re.findall(r'D\d+', evidence_str)
        result.evidence_docs = doc_ids
        # Parse memory IDs (M###)
        mem_ids = re.findall(r'M\d+', evidence_str)
        result.evidence_memory = mem_ids

    # Extract TOOLS
    tools_match = re.search(r'TOOLS:\s*(.+?)$', raw_output, re.IGNORECASE | re.DOTALL)
    if tools_match:
        tools_str = tools_match.group(1).strip()
        if tools_str.lower() not in ['none', 'empty', '', 'n/a']:
            # Parse tool calls: tool_name(args) -> result
            tool_matches = re.findall(r'(\w+)\(([^)]*)\)\s*(?:->|=)\s*([^\n,]+)', tools_str)
            for tool, args, result_val in tool_matches:
                result.tool_calls.append({
                    "tool": tool,
                    "args": args.strip(),
                    "result": result_val.strip()
                })

    result.parse_success = result.answer is not None
    return result


def normalize_answer(answer: str) -> str:
    """Normalize answer for comparison."""
    if answer is None:
        return ""
    # Lowercase, strip whitespace and punctuation
    answer = answer.lower().strip()
    answer = re.sub(r'[^\w\s.-]', '', answer)
    answer = re.sub(r'\s+', ' ', answer)
    return answer


def answers_match(pred: Optional[str], gt: str) -> bool:
    """Check if predicted answer matches ground truth."""
    if pred is None:
        return False
    pred_norm = normalize_answer(pred)
    gt_norm = normalize_answer(gt)

    # Exact match
    if pred_norm == gt_norm:
        return True

    # Check if GT is contained in prediction (for longer answers)
    if gt_norm in pred_norm:
        return True

    # Numeric comparison (handle formatting differences)
    try:
        pred_num = float(re.sub(r'[^\d.-]', '', pred_norm))
        gt_num = float(re.sub(r'[^\d.-]', '', gt_norm))
        if abs(pred_num - gt_num) < 0.01:
            return True
    except (ValueError, AttributeError):
        pass

    return False


def compute_evidence_recall(pred_docs: List[str], pred_mem: List[str],
                           gt_docs: List[str], gt_mem: List[str]) -> float:
    """Compute recall of evidence citations."""
    gt_evidence = set(gt_docs + gt_mem)
    if not gt_evidence:
        return 1.0  # No evidence required

    pred_evidence = set(pred_docs + pred_mem)
    correct = len(gt_evidence & pred_evidence)
    return correct / len(gt_evidence)


def tool_traces_match(pred_tools: List[Dict], gt_tools: List[Dict]) -> bool:
    """Check if tool traces match."""
    if len(pred_tools) != len(gt_tools):
        return False

    if not gt_tools:
        return True

    # Check each tool call
    for gt_tool in gt_tools:
        found_match = False
        for pred_tool in pred_tools:
            if (pred_tool.get("tool", "").lower() == gt_tool.get("tool", "").lower() and
                normalize_answer(pred_tool.get("result", "")) == normalize_answer(gt_tool.get("result", ""))):
                found_match = True
                break
        if not found_match:
            return False

    return True


class RouteBenchEvaluator:
    """Main evaluation class for ROUTE-Bench."""

    def __init__(self, model_name: str, variant: str = "baseline",
                 device: str = "cuda", dtype: torch.dtype = torch.float16):
        self.model_name = model_name
        self.variant = variant
        self.device = device
        self.dtype = dtype

        print(f"Loading model: {model_name}")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name, trust_remote_code=True)
        self.model = AutoModelForCausalLM.from_pretrained(
            model_name,
            torch_dtype=dtype,
            device_map="auto",
            trust_remote_code=True
        )

        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        self.results: List[ExampleResult] = []

    def build_prompt(self, context: str, query: str) -> str:
        """Build prompt with variant-specific instructions."""
        base_prompt = f"""You are evaluating a routing benchmark. Given the context below, answer the query.

{context}

Instructions:
1. Find the relevant evidence in DOCUMENTS and MEMORY
2. Use TOOLS if computation is needed
3. Respond in this exact format:

FINAL: <your answer>
EVIDENCE: <list document IDs like D001, D002 and memory IDs like M001, M002>
TOOLS: <list any tool calls as tool_name(args) -> result, or 'none' if no tools used>

"""

        if self.variant == "baseline":
            # Standard prompt
            pass
        elif self.variant == "hard_constrained":
            # Add strict formatting constraints (mHC-style)
            base_prompt += """
CRITICAL: You MUST cite exactly one document and one memory entry.
CRITICAL: You MUST use a tool if any computation is required.
CRITICAL: Follow the output format EXACTLY with no additional text.
"""
        elif self.variant == "applied_gain":
            # Add adaptive routing guidance
            base_prompt += """
ROUTING GUIDANCE:
- Prioritize evidence closer to the query position for relevance
- Use tools only when the query explicitly requires computation
- Weight document evidence higher for factual queries
- Weight memory evidence higher for lookup queries
- Adapt your routing based on query type and evidence distribution
"""

        return base_prompt

    @torch.no_grad()
    def generate(self, prompt: str, max_new_tokens: int = 256) -> str:
        """Generate model output."""
        inputs = self.tokenizer(prompt, return_tensors="pt", truncation=True,
                               max_length=8192 - max_new_tokens)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}

        outputs = self.model.generate(
            **inputs,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            pad_token_id=self.tokenizer.pad_token_id,
            eos_token_id=self.tokenizer.eos_token_id,
        )

        # Decode only new tokens
        generated = outputs[0][inputs['input_ids'].shape[1]:]
        return self.tokenizer.decode(generated, skip_special_tokens=True)

    def evaluate_example(self, example: Dict[str, Any]) -> ExampleResult:
        """Evaluate a single example."""
        prompt = self.build_prompt(example["context"], example["query"])
        raw_output = self.generate(prompt)
        parsed = parse_model_output(raw_output)

        # Compute metrics
        answer_correct = answers_match(parsed.answer, example["answer"])
        evidence_recall = compute_evidence_recall(
            parsed.evidence_docs, parsed.evidence_memory,
            example["evidence_docs"], example["evidence_memory"]
        )
        grounded_correct = answer_correct and evidence_recall >= 1.0
        tool_trace_correct = tool_traces_match(parsed.tool_calls, example["tool_trace"])

        # Tool usage analysis
        requires_tools = len(example["tool_trace"]) > 0
        used_tools = len(parsed.tool_calls) > 0
        tool_underuse = requires_tools and not used_tools
        tool_overuse = not requires_tools and used_tools

        return ExampleResult(
            example_id=example["id"],
            skill=example["skill"],
            evidence_position=example["evidence_position"],
            gt_answer=example["answer"],
            gt_evidence_docs=example["evidence_docs"],
            gt_evidence_memory=example["evidence_memory"],
            gt_tool_trace=example["tool_trace"],
            pred_answer=parsed.answer,
            pred_evidence_docs=parsed.evidence_docs,
            pred_evidence_memory=parsed.evidence_memory,
            pred_tool_calls=parsed.tool_calls,
            answer_correct=answer_correct,
            grounded_correct=grounded_correct,
            tool_trace_correct=tool_trace_correct,
            evidence_recall=evidence_recall,
            tool_underuse=tool_underuse,
            tool_overuse=tool_overuse
        )

    def evaluate_dataset(self, data_path: str, limit: Optional[int] = None) -> None:
        """Evaluate full dataset."""
        examples = []
        with open(data_path, 'r') as f:
            for line in f:
                examples.append(json.loads(line))

        if limit:
            examples = examples[:limit]

        print(f"Evaluating {len(examples)} examples with variant '{self.variant}'...")

        self.results = []
        for example in tqdm(examples, desc="Evaluating"):
            result = self.evaluate_example(example)
            self.results.append(result)

    def compute_metrics(self) -> Dict[str, Any]:
        """Compute aggregate metrics."""
        if not self.results:
            return {}

        metrics = {}

        # Quality metrics
        metrics["AnswerAcc"] = np.mean([r.answer_correct for r in self.results])
        metrics["GroundedAcc"] = np.mean([r.grounded_correct for r in self.results])
        metrics["ToolTraceAcc"] = np.mean([r.tool_trace_correct for r in self.results])

        # Routing metrics
        metrics["EvidenceRecall"] = np.mean([r.evidence_recall for r in self.results])

        tool_required = [r for r in self.results if r.gt_tool_trace]
        tool_not_required = [r for r in self.results if not r.gt_tool_trace]

        if tool_required:
            metrics["ToolUnderuseRate"] = np.mean([r.tool_underuse for r in tool_required])
        else:
            metrics["ToolUnderuseRate"] = 0.0

        if tool_not_required:
            metrics["ToolOveruseRate"] = np.mean([r.tool_overuse for r in tool_not_required])
        else:
            metrics["ToolOveruseRate"] = 0.0

        # Long-context metrics (accuracy by position bin)
        position_bins = [(0.0, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8), (0.8, 1.0)]
        acc_by_position = {}
        for low, high in position_bins:
            bin_results = [r for r in self.results if low <= r.evidence_position < high]
            if bin_results:
                acc_by_position[f"Acc@{low:.1f}-{high:.1f}"] = np.mean([r.answer_correct for r in bin_results])
        metrics["AccByPosition"] = acc_by_position

        # Degradation slope (linear regression of accuracy vs position)
        positions = [r.evidence_position for r in self.results]
        accuracies = [float(r.answer_correct) for r in self.results]
        if len(set(positions)) > 1:
            slope, intercept = np.polyfit(positions, accuracies, 1)
            metrics["DegradationSlope"] = slope
        else:
            metrics["DegradationSlope"] = 0.0

        # Skill-level metrics
        skill_metrics = {}
        skills = set(r.skill for r in self.results)
        for skill in skills:
            skill_results = [r for r in self.results if r.skill == skill]
            skill_metrics[skill] = {
                "AnswerAcc": np.mean([r.answer_correct for r in skill_results]),
                "GroundedAcc": np.mean([r.grounded_correct for r in skill_results]),
                "EvidenceRecall": np.mean([r.evidence_recall for r in skill_results]),
                "Count": len(skill_results)
            }
        metrics["BySkill"] = skill_metrics

        return metrics

    def save_results(self, output_dir: str) -> None:
        """Save results to files."""
        output_path = Path(output_dir)
        output_path.mkdir(parents=True, exist_ok=True)

        # Save detailed results
        results_data = []
        for r in self.results:
            results_data.append({
                "id": r.example_id,
                "skill": r.skill,
                "evidence_position": r.evidence_position,
                "answer_correct": r.answer_correct,
                "grounded_correct": r.grounded_correct,
                "tool_trace_correct": r.tool_trace_correct,
                "evidence_recall": r.evidence_recall,
                "tool_underuse": r.tool_underuse,
                "tool_overuse": r.tool_overuse,
                "pred_answer": r.pred_answer,
                "gt_answer": r.gt_answer
            })

        df = pd.DataFrame(results_data)
        df.to_csv(output_path / f"detailed_results_{self.variant}.csv", index=False)

        # Save aggregate metrics
        metrics = self.compute_metrics()
        with open(output_path / f"metrics_{self.variant}.json", 'w') as f:
            json.dump(metrics, f, indent=2)

        # Print summary
        print(f"\n=== Results for {self.variant} ===")
        print(f"AnswerAcc: {metrics['AnswerAcc']:.3f}")
        print(f"GroundedAcc: {metrics['GroundedAcc']:.3f}")
        print(f"ToolTraceAcc: {metrics['ToolTraceAcc']:.3f}")
        print(f"EvidenceRecall: {metrics['EvidenceRecall']:.3f}")
        print(f"ToolUnderuseRate: {metrics['ToolUnderuseRate']:.3f}")
        print(f"ToolOveruseRate: {metrics['ToolOveruseRate']:.3f}")
        print(f"DegradationSlope: {metrics['DegradationSlope']:.4f}")
        print("\nAccuracy by position:")
        for pos, acc in metrics['AccByPosition'].items():
            print(f"  {pos}: {acc:.3f}")
        print("\nAccuracy by skill:")
        for skill, sm in metrics['BySkill'].items():
            print(f"  {skill}: {sm['AnswerAcc']:.3f} (n={sm['Count']})")


def run_ablation_study(evaluator: RouteBenchEvaluator, data_path: str,
                      output_dir: str, n_examples: int = 200) -> Dict[str, Any]:
    """Run ablation studies (tools ablated, memory ablated)."""
    results = {}

    # Load examples
    examples = []
    with open(data_path, 'r') as f:
        for line in f:
            examples.append(json.loads(line))

    # Tools ablation: remove tools from context
    print("\n=== Tools Ablation ===")
    tools_ablated_results = []
    for example in tqdm(examples[:n_examples], desc="Tools ablated"):
        # Modify context to remove tools section
        modified_context = re.sub(
            r'=== AVAILABLE TOOLS ===.*?(?===|$)',
            '=== AVAILABLE TOOLS ===\nNo tools available.\n',
            example["context"],
            flags=re.DOTALL
        )
        modified_example = {**example, "context": modified_context}
        result = evaluator.evaluate_example(modified_example)
        tools_ablated_results.append(result)

    results["tools_ablated"] = {
        "AnswerAcc": np.mean([r.answer_correct for r in tools_ablated_results]),
        "GroundedAcc": np.mean([r.grounded_correct for r in tools_ablated_results])
    }

    # Memory ablation: remove memory from context
    print("\n=== Memory Ablation ===")
    memory_ablated_results = []
    for example in tqdm(examples[:n_examples], desc="Memory ablated"):
        # Modify context to remove memory section
        modified_context = re.sub(
            r'=== MEMORY ===.*?(?===|$)',
            '=== MEMORY ===\nNo memory entries.\n',
            example["context"],
            flags=re.DOTALL
        )
        modified_example = {**example, "context": modified_context}
        result = evaluator.evaluate_example(modified_example)
        memory_ablated_results.append(result)

    results["memory_ablated"] = {
        "AnswerAcc": np.mean([r.answer_correct for r in memory_ablated_results]),
        "GroundedAcc": np.mean([r.grounded_correct for r in memory_ablated_results])
    }

    # Save ablation results
    output_path = Path(output_dir)
    with open(output_path / f"ablation_{evaluator.variant}.json", 'w') as f:
        json.dump(results, f, indent=2)

    print(f"\nAblation Results ({evaluator.variant}):")
    print(f"  Tools ablated: AnswerAcc={results['tools_ablated']['AnswerAcc']:.3f}")
    print(f"  Memory ablated: AnswerAcc={results['memory_ablated']['AnswerAcc']:.3f}")

    return results


def main():
    parser = argparse.ArgumentParser(description="ROUTE-Bench Evaluation")
    parser.add_argument("--data", type=str, required=True, help="Path to evaluation JSONL")
    parser.add_argument("--model", type=str, required=True, help="HuggingFace model name")
    parser.add_argument("--variant", type=str, choices=["baseline", "hard_constrained", "applied_gain"],
                       default="baseline", help="Model variant")
    parser.add_argument("--output", type=str, default="results/", help="Output directory")
    parser.add_argument("--limit", type=int, default=None, help="Limit number of examples")
    parser.add_argument("--run-ablation", action="store_true", help="Run ablation studies")
    parser.add_argument("--ablation-n", type=int, default=200, help="Examples for ablation")
    parser.add_argument("--device", type=str, default="cuda", help="Device")
    parser.add_argument("--dtype", type=str, default="float16",
                       choices=["float16", "bfloat16", "float32"], help="Data type")

    args = parser.parse_args()

    dtype_map = {
        "float16": torch.float16,
        "bfloat16": torch.bfloat16,
        "float32": torch.float32
    }

    evaluator = RouteBenchEvaluator(
        model_name=args.model,
        variant=args.variant,
        device=args.device,
        dtype=dtype_map[args.dtype]
    )

    # Run main evaluation
    evaluator.evaluate_dataset(args.data, limit=args.limit)
    evaluator.save_results(args.output)

    # Run ablations if requested
    if args.run_ablation:
        run_ablation_study(evaluator, args.data, args.output, args.ablation_n)


if __name__ == "__main__":
    main()
