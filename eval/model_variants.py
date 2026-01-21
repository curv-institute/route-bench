#!/usr/bin/env python3
"""
Model Variants for ROUTE-Bench

Implements three control strategies:
1. Baseline: Standard inference
2. Hard-constrained (mHC-style): Strict output format enforcement
3. Applied-gain control: Adaptive attention scaling based on routing signals
"""

import torch
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
import re
import math


class AttentionController:
    """
    Implements applied-gain control for attention routing.

    The controller modulates attention weights based on:
    - Query-key relevance signals
    - Position-based evidence priors
    - Tool-use detection signals
    """

    def __init__(self, config: Optional[Dict[str, Any]] = None):
        self.config = config or {}
        self.gain_scale = self.config.get("gain_scale", 1.5)
        self.position_decay = self.config.get("position_decay", 0.1)
        self.evidence_boost = self.config.get("evidence_boost", 2.0)

    def compute_position_weights(self, seq_len: int, query_pos: int) -> torch.Tensor:
        """
        Compute position-based attention weights.
        Implements a soft decay that still allows long-range attention.
        """
        positions = torch.arange(seq_len, dtype=torch.float32)
        # Relative position from query
        rel_pos = torch.abs(positions - query_pos)
        # Soft exponential decay
        weights = torch.exp(-self.position_decay * rel_pos / seq_len)
        return weights

    def detect_evidence_tokens(self, input_ids: torch.Tensor,
                               tokenizer: Any) -> torch.Tensor:
        """
        Detect tokens likely to be evidence markers (D###, M###).
        Returns a mask of evidence positions.
        """
        # Decode tokens and find evidence patterns
        tokens = tokenizer.convert_ids_to_tokens(input_ids[0])
        evidence_mask = torch.zeros(len(tokens), dtype=torch.float32)

        # Look for document/memory ID patterns
        text = tokenizer.decode(input_ids[0])
        for match in re.finditer(r'\[(D\d+|M\d+)\]', text):
            # Find approximate token positions
            start_char = match.start()
            # Rough mapping: assume ~4 chars per token
            approx_pos = start_char // 4
            if approx_pos < len(evidence_mask):
                # Boost attention for evidence markers
                window = min(10, len(evidence_mask) - approx_pos)
                evidence_mask[approx_pos:approx_pos + window] = self.evidence_boost

        return evidence_mask

    def apply_gain_control(self, attention_weights: torch.Tensor,
                           input_ids: torch.Tensor,
                           tokenizer: Any,
                           layer_idx: int) -> torch.Tensor:
        """
        Apply gain control to attention weights.

        Args:
            attention_weights: [batch, heads, seq_len, seq_len]
            input_ids: [batch, seq_len]
            tokenizer: Model tokenizer
            layer_idx: Current layer index

        Returns:
            Modified attention weights
        """
        batch_size, num_heads, seq_len, _ = attention_weights.shape

        # Layer-dependent gain (stronger in middle layers)
        layer_gain = self.gain_scale * math.sin(math.pi * layer_idx / 32)

        # Evidence-based modulation
        evidence_mask = self.detect_evidence_tokens(input_ids, tokenizer)
        evidence_mask = evidence_mask.to(attention_weights.device)

        # Apply evidence boost to attention
        # Broadcast: [seq_len] -> [1, 1, 1, seq_len]
        evidence_weights = 1.0 + evidence_mask.view(1, 1, 1, -1)

        # Scale attention weights
        modified_weights = attention_weights * evidence_weights

        # Renormalize
        modified_weights = modified_weights / (modified_weights.sum(dim=-1, keepdim=True) + 1e-9)

        return modified_weights


class HardConstraintEnforcer:
    """
    Enforces hard constraints on model outputs (mHC-style).

    Ensures outputs follow strict format:
    - Exactly one document citation
    - Exactly one memory citation
    - Tool use when computation detected
    """

    def __init__(self):
        self.computation_keywords = [
            "calculate", "compute", "sum", "multiply", "divide", "add",
            "subtract", "total", "difference", "product", "quotient",
            "convert", "date", "days"
        ]

    def requires_tool(self, query: str) -> bool:
        """Detect if query requires tool use."""
        query_lower = query.lower()
        return any(kw in query_lower for kw in self.computation_keywords)

    def enforce_format(self, raw_output: str, query: str) -> str:
        """
        Post-process output to enforce format constraints.
        """
        lines = raw_output.strip().split('\n')
        result_parts = {
            "FINAL": None,
            "EVIDENCE": None,
            "TOOLS": None
        }

        for line in lines:
            for key in result_parts:
                if line.upper().startswith(key + ":"):
                    result_parts[key] = line.split(":", 1)[1].strip()

        # Enforce evidence format
        if result_parts["EVIDENCE"]:
            docs = re.findall(r'D\d+', result_parts["EVIDENCE"])
            mems = re.findall(r'M\d+', result_parts["EVIDENCE"])
            # Keep only first of each if multiple
            docs = docs[:1] if docs else ["D001"]
            mems = mems[:1] if mems else ["M001"]
            result_parts["EVIDENCE"] = f"{', '.join(docs)}, {', '.join(mems)}"
        else:
            result_parts["EVIDENCE"] = "D001, M001"

        # Enforce tool use if required
        if self.requires_tool(query) and (not result_parts["TOOLS"] or
                                          result_parts["TOOLS"].lower() in ['none', '']):
            result_parts["TOOLS"] = "calculator(unknown) -> unknown"

        # Reconstruct output
        output = f"FINAL: {result_parts['FINAL'] or 'unknown'}\n"
        output += f"EVIDENCE: {result_parts['EVIDENCE']}\n"
        output += f"TOOLS: {result_parts['TOOLS'] or 'none'}"

        return output


class VariantManager:
    """
    Manages different model variants for evaluation.
    """

    def __init__(self, variant: str, model: Any, tokenizer: Any):
        self.variant = variant
        self.model = model
        self.tokenizer = tokenizer

        if variant == "applied_gain":
            self.controller = AttentionController()
        elif variant == "hard_constrained":
            self.enforcer = HardConstraintEnforcer()
        else:
            self.controller = None
            self.enforcer = None

    def get_prompt_modifier(self) -> str:
        """Get variant-specific prompt additions."""
        if self.variant == "baseline":
            return ""
        elif self.variant == "hard_constrained":
            return """
CRITICAL CONSTRAINTS:
- You MUST cite exactly ONE document (D###) and ONE memory entry (M###)
- You MUST use a tool if any calculation is required
- Follow the exact output format with no deviations
"""
        elif self.variant == "applied_gain":
            return """
ROUTING STRATEGY:
- Scan all documents to identify the most relevant evidence
- Check memory for complementary information
- Use tools only when explicit computation is needed
- Prioritize precision over recall in evidence citation
"""
        return ""

    def post_process_output(self, raw_output: str, query: str) -> str:
        """Apply variant-specific post-processing."""
        if self.variant == "hard_constrained" and self.enforcer:
            return self.enforcer.enforce_format(raw_output, query)
        return raw_output


def create_variant_hooks(variant: str, model: Any, tokenizer: Any) -> Dict[str, Any]:
    """
    Create hooks for variant-specific behavior.

    Returns dict with:
    - prompt_modifier: str to append to prompts
    - attention_hook: optional function to modify attention
    - output_processor: function to post-process outputs
    """
    manager = VariantManager(variant, model, tokenizer)

    hooks = {
        "prompt_modifier": manager.get_prompt_modifier(),
        "output_processor": manager.post_process_output,
    }

    if variant == "applied_gain":
        hooks["attention_hook"] = manager.controller.apply_gain_control

    return hooks


# MoE-specific metrics (for models with mixture-of-experts)
class MoEAnalyzer:
    """
    Analyzes MoE routing patterns for expert specialization metrics.
    """

    def __init__(self):
        self.expert_activations = []
        self.skill_expert_map = {}

    def record_activation(self, expert_idx: int, skill: str, layer: int):
        """Record which expert was activated for which skill."""
        self.expert_activations.append({
            "expert": expert_idx,
            "skill": skill,
            "layer": layer
        })

        if skill not in self.skill_expert_map:
            self.skill_expert_map[skill] = {}
        if expert_idx not in self.skill_expert_map[skill]:
            self.skill_expert_map[skill][expert_idx] = 0
        self.skill_expert_map[skill][expert_idx] += 1

    def compute_expert_entropy(self) -> float:
        """
        Compute entropy of expert usage distribution.
        High entropy = balanced usage, Low entropy = collapsed to few experts.
        """
        if not self.expert_activations:
            return 0.0

        expert_counts = {}
        for act in self.expert_activations:
            e = act["expert"]
            expert_counts[e] = expert_counts.get(e, 0) + 1

        total = sum(expert_counts.values())
        probs = [c / total for c in expert_counts.values()]

        entropy = -sum(p * math.log(p + 1e-10) for p in probs)
        return entropy

    def compute_expert_skill_mi(self) -> float:
        """
        Compute mutual information between experts and skills.
        High MI = experts specialize in specific skills.
        """
        if not self.skill_expert_map:
            return 0.0

        # Joint distribution P(expert, skill)
        total = sum(sum(ec.values()) for ec in self.skill_expert_map.values())
        if total == 0:
            return 0.0

        # Marginals
        skill_probs = {}
        expert_probs = {}
        joint_probs = {}

        for skill, expert_counts in self.skill_expert_map.items():
            skill_total = sum(expert_counts.values())
            skill_probs[skill] = skill_total / total

            for expert, count in expert_counts.items():
                expert_probs[expert] = expert_probs.get(expert, 0) + count / total
                joint_probs[(skill, expert)] = count / total

        # MI = sum P(s,e) * log(P(s,e) / (P(s) * P(e)))
        mi = 0.0
        for (skill, expert), p_joint in joint_probs.items():
            p_skill = skill_probs[skill]
            p_expert = expert_probs[expert]
            if p_joint > 0 and p_skill > 0 and p_expert > 0:
                mi += p_joint * math.log(p_joint / (p_skill * p_expert))

        return mi

    def compute_collapse_rate(self, n_experts: int = 8) -> float:
        """
        Compute expert collapse rate.
        Fraction of experts that receive less than expected share of activations.
        """
        if not self.expert_activations:
            return 0.0

        expert_counts = {}
        for act in self.expert_activations:
            e = act["expert"]
            expert_counts[e] = expert_counts.get(e, 0) + 1

        total = sum(expert_counts.values())
        expected_per_expert = total / n_experts
        threshold = expected_per_expert * 0.1  # 10% of expected

        underused = sum(1 for e in range(n_experts)
                       if expert_counts.get(e, 0) < threshold)

        return underused / n_experts
