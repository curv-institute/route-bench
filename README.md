# ROUTE-Bench

**R**outing-**O**riented **U**nified **T**ask **E**valuation Benchmark

This benchmark evaluates selective routing under composition. It measures how well language models integrate evidence from multiple sources (retrieved documents, key-value memory, tool calls) when solving tasks that require long-context reasoning.

## Overview

ROUTE-Bench provides a synthetic, fully-verifiable evaluation suite for studying:
- **Retrieval-Augmented Generation (RAG)**: Locating relevant evidence in large document sets
- **Memory Integration**: Querying structured key-value stores
- **Tool Use**: Invoking simple tools when computation is required
- **Long-Context Reasoning**: Maintaining accuracy as evidence position varies

All examples are deterministically generated with known ground-truth answers, evidence locations, and tool traces.

## Installation

```bash
# Clone the repository
git clone https://github.com/YOUR_ORG/route-bench.git
cd route-bench

# Create environment with uv
uv venv .venv --python 3.11
uv pip -p .venv install torch transformers accelerate numpy pandas tqdm matplotlib

# Verify CUDA
./.venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"
```

## Generate Dataset

```bash
./.venv/bin/python generator/routebench_generator.py --seed 42 --output data/routebench_eval.jsonl
```

## Run Evaluation

```bash
./.venv/bin/python eval/routebench_eval.py \
    --data data/routebench_eval.jsonl \
    --model mistralai/Mistral-7B-Instruct-v0.2 \
    --variant baseline \
    --output results/
```

## Metrics

### Quality Metrics
- **AnswerAcc**: Exact match accuracy on final answers
- **GroundedAcc**: Accuracy when model cites correct evidence
- **ToolTraceAcc**: Accuracy of tool call sequences

### Routing Metrics
- **EvidenceRecall**: Fraction of required evidence cited
- **ToolUnderuseRate**: Fraction of tool-requiring examples where no tool was called
- **ToolOveruseRate**: Fraction of non-tool examples where a tool was called

### Long-Context Metrics
- **Acc@Position**: Accuracy binned by evidence position in context
- **PositionSensitivity**: Standard deviation of accuracy across position quintiles (lower = more stable)

## Citation

Paper link: [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)

## License

Apache-2.0
