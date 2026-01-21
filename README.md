# ROUTE-Bench

**R**outing-**O**riented **U**nified **T**ask **E**valuation Benchmark

A synthetic benchmark for evaluating how language models integrate evidence from multiple sources under compositional task demands.

**Author:** J. W. Miller
**Institution:** CURV Institute, Geneva, Switzerland
**Publication:** [curv.institute/publications/route-bench](https://curv.institute/publications/route-bench/)

## Abstract

ROUTE-Bench measures routing quality across retrieval-augmented generation (RAG), structured memory access, and tool use in long-context settings. We evaluate three control strategies—baseline inference, hard-constrained prompting, and applied-gain control—and find that applied-gain control doubles evidence-grounded accuracy (0.040 vs 0.020) while showing 35% lower position sensitivity compared to baseline. Hard constraints improve evidence recall but reduce raw accuracy. Tool utilization remains a limitation across all variants.

## Key Findings

- **Harmonized Hyper-Connections doubled grounded accuracy** (0.040 vs 0.020)
- **35% reduction in position sensitivity** compared to baseline performance
- **3x improvement at early positions** where evidence retrieval is hardest
- Hard constraints enhance recall but reduce overall accuracy
- Tool utilization remains problematic across all tested approaches

## Overview

ROUTE-Bench provides a synthetic, fully-verifiable evaluation suite for studying:

- **Retrieval-Augmented Generation (RAG)**: Locating relevant evidence in large document sets (50-200 documents)
- **Memory Integration**: Querying structured key-value stores (64-512 entries)
- **Tool Use**: Invoking computational tools when required (calculator, date arithmetic, unit conversion)
- **Long-Context Reasoning**: Maintaining accuracy as evidence position varies (needle-in-haystack style)

All examples are deterministically generated with known ground-truth answers, evidence locations, and tool traces.

### Skill Types

The benchmark covers 8 skill types requiring different reasoning patterns:

1. Arithmetic operations
2. String transformations
3. Logical entailment
4. Table join (cross-referencing document and memory)
5. Date arithmetic
6. Pattern matching
7. Unit conversion
8. Comparison

## Installation

```bash
# Clone the repository
git clone https://github.com/curv-institute/route-bench.git
cd route-bench

# Create environment with uv
uv venv .venv --python 3.11
uv pip -p .venv install torch transformers accelerate numpy pandas tqdm matplotlib

# Verify CUDA (optional, for GPU inference)
./.venv/bin/python -c "import torch; print(torch.cuda.get_device_name(0))"
```

## Usage

### Generate Dataset

```bash
./.venv/bin/python generator/routebench_generator.py --seed 42 --output data/routebench_eval.jsonl
```

### Run Evaluation

```bash
./.venv/bin/python eval/routebench_eval.py \
    --data data/routebench_eval.jsonl \
    --model mistralai/Mistral-7B-Instruct-v0.2 \
    --variant baseline \
    --output results/
```

Supported variants: `baseline`, `hard_constrained`, `applied_gain`

### Generate Figures

```bash
./.venv/bin/python eval/visualize.py --results results/ --output figures/
```

### Run Sanity Checks

```bash
./.venv/bin/python eval/sanity_checks.py
```

## Metrics

### Quality Metrics
| Metric | Description |
|--------|-------------|
| **AnswerAcc** | Exact match accuracy on final answers |
| **GroundedAcc** | Accuracy when model cites correct evidence (requires both correct answer AND correct citation) |
| **ToolTraceAcc** | Accuracy of tool call sequences |

### Routing Metrics
| Metric | Description |
|--------|-------------|
| **EvidenceRecall** | Fraction of required evidence cited |
| **ToolUnderuseRate** | Fraction of tool-requiring examples where no tool was called |
| **ToolOveruseRate** | Fraction of non-tool examples where a tool was called |

### Position Sensitivity Metrics
| Metric | Description |
|--------|-------------|
| **Acc@Position** | Accuracy binned by evidence position quintile |
| **PositionSensitivity** | Standard deviation of accuracy across position quintiles (lower = more stable) |

## Results Summary

### Overall Performance

| Metric | Baseline | Hard-Constrained | Applied-Gain |
|--------|----------|------------------|--------------|
| AnswerAcc | **0.255** | 0.150 | 0.225 |
| GroundedAcc | 0.020 | 0.025 | **0.040** |
| ToolTraceAcc | 0.410 | **0.435** | 0.420 |
| EvidenceRecall | 0.333 | **0.403** | 0.365 |
| ToolUnderuseRate | 0.686 | **0.347** | 0.839 |

### Position Sensitivity

| Variant | Acc StdDev | Interpretation |
|---------|------------|----------------|
| Baseline | 0.060 | Most variable |
| Hard-Constrained | 0.056 | Moderate |
| Applied-Gain | **0.039** | Most stable |

## Related Work

This evaluation builds on prior research in [Harmonized Hyper-Connections](https://curv.institute/publications/harmonized-hyper-connections/), which addressed residual transport stabilization through composite gain regulation.

## Citation

```bibtex
@article{miller2026routebench,
  title={ROUTE-Bench: Evaluating Selective Routing Under Composition},
  author={Miller, J. W.},
  journal={CURV Institute Technical Report},
  year={2026},
  url={https://curv.institute/publications/route-bench/}
}
```

## License

Apache-2.0
