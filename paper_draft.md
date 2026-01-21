# ROUTE-Bench: Evaluating Selective Routing Under Composition

## Abstract

We introduce ROUTE-Bench, a synthetic benchmark for evaluating how language models integrate evidence from multiple sources under compositional task demands. The benchmark measures routing quality across retrieval-augmented generation (RAG), structured memory access, and tool use in long-context settings. We evaluate three control strategies—baseline inference, hard-constrained prompting, and applied-gain control—and find that applied-gain control doubles evidence-grounded accuracy (0.040 vs 0.020) while showing 35% lower position sensitivity compared to baseline. Hard constraints improve evidence recall but reduce raw accuracy. Tool utilization remains a limitation across all variants.

## 1. Introduction

Language models increasingly operate in compositional settings where they must integrate information from multiple sources: retrieved documents, structured memory stores, and computational tools. Prior work has shown that naive approaches to multi-source reasoning suffer from (1) position-dependent accuracy variation, (2) poor evidence grounding, and (3) suboptimal tool utilization.

This paper contributes ROUTE-Bench, a fully synthetic and deterministically verifiable evaluation suite for studying selective routing under composition. Unlike existing benchmarks that focus on single capabilities, ROUTE-Bench requires models to simultaneously:

- Retrieve relevant evidence from large document collections (50-200 documents)
- Query structured key-value memory stores (64-512 entries)
- Invoke tools when computation is required
- Integrate evidence across variable context positions (needle-in-haystack style)

## 2. ROUTE-Bench Design

### 2.1 Task Structure

Each example in ROUTE-Bench contains:
- **Documents**: 50-200 synthetic documents with one evidence-bearing document
- **Memory**: 64-512 key-value pairs with one evidence-bearing entry
- **Tools**: 2-4 available tools (calculator, string processor, date calculator, unit converter)
- **Query**: A question requiring document lookup, memory access, and optional tool use

### 2.2 Skill Types

The benchmark covers 8 skill types requiring different reasoning patterns:
1. Arithmetic operations
2. String transformations
3. Logical entailment
4. Table join (cross-referencing document and memory)
5. Date arithmetic
6. Pattern matching
7. Unit conversion
8. Comparison

### 2.3 Metrics

**Quality Metrics**
- AnswerAcc: Exact match accuracy on final answers
- GroundedAcc: Accuracy when model correctly cites evidence (requires both correct answer AND correct evidence citation)
- ToolTraceAcc: Accuracy of tool call sequences

**Routing Metrics**
- EvidenceRecall: Fraction of required evidence cited
- ToolUnderuseRate: Tool needed but not called
- ToolOveruseRate: Tool called unnecessarily

**Position Sensitivity Metrics**
- Acc@Position: Accuracy binned by evidence position quintile
- PositionSensitivity: Standard deviation of accuracy across position quintiles (lower = more stable)

## 3. Model Variants

We evaluate three control strategies using Mistral-7B-Instruct-v0.2:

### 3.1 Baseline
Standard inference with no additional control mechanisms.

### 3.2 Hard-Constrained (mHC-style)
Strict output format enforcement requiring exactly one document citation, one memory citation, and mandatory tool use for computational queries.

### 3.3 Applied-Gain Control
Adaptive routing guidance that prioritizes evidence based on query type and instructs the model to weight document vs. memory evidence based on task demands.

## 4. Results

### 4.1 Overall Performance

| Metric | Baseline | Hard-Constrained | Applied-Gain |
|--------|----------|------------------|--------------|
| AnswerAcc | **0.255** | 0.150 | 0.225 |
| GroundedAcc | 0.020 | 0.025 | **0.040** |
| ToolTraceAcc | 0.410 | **0.435** | 0.420 |
| EvidenceRecall | 0.333 | **0.403** | 0.365 |
| ToolUnderuseRate | 0.686 | **0.347** | 0.839 |
| ToolOveruseRate | 0.000 | 0.000 | 0.000 |

**Key Finding 1: Applied-gain control doubles grounded accuracy** (0.040 vs 0.020 baseline). This is the cleanest quality win: it requires both correct answer AND correct evidence citation.

**Key Finding 2: Hard constraints trade capability for evidence recall.** AnswerAcc drops (0.255 → 0.150) while EvidenceRecall rises (0.333 → 0.403). This matches the mechanism: constraints push toward conservative mixing that favors evidence identification but reduces decision sharpness.

**Limitation: Applied-gain worsens tool utilization** (ToolUnderuseRate 0.839 vs baseline 0.686). The routing guidance did not effectively encourage tool use in this setup.

### 4.2 Position Sensitivity Analysis

We measure position sensitivity as the standard deviation of AnswerAcc across evidence position quintiles:

| Variant | Acc StdDev | Acc Range | Interpretation |
|---------|------------|-----------|----------------|
| Baseline | 0.060 | 0.164 | Most variable |
| Hard-Constrained | 0.056 | 0.143 | Moderate |
| Applied-Gain | **0.039** | **0.111** | Most stable |

**Applied-gain shows 35% lower position sensitivity** (0.039 vs 0.060 std dev) compared to baseline.

### 4.3 AnswerAcc by Position Quintile

| Quintile | Baseline | Hard-Constrained | Applied-Gain |
|----------|----------|------------------|--------------|
| Q1 (0-20%, early) | 0.150 | 0.100 | 0.175 |
| Q2 (20-40%) | 0.233 | 0.163 | 0.209 |
| Q3 (40-60%) | 0.314 | 0.200 | 0.286 |
| Q4 (60-80%) | 0.286 | 0.229 | 0.257 |
| Q5 (80-100%, late) | 0.298 | 0.085 | 0.213 |

Note: Baseline shows higher accuracy at later positions (Q3-Q5), likely due to recency bias in attention or proximity to the query. Applied-gain produces a flatter curve across all positions.

### 4.4 GroundedAcc by Position Quintile

| Quintile | Baseline | Hard-Constrained | Applied-Gain |
|----------|----------|------------------|--------------|
| Q1 (0-20%, early) | 0.025 | 0.025 | **0.075** |
| Q2 (20-40%) | 0.023 | 0.047 | 0.023 |
| Q3 (40-60%) | 0.000 | 0.029 | 0.029 |
| Q4 (60-80%) | 0.029 | 0.029 | 0.057 |
| Q5 (80-100%, late) | 0.021 | 0.000 | 0.021 |

**Applied-gain shows 3x improvement at early positions** (Q1: 0.075 vs 0.025 baseline), where evidence retrieval is hardest.

### 4.5 Skill-Level Analysis

| Skill | Baseline | Hard-Constrained | Applied-Gain |
|-------|----------|------------------|--------------|
| String Transform | **0.727** | 0.455 | **0.727** |
| Logical Entailment | **0.571** | 0.179 | 0.464 |
| Table Join | **0.333** | **0.333** | 0.300 |
| Pattern Matching | **0.333** | 0.208 | 0.208 |
| Arithmetic | 0.053 | 0.000 | 0.000 |
| Date Arithmetic | 0.000 | 0.000 | 0.037 |
| Unit Conversion | 0.000 | 0.000 | 0.042 |
| Comparison | 0.000 | 0.000 | 0.000 |

Applied-gain shows marginal improvements on tool-dependent skills (date arithmetic: 0.037, unit conversion: 0.042) but does not match baseline on reasoning skills.

### 4.6 Tool Usage Analysis

| Metric | Baseline | Hard-Constrained | Applied-Gain |
|--------|----------|------------------|--------------|
| ToolTraceAcc | 0.410 | **0.435** | 0.420 |
| ToolUnderuseRate | 0.686 | **0.347** | 0.839 |
| ToolOveruseRate | 0.000 | 0.000 | 0.000 |

Hard-constrained prompting significantly reduced tool underuse (0.347 vs 0.686 baseline) through explicit format requirements. Applied-gain control increased tool underuse (0.839), indicating that routing guidance alone does not encourage tool invocation in instruction-tuned models.

## 5. Summary

On ROUTE-Bench, applied-gain control doubles evidence-grounded accuracy (0.040 vs 0.020) relative to baseline, while hard constraints reduce raw accuracy (0.150 vs 0.255) despite improving evidence recall (0.403 vs 0.333). Applied-gain shows reduced sensitivity to evidence position compared to baseline (35% lower std dev across quintiles), with particular improvements at early positions where evidence retrieval is hardest (3x GroundedAcc at Q1). Tool utilization remains a limitation in the current setup (ToolUnderuseRate 0.839).

## 6. Limitations

1. **Synthetic benchmark**: Real-world tasks may exhibit different routing patterns
2. **Single model family**: Results may not generalize to all architectures
3. **Prompt-based control**: Applied-gain control was implemented via prompting rather than architectural modification
4. **Tool utilization**: The current applied-gain prompt did not effectively encourage tool use; this is a clear limitation
5. **Sample size**: 200 examples per variant; larger studies may reveal different patterns

## 7. Null Results

- No improvement in raw AnswerAcc for applied-gain vs baseline (0.225 vs 0.255)
- Applied-gain increased tool underuse (0.839 vs 0.686)
- Arithmetic and comparison skills remain at or near zero accuracy across all variants
- GroundedAcc remains low across all variants (<5%), indicating fundamental challenges in evidence integration

## 8. Conclusion

ROUTE-Bench provides a systematic evaluation framework for studying selective routing in language models. Our results demonstrate that applied-gain control mechanisms improve evidence grounding (2x GroundedAcc) and position stability (35% lower sensitivity) in routing-dependent tasks. However, tool utilization remains a limitation. Future work should explore architectural implementations of gain control, explicit tool-use training, and evaluation on additional model families.

## Reproducibility

All code, data, and results are available at: [repository URL]

```bash
# Generate dataset
./.venv/bin/python generator/routebench_generator.py --seed 42 --output data/routebench_eval.jsonl

# Run evaluation
./.venv/bin/python eval/routebench_eval.py \
    --data data/routebench_eval.jsonl \
    --model mistralai/Mistral-7B-Instruct-v0.2 \
    --variant [baseline|hard_constrained|applied_gain] \
    --output results/

# Generate figures
./.venv/bin/python eval/visualize.py --results results/ --output figures/

# Run sanity checks
./.venv/bin/python eval/sanity_checks.py
```

## References

[1] Harmonized Hyper-Connections: Stabilizing Residual Transport Through Feedback on Geometry

---

*Paper link: [arXiv:XXXX.XXXXX](https://arxiv.org/abs/XXXX.XXXXX)*
