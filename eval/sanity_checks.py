#!/usr/bin/env python3
"""
Sanity checks for ROUTE-Bench results.
1. Verify evidence_position meaning
2. Quintile analysis by position
"""

import json
import pandas as pd
import numpy as np
from pathlib import Path

def verify_evidence_position():
    """
    Check that evidence_position increases when evidence is later in context.
    evidence_position is defined as (evidence_doc_idx / n_docs), so:
    - 0.0 = evidence at start of document list
    - 1.0 = evidence at end of document list
    """
    print("=== Evidence Position Verification ===")
    print("evidence_position = evidence_doc_idx / n_docs")
    print("- 0.0 means evidence at START of context (early)")
    print("- 1.0 means evidence at END of context (late)")
    print()

    # Load a few examples to verify
    with open("data/routebench_eval.jsonl") as f:
        examples = [json.loads(line) for line in f]

    for ex in examples[:3]:
        print(f"Example {ex['id']}:")
        print(f"  evidence_position: {ex['evidence_position']:.3f}")
        print(f"  evidence_docs: {ex['evidence_docs']}")
        # Count documents in context
        n_docs = ex['context'].count('[D')
        print(f"  n_docs (approx): {n_docs}")
        print()

    print("INTERPRETATION:")
    print("A POSITIVE slope means accuracy INCREASES as evidence is LATER in context")
    print("This is counterintuitive - typically expect degradation with later positions")
    print()


def quintile_analysis():
    """Compute metrics by evidence position quintile."""
    print("=== Quintile Analysis ===\n")

    results_dir = Path("results")
    variants = ["baseline", "hard_constrained", "applied_gain"]

    all_data = {}
    for variant in variants:
        csv_path = results_dir / f"detailed_results_{variant}.csv"
        if csv_path.exists():
            all_data[variant] = pd.read_csv(csv_path)

    if not all_data:
        print("No detailed results found!")
        return

    # Define quintiles
    quintile_bins = [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
    quintile_labels = ['Q1 (0-20%)', 'Q2 (20-40%)', 'Q3 (40-60%)', 'Q4 (60-80%)', 'Q5 (80-100%)']

    print("AnswerAcc by Evidence Position Quintile")
    print("-" * 70)
    header = f"{'Quintile':<15}" + "".join(f"{v:<18}" for v in variants)
    print(header)
    print("-" * 70)

    answer_acc_table = []
    for i in range(5):
        row = {"Quintile": quintile_labels[i]}
        low, high = quintile_bins[i], quintile_bins[i+1]
        for variant in variants:
            df = all_data[variant]
            mask = (df['evidence_position'] >= low) & (df['evidence_position'] < high)
            if i == 4:  # Include upper bound for last bin
                mask = (df['evidence_position'] >= low) & (df['evidence_position'] <= high)
            subset = df[mask]
            if len(subset) > 0:
                acc = subset['answer_correct'].mean()
                row[variant] = f"{acc:.3f} (n={len(subset)})"
            else:
                row[variant] = "N/A"
        answer_acc_table.append(row)
        print(f"{row['Quintile']:<15}" + "".join(f"{row.get(v, 'N/A'):<18}" for v in variants))

    print()
    print("GroundedAcc by Evidence Position Quintile")
    print("-" * 70)
    print(header)
    print("-" * 70)

    grounded_acc_table = []
    for i in range(5):
        row = {"Quintile": quintile_labels[i]}
        low, high = quintile_bins[i], quintile_bins[i+1]
        for variant in variants:
            df = all_data[variant]
            mask = (df['evidence_position'] >= low) & (df['evidence_position'] < high)
            if i == 4:
                mask = (df['evidence_position'] >= low) & (df['evidence_position'] <= high)
            subset = df[mask]
            if len(subset) > 0:
                acc = subset['grounded_correct'].mean()
                row[variant] = f"{acc:.3f} (n={len(subset)})"
            else:
                row[variant] = "N/A"
        grounded_acc_table.append(row)
        print(f"{row['Quintile']:<15}" + "".join(f"{row.get(v, 'N/A'):<18}" for v in variants))

    print()

    # Compute proper position sensitivity (standard deviation of accuracy across bins)
    print("Position Sensitivity Analysis")
    print("-" * 70)
    for variant in variants:
        df = all_data[variant]
        bin_accs = []
        for i in range(5):
            low, high = quintile_bins[i], quintile_bins[i+1]
            mask = (df['evidence_position'] >= low) & (df['evidence_position'] < high)
            if i == 4:
                mask = (df['evidence_position'] >= low) & (df['evidence_position'] <= high)
            subset = df[mask]
            if len(subset) > 0:
                bin_accs.append(subset['answer_correct'].mean())

        if bin_accs:
            std_dev = np.std(bin_accs)
            range_val = max(bin_accs) - min(bin_accs)
            print(f"{variant}:")
            print(f"  Accuracy range across quintiles: {range_val:.3f}")
            print(f"  Accuracy std dev across quintiles: {std_dev:.3f}")
            print(f"  Bin accuracies: {[f'{a:.3f}' for a in bin_accs]}")

    print()
    print("INTERPRETATION:")
    print("- Lower std dev = more stable across positions")
    print("- Lower range = less position sensitivity")


def tool_analysis():
    """Analyze tool usage in detail."""
    print("\n=== Tool Usage Analysis ===\n")

    results_dir = Path("results")
    variants = ["baseline", "hard_constrained", "applied_gain"]

    for variant in variants:
        metrics_path = results_dir / f"metrics_{variant}.json"
        if metrics_path.exists():
            with open(metrics_path) as f:
                metrics = json.load(f)
            print(f"{variant}:")
            print(f"  ToolTraceAcc: {metrics.get('ToolTraceAcc', 'N/A'):.3f}")
            print(f"  ToolUnderuseRate: {metrics.get('ToolUnderuseRate', 'N/A'):.3f}")
            print(f"  ToolOveruseRate: {metrics.get('ToolOveruseRate', 'N/A'):.3f}")
            print()


if __name__ == "__main__":
    verify_evidence_position()
    quintile_analysis()
    tool_analysis()
