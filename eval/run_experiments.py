#!/usr/bin/env python3
"""
ROUTE-Bench Experiment Runner

Runs all experiments across variants and conditions, then generates results.
"""

import argparse
import json
import os
import sys
from pathlib import Path
from datetime import datetime
import subprocess


def run_command(cmd: list, desc: str) -> bool:
    """Run a command and return success status."""
    print(f"\n{'='*60}")
    print(f"Running: {desc}")
    print(f"Command: {' '.join(cmd)}")
    print('='*60)

    result = subprocess.run(cmd, capture_output=False)
    return result.returncode == 0


def main():
    parser = argparse.ArgumentParser(description="Run ROUTE-Bench experiments")
    parser.add_argument("--model", type=str, default="mistralai/Mistral-7B-Instruct-v0.2",
                       help="Base model to evaluate")
    parser.add_argument("--data", type=str, default="data/routebench_eval.jsonl",
                       help="Path to evaluation data")
    parser.add_argument("--output", type=str, default="results/",
                       help="Output directory")
    parser.add_argument("--n-8k", type=int, default=500,
                       help="Number of 8k context examples")
    parser.add_argument("--n-ablation", type=int, default=200,
                       help="Number of ablation examples")
    parser.add_argument("--skip-32k", action="store_true",
                       help="Skip 32k context experiments")
    parser.add_argument("--variants", type=str, nargs="+",
                       default=["baseline", "hard_constrained", "applied_gain"],
                       help="Variants to evaluate")
    parser.add_argument("--python", type=str, default="./.venv/bin/python",
                       help="Python interpreter path")

    args = parser.parse_args()

    # Create output directory
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Save experiment config
    config = {
        "model": args.model,
        "data": args.data,
        "n_8k": args.n_8k,
        "n_ablation": args.n_ablation,
        "variants": args.variants,
        "timestamp": datetime.now().isoformat()
    }
    with open(output_dir / "experiment_config.json", 'w') as f:
        json.dump(config, f, indent=2)

    results = {"success": [], "failed": []}

    # Run experiments for each variant
    for variant in args.variants:
        print(f"\n{'#'*60}")
        print(f"# Evaluating variant: {variant}")
        print('#'*60)

        # Main evaluation (8k context)
        cmd = [
            args.python, "eval/routebench_eval.py",
            "--data", args.data,
            "--model", args.model,
            "--variant", variant,
            "--output", str(output_dir),
            "--limit", str(args.n_8k)
        ]

        if run_command(cmd, f"{variant} - 8k context evaluation"):
            results["success"].append(f"{variant}_8k")
        else:
            results["failed"].append(f"{variant}_8k")

        # Ablation studies
        cmd_ablation = [
            args.python, "eval/routebench_eval.py",
            "--data", args.data,
            "--model", args.model,
            "--variant", variant,
            "--output", str(output_dir),
            "--limit", str(args.n_ablation),
            "--run-ablation",
            "--ablation-n", str(args.n_ablation)
        ]

        if run_command(cmd_ablation, f"{variant} - ablation studies"):
            results["success"].append(f"{variant}_ablation")
        else:
            results["failed"].append(f"{variant}_ablation")

    # Generate comparison report
    print(f"\n{'#'*60}")
    print("# Generating comparison report")
    print('#'*60)

    generate_comparison_report(output_dir, args.variants)

    # Summary
    print(f"\n{'='*60}")
    print("EXPERIMENT SUMMARY")
    print('='*60)
    print(f"Successful: {len(results['success'])}")
    for s in results['success']:
        print(f"  - {s}")
    if results['failed']:
        print(f"Failed: {len(results['failed'])}")
        for f in results['failed']:
            print(f"  - {f}")

    return 0 if not results['failed'] else 1


def generate_comparison_report(output_dir: Path, variants: list):
    """Generate comparison tables across variants."""
    import pandas as pd

    # Load metrics for each variant
    all_metrics = {}
    for variant in variants:
        metrics_file = output_dir / f"metrics_{variant}.json"
        if metrics_file.exists():
            with open(metrics_file) as f:
                all_metrics[variant] = json.load(f)

    if not all_metrics:
        print("No metrics found to compare")
        return

    # Create comparison table
    comparison = []
    metrics_to_compare = [
        "AnswerAcc", "GroundedAcc", "ToolTraceAcc",
        "EvidenceRecall", "ToolUnderuseRate", "ToolOveruseRate",
        "DegradationSlope"
    ]

    for metric in metrics_to_compare:
        row = {"Metric": metric}
        for variant, metrics in all_metrics.items():
            if metric in metrics:
                row[variant] = f"{metrics[metric]:.3f}"
        comparison.append(row)

    df = pd.DataFrame(comparison)
    df.to_csv(output_dir / "tables" / "comparison.csv", index=False)

    # Print comparison
    print("\nOverall Comparison:")
    print(df.to_string(index=False))

    # Skill-level comparison
    skill_comparison = []
    skills = set()
    for metrics in all_metrics.values():
        if "BySkill" in metrics:
            skills.update(metrics["BySkill"].keys())

    for skill in sorted(skills):
        row = {"Skill": skill}
        for variant, metrics in all_metrics.items():
            if "BySkill" in metrics and skill in metrics["BySkill"]:
                row[f"{variant}_Acc"] = f"{metrics['BySkill'][skill]['AnswerAcc']:.3f}"
        skill_comparison.append(row)

    df_skill = pd.DataFrame(skill_comparison)
    df_skill.to_csv(output_dir / "tables" / "skill_comparison.csv", index=False)

    print("\nSkill-level Comparison:")
    print(df_skill.to_string(index=False))


if __name__ == "__main__":
    sys.exit(main())
