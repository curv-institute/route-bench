#!/usr/bin/env python3
"""
ROUTE-Bench Visualization

Generates publication-ready figures for the paper.
"""

import argparse
import json
from pathlib import Path
from typing import Dict, List, Any, Optional

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Set publication style
plt.rcParams.update({
    'font.size': 11,
    'font.family': 'serif',
    'axes.labelsize': 12,
    'axes.titlesize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize': 10,
    'legend.fontsize': 10,
    'figure.figsize': (6, 4),
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'axes.grid': True,
    'grid.alpha': 0.3
})

# Color scheme for variants
VARIANT_COLORS = {
    'baseline': '#2E86AB',
    'hard_constrained': '#A23B72',
    'applied_gain': '#F18F01'
}

VARIANT_LABELS = {
    'baseline': 'Baseline',
    'hard_constrained': 'Hard-Constrained',
    'applied_gain': 'Applied-Gain'
}


def load_results(results_dir: Path, variants: List[str]) -> Dict[str, Any]:
    """Load all results for given variants."""
    results = {}
    for variant in variants:
        # Load metrics
        metrics_file = results_dir / f"metrics_{variant}.json"
        if metrics_file.exists():
            with open(metrics_file) as f:
                results[variant] = {"metrics": json.load(f)}

        # Load detailed results
        detailed_file = results_dir / f"detailed_results_{variant}.csv"
        if detailed_file.exists():
            results[variant]["detailed"] = pd.read_csv(detailed_file)

        # Load ablation results
        ablation_file = results_dir / f"ablation_{variant}.json"
        if ablation_file.exists():
            with open(ablation_file) as f:
                results[variant]["ablation"] = json.load(f)

    return results


def plot_accuracy_vs_position(results: Dict, output_path: Path):
    """
    Figure 1: Accuracy vs Evidence Position
    Shows how accuracy degrades as evidence moves deeper in context.
    """
    fig, ax = plt.subplots(figsize=(7, 5))

    position_bins = ['0.0-0.2', '0.2-0.4', '0.4-0.6', '0.6-0.8', '0.8-1.0']
    x_positions = np.arange(len(position_bins))
    bar_width = 0.25

    for i, (variant, data) in enumerate(results.items()):
        if "metrics" not in data or "AccByPosition" not in data["metrics"]:
            continue

        acc_by_pos = data["metrics"]["AccByPosition"]
        accuracies = [acc_by_pos.get(f"Acc@{b}", 0) for b in position_bins]

        bars = ax.bar(x_positions + i * bar_width, accuracies, bar_width,
                     label=VARIANT_LABELS.get(variant, variant),
                     color=VARIANT_COLORS.get(variant, f'C{i}'),
                     edgecolor='black', linewidth=0.5)

    ax.set_xlabel('Evidence Position in Context')
    ax.set_ylabel('Answer Accuracy')
    ax.set_title('Accuracy vs Evidence Position')
    ax.set_xticks(x_positions + bar_width)
    ax.set_xticklabels(['Early\n(0-20%)', 'Mid-Early\n(20-40%)', 'Middle\n(40-60%)',
                       'Mid-Late\n(60-80%)', 'Late\n(80-100%)'])
    ax.legend(loc='upper right')
    ax.set_ylim(0, 1.0)

    # Add degradation slope annotations
    for variant, data in results.items():
        if "metrics" in data and "DegradationSlope" in data["metrics"]:
            slope = data["metrics"]["DegradationSlope"]
            # Add text annotation
            ax.annotate(f'{VARIANT_LABELS.get(variant, variant)}: slope={slope:.3f}',
                       xy=(0.02, 0.98 - list(results.keys()).index(variant) * 0.05),
                       xycoords='axes fraction', fontsize=8,
                       color=VARIANT_COLORS.get(variant, 'black'))

    plt.tight_layout()
    plt.savefig(output_path / 'accuracy_vs_position.pdf')
    plt.savefig(output_path / 'accuracy_vs_position.png')
    plt.close()
    print(f"Saved: accuracy_vs_position.pdf/png")


def plot_tool_usage_analysis(results: Dict, output_path: Path):
    """
    Figure 2: Tool Usage Analysis
    Shows tool underuse and overuse rates across variants.
    """
    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    variants = list(results.keys())
    x_pos = np.arange(len(variants))

    # Plot 1: Tool Underuse Rate
    underuse_rates = []
    for variant in variants:
        if "metrics" in results[variant]:
            underuse_rates.append(results[variant]["metrics"].get("ToolUnderuseRate", 0))
        else:
            underuse_rates.append(0)

    colors = [VARIANT_COLORS.get(v, f'C{i}') for i, v in enumerate(variants)]
    axes[0].bar(x_pos, underuse_rates, color=colors, edgecolor='black', linewidth=0.5)
    axes[0].set_xlabel('Model Variant')
    axes[0].set_ylabel('Tool Underuse Rate')
    axes[0].set_title('(a) Tool Underuse Rate\n(Tool needed but not used)')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants], rotation=15)
    axes[0].set_ylim(0, max(underuse_rates) * 1.2 if underuse_rates else 1)

    # Plot 2: Tool Overuse Rate
    overuse_rates = []
    for variant in variants:
        if "metrics" in results[variant]:
            overuse_rates.append(results[variant]["metrics"].get("ToolOveruseRate", 0))
        else:
            overuse_rates.append(0)

    axes[1].bar(x_pos, overuse_rates, color=colors, edgecolor='black', linewidth=0.5)
    axes[1].set_xlabel('Model Variant')
    axes[1].set_ylabel('Tool Overuse Rate')
    axes[1].set_title('(b) Tool Overuse Rate\n(Tool used unnecessarily)')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants], rotation=15)
    axes[1].set_ylim(0, max(overuse_rates) * 1.2 if overuse_rates else 1)

    plt.tight_layout()
    plt.savefig(output_path / 'tool_usage_analysis.pdf')
    plt.savefig(output_path / 'tool_usage_analysis.png')
    plt.close()
    print(f"Saved: tool_usage_analysis.pdf/png")


def plot_skill_heatmap(results: Dict, output_path: Path):
    """
    Figure 3: Skill-level Performance Heatmap
    Shows grounded accuracy by skill across variants.
    """
    # Collect skill data
    skills = set()
    for data in results.values():
        if "metrics" in data and "BySkill" in data["metrics"]:
            skills.update(data["metrics"]["BySkill"].keys())

    skills = sorted(skills)
    variants = list(results.keys())

    # Build matrix
    matrix = np.zeros((len(skills), len(variants)))
    for j, variant in enumerate(variants):
        if "metrics" in results[variant] and "BySkill" in results[variant]["metrics"]:
            for i, skill in enumerate(skills):
                if skill in results[variant]["metrics"]["BySkill"]:
                    matrix[i, j] = results[variant]["metrics"]["BySkill"][skill]["GroundedAcc"]

    fig, ax = plt.subplots(figsize=(8, 6))

    im = ax.imshow(matrix, cmap='RdYlGn', aspect='auto', vmin=0, vmax=1)

    ax.set_xticks(np.arange(len(variants)))
    ax.set_yticks(np.arange(len(skills)))
    ax.set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants])
    ax.set_yticklabels([s.replace('_', ' ').title() for s in skills])

    # Add value annotations
    for i in range(len(skills)):
        for j in range(len(variants)):
            text = ax.text(j, i, f'{matrix[i, j]:.2f}',
                          ha='center', va='center', color='black', fontsize=9)

    ax.set_title('Grounded Accuracy by Skill Type')
    cbar = ax.figure.colorbar(im, ax=ax)
    cbar.set_label('Grounded Accuracy')

    plt.tight_layout()
    plt.savefig(output_path / 'skill_heatmap.pdf')
    plt.savefig(output_path / 'skill_heatmap.png')
    plt.close()
    print(f"Saved: skill_heatmap.pdf/png")


def plot_overall_comparison(results: Dict, output_path: Path):
    """
    Figure 4: Overall Quality Metrics Comparison
    Bar chart comparing key metrics across variants.
    """
    metrics = ['AnswerAcc', 'GroundedAcc', 'ToolTraceAcc', 'EvidenceRecall']
    metric_labels = ['Answer\nAccuracy', 'Grounded\nAccuracy', 'Tool Trace\nAccuracy', 'Evidence\nRecall']

    variants = list(results.keys())
    x = np.arange(len(metrics))
    width = 0.25

    fig, ax = plt.subplots(figsize=(9, 5))

    for i, variant in enumerate(variants):
        if "metrics" not in results[variant]:
            continue

        values = [results[variant]["metrics"].get(m, 0) for m in metrics]
        ax.bar(x + i * width, values, width,
              label=VARIANT_LABELS.get(variant, variant),
              color=VARIANT_COLORS.get(variant, f'C{i}'),
              edgecolor='black', linewidth=0.5)

    ax.set_ylabel('Score')
    ax.set_title('Overall Quality Metrics Comparison')
    ax.set_xticks(x + width)
    ax.set_xticklabels(metric_labels)
    ax.legend(loc='lower right')
    ax.set_ylim(0, 1.0)

    # Add value labels on bars
    for i, variant in enumerate(results.keys()):
        if "metrics" not in results[variant]:
            continue
        values = [results[variant]["metrics"].get(m, 0) for m in metrics]
        for j, v in enumerate(values):
            ax.annotate(f'{v:.2f}', xy=(j + i * width, v + 0.02),
                       ha='center', va='bottom', fontsize=8, rotation=0)

    plt.tight_layout()
    plt.savefig(output_path / 'overall_comparison.pdf')
    plt.savefig(output_path / 'overall_comparison.png')
    plt.close()
    print(f"Saved: overall_comparison.pdf/png")


def plot_ablation_results(results: Dict, output_path: Path):
    """
    Figure 5: Ablation Study Results
    Shows impact of removing tools and memory.
    """
    # Check if ablation data exists
    has_ablation = any("ablation" in data for data in results.values())
    if not has_ablation:
        print("No ablation data found, skipping ablation figure")
        return

    fig, axes = plt.subplots(1, 2, figsize=(10, 4))

    variants = list(results.keys())
    x_pos = np.arange(len(variants))
    bar_width = 0.35

    # Get baseline accuracy for each variant
    baseline_acc = []
    tools_ablated_acc = []
    memory_ablated_acc = []

    for variant in variants:
        if "metrics" in results[variant]:
            baseline_acc.append(results[variant]["metrics"].get("AnswerAcc", 0))
        else:
            baseline_acc.append(0)

        if "ablation" in results[variant]:
            tools_ablated_acc.append(
                results[variant]["ablation"].get("tools_ablated", {}).get("AnswerAcc", 0))
            memory_ablated_acc.append(
                results[variant]["ablation"].get("memory_ablated", {}).get("AnswerAcc", 0))
        else:
            tools_ablated_acc.append(0)
            memory_ablated_acc.append(0)

    colors = [VARIANT_COLORS.get(v, f'C{i}') for i, v in enumerate(variants)]

    # Tools ablation
    axes[0].bar(x_pos - bar_width/2, baseline_acc, bar_width,
               label='Full Context', color=colors, edgecolor='black', linewidth=0.5)
    axes[0].bar(x_pos + bar_width/2, tools_ablated_acc, bar_width,
               label='Tools Ablated', color=colors, edgecolor='black',
               linewidth=0.5, alpha=0.5, hatch='//')
    axes[0].set_xlabel('Model Variant')
    axes[0].set_ylabel('Answer Accuracy')
    axes[0].set_title('(a) Tools Ablation')
    axes[0].set_xticks(x_pos)
    axes[0].set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants], rotation=15)
    axes[0].legend()
    axes[0].set_ylim(0, 1.0)

    # Memory ablation
    axes[1].bar(x_pos - bar_width/2, baseline_acc, bar_width,
               label='Full Context', color=colors, edgecolor='black', linewidth=0.5)
    axes[1].bar(x_pos + bar_width/2, memory_ablated_acc, bar_width,
               label='Memory Ablated', color=colors, edgecolor='black',
               linewidth=0.5, alpha=0.5, hatch='\\\\')
    axes[1].set_xlabel('Model Variant')
    axes[1].set_ylabel('Answer Accuracy')
    axes[1].set_title('(b) Memory Ablation')
    axes[1].set_xticks(x_pos)
    axes[1].set_xticklabels([VARIANT_LABELS.get(v, v) for v in variants], rotation=15)
    axes[1].legend()
    axes[1].set_ylim(0, 1.0)

    plt.tight_layout()
    plt.savefig(output_path / 'ablation_results.pdf')
    plt.savefig(output_path / 'ablation_results.png')
    plt.close()
    print(f"Saved: ablation_results.pdf/png")


def generate_latex_tables(results: Dict, output_path: Path):
    """Generate LaTeX tables for the paper."""

    # Table 1: Overall comparison
    latex = r"""
\begin{table}[h]
\centering
\caption{Overall performance comparison across model variants on ROUTE-Bench.}
\label{tab:overall}
\begin{tabular}{lccc}
\toprule
Metric & Baseline & Hard-Constrained & Applied-Gain \\
\midrule
"""
    metrics = ['AnswerAcc', 'GroundedAcc', 'ToolTraceAcc', 'EvidenceRecall',
               'ToolUnderuseRate', 'ToolOveruseRate', 'DegradationSlope']
    metric_names = ['Answer Accuracy', 'Grounded Accuracy', 'Tool Trace Accuracy',
                   'Evidence Recall', 'Tool Underuse Rate', 'Tool Overuse Rate',
                   'Degradation Slope']

    for metric, name in zip(metrics, metric_names):
        values = []
        for variant in ['baseline', 'hard_constrained', 'applied_gain']:
            if variant in results and "metrics" in results[variant]:
                val = results[variant]["metrics"].get(metric, 0)
                values.append(f"{val:.3f}")
            else:
                values.append("-")
        latex += f"{name} & {' & '.join(values)} \\\\\n"

    latex += r"""\bottomrule
\end{tabular}
\end{table}
"""

    with open(output_path / 'tables' / 'overall_comparison.tex', 'w') as f:
        f.write(latex)
    print(f"Saved: tables/overall_comparison.tex")


def main():
    parser = argparse.ArgumentParser(description="Generate ROUTE-Bench visualizations")
    parser.add_argument("--results", type=str, default="results/",
                       help="Results directory")
    parser.add_argument("--output", type=str, default="figures/",
                       help="Output directory for figures")
    parser.add_argument("--variants", type=str, nargs="+",
                       default=["baseline", "hard_constrained", "applied_gain"],
                       help="Variants to include")

    args = parser.parse_args()

    results_dir = Path(args.results)
    output_dir = Path(args.output)
    output_dir.mkdir(parents=True, exist_ok=True)

    # Also ensure tables directory exists
    (results_dir / 'tables').mkdir(parents=True, exist_ok=True)

    # Load results
    results = load_results(results_dir, args.variants)

    if not results:
        print("No results found!")
        return

    print(f"Loaded results for variants: {list(results.keys())}")

    # Generate all figures
    plot_overall_comparison(results, output_dir)
    plot_accuracy_vs_position(results, output_dir)
    plot_tool_usage_analysis(results, output_dir)
    plot_skill_heatmap(results, output_dir)
    plot_ablation_results(results, output_dir)

    # Generate LaTeX tables
    generate_latex_tables(results, results_dir)

    print(f"\nAll figures saved to {output_dir}")


if __name__ == "__main__":
    main()
