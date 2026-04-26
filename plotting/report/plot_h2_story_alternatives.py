from __future__ import annotations

import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image


ROOT = Path("/mnt/SHARE")
OUT = ROOT / "AAI" / "Final_Project_Organized" / "report" / "source" / "assets"


METHODS_2STAGE = [
    ("Random + repair", "random_scratch_repaired", "#727a82"),
    ("PSO + repair", "pso_scratch_repaired", "#a85640"),
    ("PPO + repair", "ppo_transfer_repaired", "#2c877d"),
]

METHODS_LONG = [
    ("Random + repair", "random_scratch_repaired", "#727a82"),
    ("CEM + repair", "cem_scratch_repaired", "#bf6a4a"),
    ("PSO + repair", "pso_scratch_repaired", "#a85640"),
    ("PPO + repair", "ppo_transfer_repaired", "#2c877d"),
]


CONFIGS = [
    (
        "2-stage H2",
        ROOT / "cBO" / "runs" / "h2_transfer_discounted_final_v1" / "aggregate_table.csv",
        OUT / "stage2_h2_feasible_distribution.png",
        OUT / "stage2_h2_success_and_conditional_mean.png",
        OUT / "stage2_h2_combined.png",
        METHODS_2STAGE,
    ),
    (
        "5-stage H2",
        ROOT / "cBO" / "runs" / "h2_transfer_discounted_stage5_final_v2" / "aggregate_table.csv",
        OUT / "stage5_h2_feasible_distribution.png",
        OUT / "stage5_h2_success_and_conditional_mean.png",
        OUT / "stage5_h2_combined.png",
        METHODS_LONG,
    ),
    (
        "10-stage H2",
        ROOT / "cBO" / "runs" / "h2_transfer_discounted_stage10_final_v1" / "aggregate_table.csv",
        OUT / "stage10_h2_feasible_distribution.png",
        OUT / "stage10_h2_success_and_conditional_mean.png",
        OUT / "stage10_h2_combined.png",
        METHODS_LONG,
    ),
]


def load_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


def as_float(value: str | None) -> float | None:
    if value in (None, "", "None", "null"):
        return None
    return float(value)


def make_distribution_plot(
    title_prefix: str,
    rows: list[dict],
    out_path: Path,
    methods: list[tuple[str, str, str]],
) -> None:
    distributions: list[list[float]] = []
    labels = [label for label, _, _ in methods]
    colors = [color for _, _, color in methods]
    counts: list[tuple[int, int]] = []

    for _, method_key, _ in methods:
        method_rows = [row for row in rows if row["method"] == method_key]
        feasible = [
            as_float(row["delivered_feasible_objective_usd"])
            for row in method_rows
            if as_float(row["delivered_feasible_objective_usd"]) is not None
        ]
        feasible_k = [v / 1000.0 for v in feasible]
        distributions.append(feasible_k)
        counts.append((len(feasible_k), len(method_rows)))

    rng = np.random.default_rng(7)
    fig, ax = plt.subplots(figsize=(9.4, 5.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")

    valid_data = [vals if vals else [np.nan] for vals in distributions]
    bp = ax.boxplot(
        valid_data,
        patch_artist=True,
        widths=0.52,
        medianprops=dict(color="#1f1f1f", linewidth=1.6),
        whiskerprops=dict(color="#555555", linewidth=1.2),
        capprops=dict(color="#555555", linewidth=1.2),
        boxprops=dict(linewidth=1.2, color="#555555"),
    )
    for patch, color, vals in zip(bp["boxes"], colors, distributions):
        patch.set_facecolor("#f3f3f3" if not vals else color)
        patch.set_alpha(0.30 if not vals else 0.35)
        if not vals:
            patch.set_hatch("///")
            patch.set_edgecolor("#555555")

    finite_values = [v for vals in distributions for v in vals]
    if finite_values:
        lo = min(finite_values)
        hi = max(finite_values)
        pad = max(4.0, 0.15 * (hi - lo if hi > lo else 10.0))
        y_min, y_max = lo - pad, hi + pad
    else:
        y_min, y_max = 0.0, 1.0

    label_y = y_min + 0.08 * (y_max - y_min)
    for i, (vals, color, (success, total)) in enumerate(zip(distributions, colors, counts), start=1):
        if vals:
            x = rng.normal(i, 0.045, size=len(vals))
            ax.scatter(x, vals, s=38, color=color, edgecolors="white", linewidths=0.5, zorder=3)
        ax.text(i, label_y, f"n={success}/{total}", ha="center", va="bottom", fontsize=12, color="#3e4650")

    ax.set_title(f"{title_prefix}: feasible value distribution", fontsize=20)
    ax.set_ylabel("Feasible discounted value (k USD)", fontsize=14)
    ax.set_xticks(range(1, len(labels) + 1))
    ax.set_xticklabels(labels, fontsize=13)
    ax.tick_params(axis="y", labelsize=13)
    ax.grid(axis="y", alpha=0.20)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylim(y_min, y_max)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_dual_plot(
    title_prefix: str,
    rows: list[dict],
    out_path: Path,
    methods: list[tuple[str, str, str]],
) -> None:
    success_rates: list[float] = []
    cond_means: list[float | None] = []
    labels = [label for label, _, _ in methods]
    colors = [color for _, _, color in methods]

    for _, method_key, _ in methods:
        method_rows = [row for row in rows if row["method"] == method_key]
        feasible = [
            as_float(row["delivered_feasible_objective_usd"])
            for row in method_rows
            if as_float(row["delivered_feasible_objective_usd"]) is not None
        ]
        feasible_k = [v / 1000.0 for v in feasible]
        total = len(method_rows)
        success = len(feasible_k)
        success_rates.append(100.0 * success / total if total else 0.0)
        cond_means.append(sum(feasible_k) / success if success else None)

    fig, axes = plt.subplots(1, 2, figsize=(11.8, 5.4))
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")
        ax.grid(axis="y", alpha=0.20)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)

    x = np.arange(len(labels))
    bars = axes[0].bar(x, success_rates, color=colors, width=0.58)
    axes[0].set_title("Success rate", fontsize=19)
    axes[0].set_ylabel("Percent", fontsize=14)
    axes[0].set_xticks(x)
    axes[0].set_xticklabels(labels, rotation=10, ha="right", fontsize=12)
    axes[0].tick_params(axis="y", labelsize=13)
    axes[0].set_ylim(0, 110)
    for bar, val in zip(bars, success_rates):
        axes[0].text(bar.get_x() + bar.get_width() / 2, val + 3, f"{val:.1f}%", ha="center", va="bottom", fontsize=12)

    clean_means = [0.0 if v is None else v for v in cond_means]
    bars = axes[1].bar(x, clean_means, color=colors, width=0.58)
    for bar, val in zip(bars, cond_means):
        if val is None:
            bar.set_facecolor("#f3f3f3")
            bar.set_edgecolor("#555555")
            bar.set_linewidth(1.2)
            bar.set_hatch("///")
    axes[1].set_title("Mean feasible value | success", fontsize=19)
    axes[1].set_ylabel("k USD", fontsize=14)
    axes[1].set_xticks(x)
    axes[1].set_xticklabels(labels, rotation=10, ha="right", fontsize=12)
    axes[1].tick_params(axis="y", labelsize=13)

    finite_means = [v for v in cond_means if v is not None]
    max_mean = max(finite_means) if finite_means else 1.0
    axes[1].set_ylim(0, max_mean + max(10.0, 0.15 * max_mean))
    for bar, val in zip(bars, cond_means):
        if val is None:
            axes[1].text(bar.get_x() + bar.get_width() / 2, 4, "none", ha="center", va="bottom", fontsize=12, color="#3e4650")
        else:
            axes[1].text(bar.get_x() + bar.get_width() / 2, val + 3, f"{val:.1f}k", ha="center", va="bottom", fontsize=12)

    fig.suptitle(f"{title_prefix}: reliability and conditional value", fontsize=20, y=1.02)
    fig.tight_layout()
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_combined_plot(dual_path: Path, dist_path: Path, out_path: Path) -> None:
    dual = Image.open(dual_path).convert("RGB")
    dist = Image.open(dist_path).convert("RGB")
    target_h = max(dual.height, dist.height)

    if dual.height != target_h:
        dual = dual.resize((round(dual.width * target_h / dual.height), target_h), Image.LANCZOS)
    if dist.height != target_h:
        dist = dist.resize((round(dist.width * target_h / dist.height), target_h), Image.LANCZOS)

    gutter = 24
    canvas = Image.new("RGB", (dual.width + dist.width + gutter, target_h), "white")
    canvas.paste(dual, (0, 0))
    canvas.paste(dist, (dual.width + gutter, 0))
    canvas.save(out_path)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for title_prefix, table_path, dist_out, dual_out, combined_out, methods in CONFIGS:
        rows = load_rows(table_path)
        make_distribution_plot(title_prefix, rows, dist_out, methods)
        make_dual_plot(title_prefix, rows, dual_out, methods)
        make_combined_plot(dual_out, dist_out, combined_out)


if __name__ == "__main__":
    main()
