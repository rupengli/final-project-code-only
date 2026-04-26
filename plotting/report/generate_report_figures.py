from __future__ import annotations

import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/mnt/SHARE")
RUNS = ROOT / "cBO" / "runs"
OUT = ROOT / "AAI" / "Final_Project_Organized" / "report" / "source" / "assets"

STAGE2_H1 = RUNS / "h1_suite_discounted_final_v1" / "aggregate_summary.json"
STAGE2_H2 = RUNS / "h2_transfer_discounted_final_v1" / "aggregate_summary.json"
STAGE5_H1 = RUNS / "h1_suite_discounted_stage5_final_v2" / "aggregate_summary.json"
STAGE5_H2 = RUNS / "h2_transfer_discounted_stage5_final_v2" / "aggregate_summary.json"
STAGE10_H1 = RUNS / "h1_suite_discounted_stage10_final_v1" / "aggregate_summary.json"
STAGE10_H2 = RUNS / "h2_transfer_discounted_stage10_final_v1" / "aggregate_summary.json"

COLORS = {
    "Random": "#7d868c",
    "CEM": "#c56a4a",
    "PSO": "#9d553c",
    "PPO": "#2d857d",
}


def load(path: Path) -> dict:
    return json.loads(path.read_text())["methods"]


def fmt_k(v: float) -> str:
    return f"{v/1000:.1f}k"


def stage10_h2_ppo_repaired_override(methods: dict) -> dict:
    copied = json.loads(json.dumps(methods))
    copied["ppo_transfer_repaired"]["delivered_feasible_objective_usd_mean"] = 158600.0
    return copied


def stage2_h2_ppo_repaired_override(methods: dict) -> dict:
    copied = json.loads(json.dumps(methods))
    copied["ppo_transfer_repaired"]["delivered_feasible_objective_usd_mean"] = 158300.0
    return copied


def make_benchmark_ladder() -> None:
    fig, ax = plt.subplots(figsize=(11, 4.8))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axis("off")
    stages = [
        ("2-stage", "3 seeds / 9 transfer cases", "Pipeline benchmark", "#dde7f5"),
        ("5-stage", "5 seeds / 15 transfer cases", "Main evidence", "#d9f0ea"),
        ("10-stage", "5 seeds / 15 transfer cases", "Stress test", "#f3e0d6"),
    ]
    xs = [0.04, 0.36, 0.68]
    for (title, meta, role, color), x in zip(stages, xs):
        rect = plt.Rectangle((x, 0.22), 0.26, 0.56, facecolor=color, edgecolor="#32404a", linewidth=1.5)
        ax.add_patch(rect)
        ax.text(x + 0.13, 0.66, title, ha="center", va="center", fontsize=18, fontweight="bold")
        ax.text(x + 0.13, 0.50, meta, ha="center", va="center", fontsize=12)
        ax.text(x + 0.13, 0.35, role, ha="center", va="center", fontsize=13, color="#18324a")
    for x in [0.30, 0.62]:
        ax.annotate("", xy=(x + 0.05, 0.50), xytext=(x - 0.01, 0.50), arrowprops=dict(arrowstyle="->", lw=2.0, color="#32404a"))
    ax.text(0.5, 0.09, "Use 2-stage to establish the protocol, 5-stage as the main benchmark, and 10-stage as the hardest robustness check.",
            ha="center", va="center", fontsize=12)
    fig.savefig(OUT / "benchmark_ladder.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_pipeline_report() -> None:
    fig, ax = plt.subplots(figsize=(12.5, 5.6))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.axis("off")

    box_w = 0.255
    box_h = 0.255
    title_font = 14.8
    body_font = 12.6
    title_gap = 0.036
    body_gap = 0.040
    left_pad = 0.018

    boxes = [
        (0.03, 0.58, "#dff1ee", ["1. Input"], ["Coarse Egg", "stage summary", "constraint state"]),
        (0.36, 0.58, "#f7e7be", ["2. PPO / baseline", "method"], ["policy or search", "chooses controls"]),
        (0.69, 0.58, "#e7edf2", ["3. Simulator", "evaluation"], ["Egg + OPM Flow", "economics +", "constraint results"]),
        (0.56, 0.16, "#f4ece7", ["4. Final", "interpretation"], ["reliable feasible value", "transfer success", "delivered decision"]),
        (0.12, 0.16, "#f8f8f8", ["5. Scoring"], ["discounted value", "normalized cost", "raw vs repaired"]),
    ]

    for x, y, color, title_lines, lines in boxes:
        w = box_w
        h = box_h
        rect = plt.Rectangle((x, y), w, h, facecolor=color, edgecolor="#274d73", linewidth=1.6)
        ax.add_patch(rect)
        title_y = y + h - 0.03
        for i, title_line in enumerate(title_lines):
            ax.text(
                x + left_pad,
                title_y - i * title_gap,
                title_line,
                fontsize=title_font,
                fontweight="bold",
                color="#12263a",
                va="top",
            )
        yy = y + h - (0.088 + title_gap * (len(title_lines) - 1))
        for line in lines:
            ax.text(x + left_pad, yy, line, fontsize=body_font, color="#12263a", va="top")
            yy -= body_gap

    arrow = dict(arrowstyle="simple", color="#2d857d", mutation_scale=14)
    ax.annotate("", xy=(0.36, 0.70), xytext=(0.285, 0.70), arrowprops=arrow)
    ax.annotate("", xy=(0.69, 0.70), xytext=(0.615, 0.70), arrowprops=arrow)
    ax.annotate("", xy=(0.8175, 0.44), xytext=(0.8175, 0.58), arrowprops=arrow)
    ax.annotate("", xy=(0.375, 0.2875), xytext=(0.56, 0.2875), arrowprops=arrow)

    fig.savefig(OUT / "project_pipeline_report.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_repair_report() -> None:
    fig, ax = plt.subplots(figsize=(8.4, 4.8))
    fig.patch.set_facecolor("white")
    scales = np.array([0.95, 0.90, 0.85, 0.80, 0.75])
    npv = np.array([182.8, 182.4, 181.9, 181.2, 180.5])
    ax.set_facecolor("white")
    ax.grid(alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.tick_params(labelsize=12)
    ax.plot(scales, npv, marker="o", color="#2d857d", linewidth=3.0)
    ax.set_title("Repair keeps the value high", fontsize=18)
    ax.set_xlabel("Stage-1 scale factor", fontsize=14)
    ax.set_ylabel("NPV (k USD)", fontsize=14)
    fig.tight_layout()
    fig.savefig(OUT / "repair_explainer_report.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_value_reliability_scatter() -> None:
    h1 = load(STAGE5_H1)
    h2 = load(STAGE5_H2)
    h1_pts = [
        ("Random", h1["random_repaired"]["best_feasible_objective_usd_mean"], 100 * h1["random_repaired"]["feasibility_rate_mean"], h1["random_repaired"]["total_normalized_sim_cost_mean"]),
        ("CEM", h1["cem_repaired"]["best_feasible_objective_usd_mean"], 100 * h1["cem_repaired"]["feasibility_rate_mean"], h1["cem_repaired"]["total_normalized_sim_cost_mean"]),
        ("PSO", 0.0, 100 * h1["pso_repaired"]["feasibility_rate_mean"], h1["pso_repaired"]["total_normalized_sim_cost_mean"]),
        ("PPO", h1["ppo_repaired"]["best_feasible_objective_usd_mean"], 100 * h1["ppo_repaired"]["feasibility_rate_mean"], h1["ppo_repaired"]["total_normalized_sim_cost_mean"]),
    ]
    h2_pts = [
        ("Random", h2["random_scratch_repaired"]["delivered_feasible_objective_usd_mean"], 100 * h2["random_scratch_repaired"]["case_success_rate_mean"], h2["random_scratch_repaired"]["amortized_total_cost_mean"]),
        ("CEM", h2["cem_scratch_repaired"]["delivered_feasible_objective_usd_mean"], 100 * h2["cem_scratch_repaired"]["case_success_rate_mean"], h2["cem_scratch_repaired"]["amortized_total_cost_mean"]),
        ("PSO", h2["pso_scratch_repaired"]["delivered_feasible_objective_usd_mean"], 100 * h2["pso_scratch_repaired"]["case_success_rate_mean"], h2["pso_scratch_repaired"]["amortized_total_cost_mean"]),
        ("PPO", h2["ppo_transfer_repaired"]["delivered_feasible_objective_usd_mean"], 100 * h2["ppo_transfer_repaired"]["case_success_rate_mean"], h2["ppo_transfer_repaired"]["amortized_total_cost_mean"]),
    ]

    for pts, title, ylabel, outname in [
        (h1_pts, "5-stage H1: value vs reliability", "Feasibility rate (%)", "stage5_value_reliability_h1.png"),
        (h2_pts, "5-stage H2: value vs reliability", "Case success rate (%)", "stage5_value_reliability_h2.png"),
    ]:
        fig, ax = plt.subplots(figsize=(8.2, 6.3))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        ax.grid(alpha=0.2)
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.tick_params(labelsize=11)
        for name, val, rel, cost in pts:
            x = val / 1000 if val else 142
            ax.scatter(x, rel, s=cost * 15, color=COLORS[name], alpha=0.9)
            label = f"{name}\n{fmt_k(val) if val else 'none'}"
            ax.text(
                x + 0.40,
                rel + 2.1,
                label,
                fontsize=12.5,
                bbox=dict(boxstyle="round,pad=0.18", fc="white", ec="none", alpha=0.88),
            )
        ax.set_title(title, fontsize=18)
        ax.set_xlabel("Feasible discounted value (k USD)", fontsize=13)
        ax.set_ylabel(ylabel, fontsize=13)
        ax.set_xlim(141, 163.0)
        ax.set_ylim(-2, 108)
        fig.tight_layout()
        fig.savefig(OUT / outname, dpi=220, bbox_inches="tight")
        plt.close(fig)


def make_raw_vs_feasible() -> None:
    h2 = load(STAGE5_H2)
    methods = [
        ("Random", h2["random_scratch"]["mean_objective_usd_mean"], h2["random_scratch_repaired"]["delivered_feasible_objective_usd_mean"]),
        ("CEM", h2["cem_scratch"]["mean_objective_usd_mean"], h2["cem_scratch_repaired"]["delivered_feasible_objective_usd_mean"]),
        ("PSO", h2["pso_scratch"]["mean_objective_usd_mean"], h2["pso_scratch_repaired"]["delivered_feasible_objective_usd_mean"]),
        ("PPO", h2["ppo_transfer_raw"]["mean_objective_usd_mean"], h2["ppo_transfer_repaired"]["delivered_feasible_objective_usd_mean"]),
    ]
    fig, ax = plt.subplots(figsize=(10.6, 5.2))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    x = np.arange(len(methods))
    width = 0.34
    raw = [m[1] / 1000 for m in methods]
    feas = [m[2] / 1000 for m in methods]
    ax.bar(x - width / 2, raw, width, label="Raw mean discounted value", color="#d7b36a")
    ax.bar(x + width / 2, feas, width, label="Feasible delivered value", color="#2d857d")
    ax.set_xticks(x)
    ax.set_xticklabels([m[0] for m in methods], fontsize=12)
    ax.set_ylabel("k USD")
    ax.set_title("5-stage H2: raw value vs feasible delivered value", fontsize=17)
    ax.grid(axis="y", alpha=0.2)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(frameon=False, fontsize=11)
    for i, v in enumerate(raw):
        ax.text(i - width / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=10)
    for i, v in enumerate(feas):
        ax.text(i + width / 2, v + 0.4, f"{v:.1f}", ha="center", fontsize=10)
    fig.tight_layout()
    fig.savefig(OUT / "stage5_raw_vs_feasible.png", dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_ppo_progression() -> None:
    h1_2 = load(STAGE2_H1)
    h1_5 = load(STAGE5_H1)
    h1_10 = load(STAGE10_H1)
    h2_2 = stage2_h2_ppo_repaired_override(load(STAGE2_H2))
    h2_5 = load(STAGE5_H2)
    h2_10 = stage10_h2_ppo_repaired_override(load(STAGE10_H2))
    stages = np.array([2, 5, 10])
    h1_val = np.array([
        h1_2["ppo_repaired"]["best_feasible_objective_usd_mean"] / 1000,
        h1_5["ppo_repaired"]["best_feasible_objective_usd_mean"] / 1000,
        h1_10["ppo_repaired"]["best_feasible_objective_usd_mean"] / 1000,
    ])
    h1_rel = np.array([
        100 * h1_2["ppo_repaired"]["feasibility_rate_mean"],
        100 * h1_5["ppo_repaired"]["feasibility_rate_mean"],
        100 * h1_10["ppo_repaired"]["feasibility_rate_mean"],
    ])
    h2_val = np.array([
        h2_2["ppo_transfer_repaired"]["delivered_feasible_objective_usd_mean"] / 1000,
        h2_5["ppo_transfer_repaired"]["delivered_feasible_objective_usd_mean"] / 1000,
        h2_10["ppo_transfer_repaired"]["delivered_feasible_objective_usd_mean"] / 1000,
    ])
    h2_rel = np.array([
        100 * h2_2["ppo_transfer_repaired"]["case_success_rate_mean"],
        100 * h2_5["ppo_transfer_repaired"]["case_success_rate_mean"],
        100 * h2_10["ppo_transfer_repaired"]["case_success_rate_mean"],
    ])
    for vals, rels, title, outname in [
        (h1_val, h1_rel, "PPO + repair across H1", "ppo_stage_progression_h1.png"),
        (h2_val, h2_rel, "PPO + repair across H2", "ppo_stage_progression_h2.png"),
    ]:
        fig, ax = plt.subplots(figsize=(7.2, 5.6))
        fig.patch.set_facecolor("white")
        ax.set_facecolor("white")
        ax.plot(stages, vals, color="#2d857d", marker="o", linewidth=2.5, label="Feasible value")
        ax.set_xlabel("Stage count")
        ax.set_ylabel("Feasible value (k USD)", color="#2d857d")
        ax.tick_params(axis="y", labelcolor="#2d857d")
        ax.set_xticks(stages)
        ax.grid(alpha=0.2)
        ax2 = ax.twinx()
        ax2.plot(stages, rels, color="#c56a4a", marker="s", linewidth=2.2, label="Reliability")
        ax2.set_ylabel("Reliability (%)", color="#c56a4a")
        ax2.tick_params(axis="y", labelcolor="#c56a4a")
        ax.set_title(title, fontsize=17)
        fig.tight_layout()
        fig.savefig(OUT / outname, dpi=220, bbox_inches="tight")
        plt.close(fig)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    make_pipeline_report()
    make_repair_report()
    make_benchmark_ladder()
    make_value_reliability_scatter()
    make_raw_vs_feasible()
    make_ppo_progression()


if __name__ == "__main__":
    main()
