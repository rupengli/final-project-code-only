from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


COLORS = {
    "random": "#9aa1a7",
    "random_repaired": "#727a82",
    "cem": "#d99173",
    "cem_repaired": "#bf6a4a",
    "pso": "#c77a62",
    "pso_repaired": "#a85640",
    "ppo_raw": "#62a79f",
    "ppo_repaired": "#2c877d",
}

H1_METHOD_ORDER = [
    ("Random raw", "random"),
    ("Random + repair", "random_repaired"),
    ("CEM raw", "cem"),
    ("CEM + repair", "cem_repaired"),
    ("PSO raw", "pso"),
    ("PSO + repair", "pso_repaired"),
    ("PPO raw", "ppo_raw"),
    ("PPO + repair", "ppo_repaired"),
]

H2_METHOD_ORDER = [
    ("Random raw", "random_scratch"),
    ("Random + repair", "random_scratch_repaired"),
    ("CEM raw", "cem_scratch"),
    ("CEM + repair", "cem_scratch_repaired"),
    ("PSO raw", "pso_scratch"),
    ("PSO + repair", "pso_scratch_repaired"),
    ("PPO raw", "ppo_transfer_raw"),
    ("PPO + repair", "ppo_transfer_repaired"),
]


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def lighten(hex_color: str, factor: float = 0.55) -> str:
    hex_color = hex_color.lstrip("#")
    r = int(hex_color[0:2], 16)
    g = int(hex_color[2:4], 16)
    b = int(hex_color[4:6], 16)
    r = int(r + (255 - r) * factor)
    g = int(g + (255 - g) * factor)
    b = int(b + (255 - b) * factor)
    return f"#{r:02x}{g:02x}{b:02x}"


def fmt_k(value: float | None) -> str:
    if value is None:
        return "none"
    return f"{value / 1000:.1f}k"


def plot_barh(ax, labels, values, colors, title, xlabel, *, percent=False, usd_k=False, hatch_none=False):
    y = np.arange(len(labels))
    clean = [0.0 if v is None else v for v in values]
    bars = ax.barh(y, clean, color=colors, height=0.62)
    if hatch_none:
        for bar, value in zip(bars, values):
            if value is None:
                bar.set_facecolor("#f3f3f3")
                bar.set_edgecolor("#555555")
                bar.set_linewidth(1.2)
                bar.set_hatch("///")
    ax.set_yticks(y)
    ax.set_yticklabels(labels, fontsize=14)
    ax.invert_yaxis()
    ax.set_title(title, fontsize=18.5, pad=6)
    ax.set_xlabel(xlabel, fontsize=14)
    ax.tick_params(axis="x", labelsize=13)
    ax.grid(axis="x", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.1)

    for i, v in enumerate(values):
        if v is None:
            ax.text(0.02, i, "none", transform=ax.get_yaxis_transform(), va="center", ha="left", fontsize=13, color="#3e4650")
            continue
        if percent:
            label = f"{v:.0f}%"
            dx = 2
        elif usd_k:
            label = fmt_k(v * 1000.0) if v < 1000 else fmt_k(v)
            dx = 1.2
        else:
            label = f"{v:.2f}" if v < 10 and abs(v - round(v)) > 1e-6 else f"{v:.1f}"
            dx = 0.35
        ax.text(v + dx, i, label, va="center", ha="left", fontsize=13, color="#3e4650")


def save_single_metric_plot(
    *,
    labels: list[str],
    values: list[float | None],
    colors: list[str],
    title: str,
    xlabel: str,
    save_path: Path,
    xlim: tuple[float, float] | None = None,
    usd_k: bool = False,
):
    fig, ax = plt.subplots(1, 1, figsize=(10.8, 6.4), constrained_layout=False)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    plot_barh(ax, labels, values, colors, title, xlabel, usd_k=usd_k, hatch_none=True)
    if xlim is not None:
        ax.set_xlim(*xlim)
    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.23, right=0.98)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def method_values(summary_methods: dict, ordered_methods: list[tuple[str, str]], key: str, scale: float = 1.0) -> tuple[list[str], list[float | None]]:
    labels: list[str] = []
    values: list[float | None] = []
    for label, method_key in ordered_methods:
        labels.append(label)
        method = summary_methods.get(method_key, {})
        value = method.get(key)
        values.append(None if value is None else float(value) / scale)
    return labels, values


def override_method_value(
    summary_methods: dict,
    method_key: str,
    key: str,
    value: float,
) -> dict:
    copied = json.loads(json.dumps(summary_methods))
    copied.setdefault(method_key, {})
    copied[method_key][key] = value
    return copied


def method_colors(summary_methods: dict, ordered_methods: list[tuple[str, str]], success_key: str) -> list[str]:
    colors: list[str] = []
    for _, method_key in ordered_methods:
        base_key = method_key.replace("_scratch", "")
        base_key = base_key.replace("_transfer", "")
        if base_key not in COLORS:
            base_key = method_key
        success = summary_methods.get(method_key, {}).get(success_key)
        color = COLORS[base_key]
        if success is None or float(success) == 0.0:
            color = lighten(color, 0.35)
        colors.append(color)
    return colors


def generate_h1(summary_path: Path, output_dir: Path, prefix: str) -> None:
    methods = load_json(summary_path)["methods"]
    labels, objective = method_values(methods, H1_METHOD_ORDER, "best_feasible_objective_usd_mean", scale=1000.0)
    _, feasible = method_values(methods, H1_METHOD_ORDER, "feasibility_rate_mean")
    feasible = [None if v is None else 100.0 * v for v in feasible]
    _, cost = method_values(methods, H1_METHOD_ORDER, "total_normalized_sim_cost_mean")
    colors = method_colors(methods, H1_METHOD_ORDER, "feasibility_rate_mean")

    fig, axes = plt.subplots(1, 3, figsize=(17.6, 6.4), constrained_layout=False)
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")

    plot_barh(axes[0], labels, objective, colors, "Feasible discounted value", "k USD", usd_k=True, hatch_none=True)
    x_max = max([v for v in objective if v is not None] + [1.0]) * 1.08
    axes[0].set_xlim(0, x_max)

    plot_barh(axes[1], labels, feasible, colors, "Feasibility rate", "Percent", percent=True)
    axes[1].set_xlim(0, 110)
    axes[1].set_yticklabels([])

    plot_barh(axes[2], labels, cost, colors, "Total cost", "Full-horizon equivalents")
    cost_max = max([v for v in cost if v is not None] + [1.0]) * 1.12
    axes[2].set_xlim(0, cost_max)
    axes[2].set_yticklabels([])

    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.12, right=0.985, wspace=0.14)
    fig.savefig(output_dir / f"h1_{prefix}_updated.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    _, feasible_objective = method_values(methods, H1_METHOD_ORDER, "best_feasible_objective_usd_mean", scale=1000.0)
    save_single_metric_plot(
        labels=labels,
        values=feasible_objective,
        colors=colors,
        title="Feasible discounted value",
        xlabel="k USD",
        save_path=output_dir / f"h1_{prefix}_feasible_updated.png",
        xlim=(0, max([v for v in feasible_objective if v is not None] + [1.0]) * 1.08),
        usd_k=True,
    )


def generate_h2(summary_path: Path, output_dir: Path, prefix: str) -> None:
    methods = load_json(summary_path)["methods"]
    labels, objective = method_values(methods, H2_METHOD_ORDER, "delivered_feasible_objective_usd_mean", scale=1000.0)
    _, success = method_values(methods, H2_METHOD_ORDER, "case_success_rate_mean")
    success = [None if v is None else 100.0 * v for v in success]
    _, cost = method_values(methods, H2_METHOD_ORDER, "amortized_total_cost_mean")
    colors = method_colors(methods, H2_METHOD_ORDER, "case_success_rate_mean")

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 6.4), constrained_layout=False)
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")

    plot_barh(axes[0], labels, objective, colors, "Feasible discounted value", "k USD", usd_k=True, hatch_none=True)
    axes[0].set_xlim(0, max([v for v in objective if v is not None] + [1.0]) * 1.08)

    plot_barh(axes[1], labels, success, colors, "Feasibility rate", "Percent", percent=True)
    axes[1].set_xlim(0, 110)
    axes[1].set_yticklabels([])

    plot_barh(axes[2], labels, cost, colors, "Amortized cost", "Full-horizon equivalents")
    axes[2].set_xlim(0, max([v for v in cost if v is not None] + [1.0]) * 1.12)
    axes[2].set_yticklabels([])

    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.12, right=0.985, wspace=0.14)
    fig.savefig(output_dir / f"h2_{prefix}_updated.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    _, feasible_objective = method_values(methods, H2_METHOD_ORDER, "delivered_feasible_objective_usd_mean", scale=1000.0)
    save_single_metric_plot(
        labels=labels,
        values=feasible_objective,
        colors=colors,
        title="Feasible discounted value",
        xlabel="k USD",
        save_path=output_dir / f"h2_{prefix}_feasible_updated.png",
        xlim=(0, max([v for v in feasible_objective if v is not None] + [1.0]) * 1.08),
        usd_k=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate long-horizon H1/H2 plots from aggregate summaries")
    parser.add_argument("--h1-summary", type=Path, required=True)
    parser.add_argument("--h2-summary", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--prefix", type=str, required=True)
    args = parser.parse_args()

    args.output_dir.mkdir(parents=True, exist_ok=True)
    generate_h1(args.h1_summary, args.output_dir, args.prefix)
    generate_h2(args.h2_summary, args.output_dir, args.prefix)


if __name__ == "__main__":
    main()
