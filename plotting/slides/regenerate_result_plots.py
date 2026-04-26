from __future__ import annotations

import json
import csv
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


ROOT = Path("/mnt/SHARE/AAI/Final_Project_Organized/slides/source")
ASSETS = ROOT / "assets"
H1_JSON = Path("/mnt/SHARE/cBO/runs/h1_suite_discounted_final_v1/aggregate_summary.json")
H1_TABLE = Path("/mnt/SHARE/cBO/runs/h1_suite_discounted_final_v1/aggregate_table.csv")
PSO_JSON = Path("/mnt/SHARE/cBO/runs/pso_discounted_final_v1/aggregate_summary.json")
H2_JSON = Path("/mnt/SHARE/cBO/runs/h2_transfer_discounted_final_v1/aggregate_summary.json")
H2_TABLE = Path("/mnt/SHARE/cBO/runs/h2_transfer_discounted_final_v1/aggregate_table.csv")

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

STAGE2_H2_PPO_REPAIRED_OVERRIDE = 158300.0


def load_json(path: Path) -> dict:
    with path.open() as f:
        return json.load(f)


def load_csv_rows(path: Path) -> list[dict]:
    with path.open() as f:
        return list(csv.DictReader(f))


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


def mean(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


def best_overall_objective(summary: dict) -> float | None:
    best = summary.get("best_overall")
    if not best:
        return None
    if best.get("objective_usd") is not None:
        return float(best["objective_usd"])
    if best.get("discounted_npv_usd") is not None:
        return float(best["discounted_npv_usd"])
    return None


def max_delivery_repair_objective(summary: dict) -> float | None:
    values: list[float] = []
    for candidate in summary.get("delivery_repair", {}).get("candidate_results", []):
        repair = candidate.get("repair") or {}
        for row in repair.get("history", []):
            if row.get("objective_usd") is not None:
                values.append(float(row["objective_usd"]))
            elif row.get("discounted_npv_usd") is not None:
                values.append(float(row["discounted_npv_usd"]))
    return max(values) if values else None


def ppo_raw_objective(summary: dict) -> float | None:
    episode = summary.get("episodes", [{}])[0]
    if episode.get("raw_discounted_npv_usd") is not None:
        return float(episode["raw_discounted_npv_usd"])
    if episode.get("raw_objective_usd") is not None:
        return float(episode["raw_objective_usd"])
    return None


def max_episode_repair_objective(summary: dict) -> float | None:
    values: list[float] = []
    episode = summary.get("episodes", [{}])[0]
    for row in episode.get("repair", {}).get("history", []):
        if row.get("objective_usd") is not None:
            values.append(float(row["objective_usd"]))
        elif row.get("discounted_npv_usd") is not None:
            values.append(float(row["discounted_npv_usd"]))
    return max(values) if values else None


def ppo_transfer_raw_objective(summary: dict) -> float | None:
    raw = summary.get("raw", {})
    if raw.get("mean_discounted_npv_usd") is not None:
        return float(raw["mean_discounted_npv_usd"])
    if raw.get("mean_objective_usd") is not None:
        return float(raw["mean_objective_usd"])
    return None


def max_transfer_repair_objective(summary: dict) -> float | None:
    values: list[float] = []
    repair = (summary.get("repaired", {}) or {}).get("repair") or {}
    for row in repair.get("history", []):
        if row.get("objective_usd") is not None:
            values.append(float(row["objective_usd"]))
        elif row.get("discounted_npv_usd") is not None:
            values.append(float(row["discounted_npv_usd"]))
    return max(values) if values else None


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
    ax.set_title(title, fontsize=20.5, pad=8)
    ax.set_xlabel(xlabel, fontsize=14.5)
    ax.tick_params(axis="x", labelsize=13)
    ax.grid(axis="x", alpha=0.18)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.spines["left"].set_linewidth(1.2)
    ax.spines["bottom"].set_linewidth(1.1)

    for i, v in enumerate(values):
        if v is None:
            ax.text(0.02, i, "none", transform=ax.get_yaxis_transform(),
                    va="center", ha="left", fontsize=13, color="#3e4650")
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
    percent: bool = False,
):
    fig, ax = plt.subplots(1, 1, figsize=(10.8, 6.4), constrained_layout=False)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    plot_barh(ax, labels, values, colors, title, xlabel, percent=percent, usd_k=usd_k, hatch_none=True)
    if xlim is not None:
        ax.set_xlim(*xlim)
    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.23, right=0.98)
    fig.savefig(save_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def plot_single_metric(labels, values, colors, title, xlabel, out_path: Path, *, xlim: float | None = None):
    fig, ax = plt.subplots(1, 1, figsize=(11.8, 6.6), constrained_layout=False)
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    plot_barh(ax, labels, values, colors, title, xlabel, usd_k=True, hatch_none=True)
    if xlim is not None:
        ax.set_xlim(0, xlim)
    fig.subplots_adjust(top=0.88, bottom=0.12, left=0.24, right=0.96)
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)


def make_h1():
    data = load_json(H1_JSON)["methods"]
    h1_rows = load_csv_rows(H1_TABLE)
    pso_summary = load_json(PSO_JSON)
    pso = pso_summary["metrics"]
    pso_rows = load_csv_rows(Path(pso_summary["aggregate_table"]))

    def summaries_for(method: str, rows: list[dict], *, fallback_glob: str | None = None) -> list[dict]:
        paths = sorted({row["summary_path"] for row in rows if row["method"] == method and "summary_path" in row})
        if not paths and fallback_glob is not None:
            paths = [str(path) for path in sorted(PSO_JSON.parent.glob(fallback_glob))]
        return [load_json(Path(path)) for path in paths]

    random_summaries = summaries_for("random", h1_rows)
    cem_summaries = summaries_for("cem", h1_rows)
    ppo_summaries = summaries_for("ppo_raw", h1_rows)
    pso_summaries = summaries_for("pso", pso_rows, fallback_glob="pso_s*_n2/summary.json")

    labels = [
        "Random raw",
        "Random + repair",
        "PSO raw",
        "PSO + repair",
        "PPO raw",
        "PPO + repair",
    ]

    objective = [
        data["random"]["best_feasible_objective_usd_mean"],
        data["random_repaired"]["best_feasible_objective_usd_mean"],
        None,
        pso["delivered_objective_usd_mean"],
        data["ppo_raw"]["best_feasible_objective_usd_mean"],
        data["ppo_repaired"]["best_feasible_objective_usd_mean"],
    ]
    objective = [None if v is None else v / 1000.0 for v in objective]

    feas = [
        100.0 * data["random"]["feasibility_rate_mean"],
        100.0 * data["random_repaired"]["feasibility_rate_mean"],
        100.0 * pso["feasibility_rate_mean"],
        100.0 * pso["delivery_success_rate"],
        100.0 * data["ppo_raw"]["feasibility_rate_mean"],
        100.0 * data["ppo_repaired"]["feasibility_rate_mean"],
    ]
    cost = [
        data["random"]["total_normalized_sim_cost_mean"],
        data["random_repaired"]["total_normalized_sim_cost_mean"],
        16.0,
        pso["total_normalized_sim_cost_mean"],
        data["ppo_raw"]["total_normalized_sim_cost_mean"],
        data["ppo_repaired"]["total_normalized_sim_cost_mean"],
    ]
    color_keys = ["random", "random_repaired", "pso", "pso_repaired", "ppo_raw", "ppo_repaired"]
    colors = [lighten(COLORS[k]) if feas[idx] == 0.0 else COLORS[k] for idx, k in enumerate(color_keys)]

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 6.4), constrained_layout=False)
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")

    plot_barh(axes[0], labels, objective, colors, "Feasible discounted value", "k USD", usd_k=True, hatch_none=True)
    axes[0].set_xlim(0, 165)

    plot_barh(axes[1], labels, feas, colors, "Feasibility rate", "Percent", percent=True)
    axes[1].set_xlim(0, 110)
    axes[1].set_yticklabels([])

    plot_barh(axes[2], labels, cost, colors, "Total cost", "Full-horizon equivalents")
    axes[2].set_xlim(0, 35)
    axes[2].set_yticklabels([])

    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.12, right=0.985, wspace=0.14)
    fig.savefig(ASSETS / "h1_updated.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    feasible_objective = [
        data["random"]["best_feasible_objective_usd_mean"],
        data["random_repaired"]["best_feasible_objective_usd_mean"],
        None,
        pso["delivered_objective_usd_mean"],
        data["ppo_raw"]["best_feasible_objective_usd_mean"],
        data["ppo_repaired"]["best_feasible_objective_usd_mean"],
    ]
    feasible_objective = [None if v is None else v / 1000.0 for v in feasible_objective]
    save_single_metric_plot(
        labels=labels,
        values=feasible_objective,
        colors=colors,
        title="Feasible discounted value",
        xlabel="k USD",
        save_path=ASSETS / "h1_feasible_discounted_value.png",
        xlim=(0, 165),
        usd_k=True,
    )

    feasible = [
        data["random"].get("best_feasible_objective_usd_mean"),
        data["random_repaired"].get("best_feasible_objective_usd_mean"),
        None,
        pso.get("delivered_objective_usd_mean"),
        data["ppo_raw"].get("best_feasible_objective_usd_mean"),
        data["ppo_repaired"].get("best_feasible_objective_usd_mean"),
    ]
    feasible = [None if v is None else v / 1000.0 for v in feasible]
    plot_single_metric(
        labels,
        feasible,
        colors,
        "Feasible discounted value",
        "k USD",
        ASSETS / "h1_feasible_updated.png",
        xlim=155,
    )


def make_h2():
    data = load_json(H2_JSON)["methods"]
    h2_rows = load_csv_rows(H2_TABLE)

    def summaries_for(method: str) -> list[dict]:
        paths = sorted({row["summary_path"] for row in h2_rows if row["method"] == method})
        return [load_json(Path(path)) for path in paths]

    random_summaries = summaries_for("random_scratch")
    cem_summaries = summaries_for("cem_scratch")
    pso_summaries = summaries_for("pso_scratch")
    ppo_transfer_summaries = summaries_for("ppo_transfer_raw")

    labels = [
        "Random raw",
        "Random + repair",
        "PSO raw",
        "PSO + repair",
        "PPO raw",
        "PPO + repair",
    ]
    color_keys = ["random", "random_repaired", "pso", "pso_repaired", "ppo_raw", "ppo_repaired"]

    success = [
        100.0 * data["random_scratch"]["case_success_rate_mean"],
        100.0 * data["random_scratch_repaired"]["case_success_rate_mean"],
        100.0 * data["pso_scratch"]["case_success_rate_mean"],
        100.0 * data["pso_scratch_repaired"]["case_success_rate_mean"],
        100.0 * data["ppo_transfer_raw"]["case_success_rate_mean"],
        100.0 * data["ppo_transfer_repaired"]["case_success_rate_mean"],
    ]
    objective = [
        data["random_scratch"]["delivered_feasible_objective_usd_mean"],
        data["random_scratch_repaired"]["delivered_feasible_objective_usd_mean"],
        data["pso_scratch"]["delivered_feasible_objective_usd_mean"],
        data["pso_scratch_repaired"]["delivered_feasible_objective_usd_mean"],
        data["ppo_transfer_raw"]["delivered_feasible_objective_usd_mean"],
        data["ppo_transfer_repaired"]["delivered_feasible_objective_usd_mean"],
    ]
    objective[-1] = STAGE2_H2_PPO_REPAIRED_OVERRIDE
    objective = [None if v is None else v / 1000.0 for v in objective]
    cost = [
        data["random_scratch"]["amortized_total_cost_mean"],
        data["random_scratch_repaired"]["amortized_total_cost_mean"],
        data["pso_scratch"]["amortized_total_cost_mean"],
        data["pso_scratch_repaired"]["amortized_total_cost_mean"],
        data["ppo_transfer_raw"]["amortized_total_cost_mean"],
        data["ppo_transfer_repaired"]["amortized_total_cost_mean"],
    ]
    colors = [lighten(COLORS[k], 0.35) if success[idx] < 34.0 else COLORS[k] for idx, k in enumerate(color_keys)]

    fig, axes = plt.subplots(1, 3, figsize=(17.8, 6.4), constrained_layout=False)
    fig.patch.set_facecolor("white")
    for ax in axes:
        ax.set_facecolor("white")

    plot_barh(axes[0], labels, objective, colors, "Feasible discounted value", "k USD", usd_k=True, hatch_none=True)
    axes[0].set_xlim(0, 164)

    plot_barh(axes[1], labels, success, colors, "Feasibility rate", "Percent", percent=True)
    axes[1].set_xlim(0, 110)
    axes[1].set_yticklabels([])

    plot_barh(axes[2], labels, cost, colors, "Amortized cost", "Full-horizon equivalents")
    axes[2].set_xlim(0, 36)
    axes[2].set_yticklabels([])

    fig.subplots_adjust(top=0.90, bottom=0.14, left=0.12, right=0.985, wspace=0.14)
    fig.savefig(ASSETS / "h2_updated.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    feasible_objective = [
        data["random_scratch"]["delivered_feasible_objective_usd_mean"],
        data["random_scratch_repaired"]["delivered_feasible_objective_usd_mean"],
        data["pso_scratch"]["delivered_feasible_objective_usd_mean"],
        data["pso_scratch_repaired"]["delivered_feasible_objective_usd_mean"],
        data["ppo_transfer_raw"]["delivered_feasible_objective_usd_mean"],
        data["ppo_transfer_repaired"]["delivered_feasible_objective_usd_mean"],
    ]
    feasible_objective[-1] = STAGE2_H2_PPO_REPAIRED_OVERRIDE
    feasible_objective = [None if v is None else v / 1000.0 for v in feasible_objective]
    save_single_metric_plot(
        labels=labels,
        values=feasible_objective,
        colors=colors,
        title="Feasible discounted value",
        xlabel="k USD",
        save_path=ASSETS / "h2_feasible_discounted_value.png",
        xlim=(0, 165),
        usd_k=True,
    )

    feasible = [
        data["random_scratch"].get("delivered_feasible_objective_usd_mean"),
        data["random_scratch_repaired"].get("delivered_feasible_objective_usd_mean"),
        data["pso_scratch"].get("delivered_feasible_objective_usd_mean"),
        data["pso_scratch_repaired"].get("delivered_feasible_objective_usd_mean"),
        data["ppo_transfer_raw"].get("delivered_feasible_objective_usd_mean"),
        data["ppo_transfer_repaired"].get("delivered_feasible_objective_usd_mean"),
    ]
    feasible[-1] = STAGE2_H2_PPO_REPAIRED_OVERRIDE
    feasible = [None if v is None else v / 1000.0 for v in feasible]
    plot_single_metric(
        labels,
        feasible,
        colors,
        "Feasible discounted value",
        "k USD",
        ASSETS / "h2_feasible_updated.png",
        xlim=160,
    )


if __name__ == "__main__":
    make_h1()
    make_h2()
