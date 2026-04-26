from __future__ import annotations

import json
import tempfile
from pathlib import Path

from regenerate_long_horizon_plots import generate_h1, generate_h2


ROOT = Path("/mnt/SHARE/AAI/Final_Project_Organized/slides/source")
ASSETS = ROOT / "assets"


def prefer_existing(*paths: Path) -> Path:
    for path in paths:
        if path.exists():
            return path
    return paths[0]


H1_SUMMARY = prefer_existing(
    Path("/mnt/SHARE/cBO/runs/h1_suite_discounted_stage5_final_v2/aggregate_summary.json"),
    Path("/mnt/SHARE/cBO/runs/h1_suite_discounted_stage5_pilot_v1/aggregate_summary.json"),
)

H2_SUMMARY = prefer_existing(
    Path("/mnt/SHARE/cBO/runs/h2_transfer_discounted_stage5_final_v2/aggregate_summary.json"),
)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def stage5_h1_summary() -> Path:
    if H1_SUMMARY.exists() and "final_v2" in str(H1_SUMMARY):
        return H1_SUMMARY

    h1 = load_json(Path("/mnt/SHARE/cBO/runs/h1_suite_discounted_stage5_pilot_v1/aggregate_summary.json"))
    pso = load_json(Path("/mnt/SHARE/cBO/runs/pso_discounted_stage5_pilot_v1/aggregate_summary.json"))
    h1["methods"]["pso"] = {
        "method": "pso",
        "n_seeds": pso["n_seeds"],
        "mean_objective_usd_mean": pso["metrics"]["mean_objective_usd_mean"],
        "mean_npv_usd_mean": pso["metrics"]["mean_npv_usd_mean"],
        "mean_discounted_npv_usd_mean": pso["metrics"]["mean_discounted_npv_usd_mean"],
        "best_feasible_objective_usd_mean": pso["metrics"]["best_feasible_objective_usd_mean"],
        "feasibility_rate_mean": pso["metrics"]["feasibility_rate_mean"],
        "total_normalized_sim_cost_mean": 40.0,
    }
    h1["methods"]["pso_repaired"] = {
        "method": "pso_repaired",
        "n_seeds": pso["n_seeds"],
        "mean_objective_usd_mean": pso["metrics"]["mean_objective_usd_mean"] if pso["metrics"]["delivered_objective_usd_mean"] is None else pso["metrics"]["delivered_objective_usd_mean"],
        "mean_npv_usd_mean": pso["metrics"]["mean_npv_usd_mean"] if pso["metrics"]["delivered_npv_usd_mean"] is None else pso["metrics"]["delivered_npv_usd_mean"],
        "mean_discounted_npv_usd_mean": pso["metrics"]["mean_discounted_npv_usd_mean"] if pso["metrics"]["delivered_objective_usd_mean"] is None else pso["metrics"]["delivered_objective_usd_mean"],
        "best_feasible_objective_usd_mean": pso["metrics"]["delivered_objective_usd_mean"],
        "feasibility_rate_mean": pso["metrics"]["delivered_success_rate"],
        "total_normalized_sim_cost_mean": pso["metrics"]["delivered_total_normalized_sim_cost_mean"],
    }

    temp = tempfile.NamedTemporaryFile("w", suffix="_stage5_h1_summary.json", delete=False)
    with temp:
        json.dump(h1, temp, indent=2)
        temp.write("\n")
    return Path(temp.name)


def stage5_h2_pilot_summary() -> Path:
    ppo = load_json(Path("/mnt/SHARE/cBO/runs/h2_transfer_discounted_stage5_pilot_v1/ppo_transfer/seed_0/perm_2/transfer_summary.json"))
    random = load_json(Path("/mnt/SHARE/cBO/runs/h2_transfer_discounted_stage5_pilot_v1/random_perm2/random_s0_n5/summary.json"))
    cem = load_json(Path("/mnt/SHARE/cBO/runs/h2_transfer_discounted_stage5_pilot_v1/cem_perm2/cem_s0_n5/summary.json"))
    pso = load_json(Path("/mnt/SHARE/cBO/runs/h2_transfer_discounted_stage5_pilot_v1/pso_perm2/pso_s0_n5/summary.json"))

    def max_repair(summary: dict) -> float | None:
        values: list[float] = []
        for candidate in summary.get("delivery_repair", {}).get("candidate_results", []):
            for row in candidate.get("repair", {}).get("history", []):
                value = row.get("objective_usd")
                if value is not None:
                    values.append(float(value))
        return max(values) if values else None

    methods = {
        "random_scratch": {
            "mean_objective_usd_mean": float(random["best_overall"]["objective_usd"]),
            "case_success_rate_mean": 1.0 if random.get("best_feasible") is not None else 0.0,
            "amortized_total_cost_mean": float(random["total_normalized_sim_cost"]),
            "delivered_feasible_objective_usd_mean": None if random.get("best_feasible") is None else float(random["best_feasible"]["objective_usd"]),
        },
        "random_scratch_repaired": {
            "mean_objective_usd_mean": max_repair(random),
            "case_success_rate_mean": 1.0 if random.get("delivery_repair", {}).get("delivered_case_success") else 0.0,
            "amortized_total_cost_mean": float(random["delivery_repair"]["delivered_total_normalized_sim_cost"]),
            "delivered_feasible_objective_usd_mean": None
            if random.get("delivery_repair", {}).get("delivered_best_feasible") is None
            else float(random["delivery_repair"]["delivered_best_feasible"]["objective_usd"]),
        },
        "cem_scratch": {
            "mean_objective_usd_mean": float(cem["best_overall"]["objective_usd"]),
            "case_success_rate_mean": 1.0 if cem.get("best_feasible") is not None else 0.0,
            "amortized_total_cost_mean": float(cem["total_normalized_sim_cost"]),
            "delivered_feasible_objective_usd_mean": None if cem.get("best_feasible") is None else float(cem["best_feasible"]["objective_usd"]),
        },
        "cem_scratch_repaired": {
            "mean_objective_usd_mean": max_repair(cem),
            "case_success_rate_mean": 1.0 if cem.get("delivery_repair", {}).get("delivered_case_success") else 0.0,
            "amortized_total_cost_mean": float(cem["delivery_repair"]["delivered_total_normalized_sim_cost"]),
            "delivered_feasible_objective_usd_mean": None
            if cem.get("delivery_repair", {}).get("delivered_best_feasible") is None
            else float(cem["delivery_repair"]["delivered_best_feasible"]["objective_usd"]),
        },
        "pso_scratch": {
            "mean_objective_usd_mean": float(pso["best_overall"]["objective_usd"]),
            "case_success_rate_mean": 1.0 if pso.get("best_feasible") is not None else 0.0,
            "amortized_total_cost_mean": float(pso["total_normalized_sim_cost"]),
            "delivered_feasible_objective_usd_mean": None if pso.get("best_feasible") is None else float(pso["best_feasible"]["objective_usd"]),
        },
        "pso_scratch_repaired": {
            "mean_objective_usd_mean": max_repair(pso),
            "case_success_rate_mean": 1.0 if pso.get("delivery_repair", {}).get("delivered_case_success") else 0.0,
            "amortized_total_cost_mean": float(pso["delivery_repair"]["delivered_total_normalized_sim_cost"]),
            "delivered_feasible_objective_usd_mean": None
            if pso.get("delivery_repair", {}).get("delivered_best_feasible") is None
            else float(pso["delivery_repair"]["delivered_best_feasible"]["objective_usd"]),
        },
        "ppo_transfer_raw": {
            "mean_objective_usd_mean": float(ppo["raw"]["mean_objective_usd"]),
            "case_success_rate_mean": float(ppo["raw"]["case_success"]),
            "amortized_total_cost_mean": float(ppo["raw"]["deployment_normalized_sim_cost"]),
            "delivered_feasible_objective_usd_mean": ppo["raw"]["delivered_feasible_objective_usd"],
        },
        "ppo_transfer_repaired": {
            "mean_objective_usd_mean": float(ppo["repaired"]["mean_objective_usd"]),
            "case_success_rate_mean": float(ppo["repaired"]["case_success"]),
            "amortized_total_cost_mean": float(ppo["repaired"]["deployment_normalized_sim_cost"]),
            "delivered_feasible_objective_usd_mean": ppo["repaired"]["delivered_feasible_objective_usd"],
        },
    }

    temp = tempfile.NamedTemporaryFile("w", suffix="_stage5_h2_pilot_summary.json", delete=False)
    with temp:
        json.dump({"methods": methods}, temp, indent=2)
        temp.write("\n")
    return Path(temp.name)


if __name__ == "__main__":
    generate_h1(stage5_h1_summary(), ASSETS, "stage5")
    generate_h2(H2_SUMMARY if H2_SUMMARY.exists() else stage5_h2_pilot_summary(), ASSETS, "stage5")
