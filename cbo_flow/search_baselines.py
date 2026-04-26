#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import sys

import numpy as np

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from cbo_flow.experiment_utils import (
    default_stage_tsteps,
    evaluate_sequence,
    get_injection_bounds,
    load_base_config,
    objective_value_from_result,
    repair_early_wc_by_stage1_scaling,
)


def positive_part(value: float | None) -> float:
    if value is None:
        return 0.0
    if not np.isfinite(value):
        return 1.0e6
    return max(float(value), 0.0)


def summarize_result(
    result: dict,
    *,
    eval_idx: int,
    simulator_calls: int,
    cumulative_sim_cost: float,
    vars_flat: list[float],
    objective_metric: str,
) -> dict[str, object]:
    feasible = all(value == 1 for value in result["C_ok"])
    violation_l1 = sum(positive_part(result.get(key)) for key in ("g_winj", "g_wprod", "g_liq", "g_wc", "g_wc_early", "g_bt_spread"))
    return {
        "eval_idx": eval_idx,
        "simulator_calls": simulator_calls,
        "normalized_sim_cost": float(result["NORMALIZED_SIM_COST"]),
        "cumulative_sim_cost": cumulative_sim_cost,
        "npv_usd": float(result["NPV_USD"]),
        "discounted_npv_usd": float(result["DISCOUNTED_NPV_USD"]),
        "objective_metric": objective_metric,
        "objective_usd": objective_value_from_result(result, objective_metric),
        "feasible": feasible,
        "violation_l1": violation_l1,
        "g_winj": result.get("g_winj"),
        "g_wprod": result.get("g_wprod"),
        "g_liq": result.get("g_liq"),
        "g_wc": result.get("g_wc"),
        "g_wc_early": result.get("g_wc_early"),
        "g_bt_spread": result.get("g_bt_spread"),
        "vars_flat": [float(value) for value in vars_flat],
    }


def only_early_wc_violated(row: dict[str, object]) -> bool:
    return (
        positive_part(row.get("g_wc_early")) > 0.0
        and positive_part(row.get("g_winj")) <= 0.0
        and positive_part(row.get("g_wprod")) <= 0.0
        and positive_part(row.get("g_liq")) <= 0.0
        and positive_part(row.get("g_wc")) <= 0.0
        and positive_part(row.get("g_bt_spread")) <= 0.0
    )


def evaluate_candidate(
    *,
    base_cfg: dict,
    vars_flat: list[float],
    n_stages: int,
    stage_tsteps: list[int],
    work_dir: Path,
    perm_realization: int | None,
) -> dict:
    return evaluate_sequence(
        base_cfg,
        vars_flat=vars_flat,
        n_stages=n_stages,
        stage_tsteps=stage_tsteps,
        work_dir=work_dir,
        perm_realization=perm_realization,
        cleanup_workdir=True,
    )


def latin_hypercube_candidates(
    *,
    rng: np.random.Generator,
    n_samples: int,
    low_vec: np.ndarray,
    high_vec: np.ndarray,
) -> list[list[float]]:
    dim = len(low_vec)
    lhs = np.empty((n_samples, dim), dtype=np.float64)
    for dim_idx in range(dim):
        perm = rng.permutation(n_samples)
        lhs[:, dim_idx] = (perm + rng.random(n_samples)) / n_samples
    scaled = low_vec + lhs * (high_vec - low_vec)
    return scaled.tolist()


def run_random_search(
    *,
    rng: np.random.Generator,
    base_cfg: dict,
    output_dir: Path,
    n_stages: int,
    stage_tsteps: list[int],
    low: np.ndarray,
    high: np.ndarray,
    eval_budget: int,
    perm_realization: int | None,
    max_concurrent_evals: int,
    objective_metric: str,
) -> list[dict[str, object]]:
    history: list[dict[str, object]] = []
    low_vec = np.tile(low, n_stages)
    high_vec = np.tile(high, n_stages)
    cumulative_sim_cost = 0.0

    batch_size = max(1, max_concurrent_evals)
    for batch_start in range(1, eval_budget + 1, batch_size):
        batch_end = min(eval_budget, batch_start + batch_size - 1)
        tasks: list[tuple[int, list[float], Path]] = []
        for eval_idx in range(batch_start, batch_end + 1):
            candidate = rng.uniform(low_vec, high_vec).tolist()
            tasks.append((eval_idx, candidate, output_dir / f"random_eval_{eval_idx:05d}"))
        with ThreadPoolExecutor(max_workers=batch_size) as executor:
            futures = [
                executor.submit(
                    evaluate_candidate,
                    base_cfg=base_cfg,
                    vars_flat=candidate,
                    n_stages=n_stages,
                    stage_tsteps=stage_tsteps,
                    work_dir=work_dir,
                    perm_realization=perm_realization,
                )
                for _, candidate, work_dir in tasks
            ]
            results = [future.result() for future in futures]
        for (eval_idx, _, _), result in zip(tasks, results):
            cumulative_sim_cost += float(result["NORMALIZED_SIM_COST"])
            row = summarize_result(
                result,
                eval_idx=eval_idx,
                simulator_calls=eval_idx,
                cumulative_sim_cost=cumulative_sim_cost,
                vars_flat=candidate,
                objective_metric=objective_metric,
            )
            row["method"] = "random"
            history.append(row)
            print(
                f"[random {eval_idx}/{eval_budget}] objective={row['objective_usd']:.2f} "
                f"feasible={row['feasible']} violation_l1={row['violation_l1']:.4f} "
                f"cum_cost={row['cumulative_sim_cost']:.2f}"
            )
    return history


def run_lhs_search(
    *,
    rng: np.random.Generator,
    base_cfg: dict,
    output_dir: Path,
    n_stages: int,
    stage_tsteps: list[int],
    low: np.ndarray,
    high: np.ndarray,
    eval_budget: int,
    perm_realization: int | None,
    max_concurrent_evals: int,
    objective_metric: str,
) -> list[dict[str, object]]:
    history: list[dict[str, object]] = []
    low_vec = np.tile(low, n_stages)
    high_vec = np.tile(high, n_stages)
    cumulative_sim_cost = 0.0
    candidates = latin_hypercube_candidates(rng=rng, n_samples=eval_budget, low_vec=low_vec, high_vec=high_vec)

    batch_size = max(1, max_concurrent_evals)
    for batch_start in range(1, eval_budget + 1, batch_size):
        batch_end = min(eval_budget, batch_start + batch_size - 1)
        tasks: list[tuple[int, list[float], Path]] = []
        for eval_idx in range(batch_start, batch_end + 1):
            candidate = candidates[eval_idx - 1]
            tasks.append((eval_idx, candidate, output_dir / f"lhs_eval_{eval_idx:05d}"))
        with ThreadPoolExecutor(max_workers=batch_size) as executor:
            futures = [
                executor.submit(
                    evaluate_candidate,
                    base_cfg=base_cfg,
                    vars_flat=candidate,
                    n_stages=n_stages,
                    stage_tsteps=stage_tsteps,
                    work_dir=work_dir,
                    perm_realization=perm_realization,
                )
                for _, candidate, work_dir in tasks
            ]
            results = [future.result() for future in futures]
        for (eval_idx, _, _), result in zip(tasks, results):
            cumulative_sim_cost += float(result["NORMALIZED_SIM_COST"])
            row = summarize_result(
                result,
                eval_idx=eval_idx,
                simulator_calls=eval_idx,
                cumulative_sim_cost=cumulative_sim_cost,
                vars_flat=candidate,
                objective_metric=objective_metric,
            )
            row["method"] = "lhs"
            history.append(row)
            print(
                f"[lhs {eval_idx}/{eval_budget}] objective={row['objective_usd']:.2f} "
                f"feasible={row['feasible']} violation_l1={row['violation_l1']:.4f} "
                f"cum_cost={row['cumulative_sim_cost']:.2f}"
            )
    return history


def run_cem_search(
    *,
    rng: np.random.Generator,
    base_cfg: dict,
    output_dir: Path,
    n_stages: int,
    stage_tsteps: list[int],
    low: np.ndarray,
    high: np.ndarray,
    eval_budget: int,
    population: int,
    elite_frac: float,
    init_std_frac: float,
    perm_realization: int | None,
    max_concurrent_evals: int,
    objective_metric: str,
) -> list[dict[str, object]]:
    history: list[dict[str, object]] = []
    low_vec = np.tile(low, n_stages)
    high_vec = np.tile(high, n_stages)
    dim = len(low_vec)
    mean = 0.5 * (low_vec + high_vec)
    std = np.maximum((high_vec - low_vec) * init_std_frac, 1.0e-3)
    eval_idx = 0
    iteration = 0
    elite_count = max(1, int(round(population * elite_frac)))
    cumulative_sim_cost = 0.0

    while eval_idx < eval_budget:
        iteration += 1
        batch = min(population, eval_budget - eval_idx)
        candidates = rng.normal(loc=mean, scale=std, size=(batch, dim))
        candidates = np.clip(candidates, low_vec, high_vec)
        batch_rows: list[tuple[dict[str, object], np.ndarray]] = []
        tasks: list[tuple[int, np.ndarray, Path]] = []
        for cand in candidates:
            eval_idx += 1
            tasks.append((eval_idx, cand, output_dir / f"cem_eval_{eval_idx:05d}"))
        with ThreadPoolExecutor(max_workers=max(1, min(max_concurrent_evals, len(tasks)))) as executor:
            futures = [
                executor.submit(
                    evaluate_candidate,
                    base_cfg=base_cfg,
                    vars_flat=cand.tolist(),
                    n_stages=n_stages,
                    stage_tsteps=stage_tsteps,
                    work_dir=work_dir,
                    perm_realization=perm_realization,
                )
                for _, cand, work_dir in tasks
            ]
            results = [future.result() for future in futures]
        for (eval_idx_item, cand, _), result in zip(tasks, results):
            cumulative_sim_cost += float(result["NORMALIZED_SIM_COST"])
            row = summarize_result(
                result,
                eval_idx=eval_idx_item,
                simulator_calls=eval_idx_item,
                cumulative_sim_cost=cumulative_sim_cost,
                vars_flat=cand.tolist(),
                objective_metric=objective_metric,
            )
            row["method"] = "cem"
            row["iteration"] = iteration
            history.append(row)
            batch_rows.append((row, cand))
            print(
                f"[cem iter={iteration} eval={eval_idx_item}/{eval_budget}] objective={row['objective_usd']:.2f} "
                f"feasible={row['feasible']} violation_l1={row['violation_l1']:.4f} "
                f"cum_cost={row['cumulative_sim_cost']:.2f}"
            )

        def rank_key(item: tuple[dict[str, object], np.ndarray]) -> tuple[float, float]:
            row, _ = item
            feasible_bonus = 0.0 if row["feasible"] else 1.0
            return (feasible_bonus, -float(row["objective_usd"]))

        sorted_batch = sorted(batch_rows, key=rank_key)
        elite = np.stack([cand for _, cand in sorted_batch[: min(elite_count, len(sorted_batch))]], axis=0)
        mean = elite.mean(axis=0)
        std = np.maximum(elite.std(axis=0), (high_vec - low_vec) * 0.02)

    return history


def run_pso_search(
    *,
    rng: np.random.Generator,
    base_cfg: dict,
    output_dir: Path,
    n_stages: int,
    stage_tsteps: list[int],
    low: np.ndarray,
    high: np.ndarray,
    eval_budget: int,
    swarm_size: int,
    inertia: float,
    cognitive: float,
    social: float,
    init_vel_frac: float,
    perm_realization: int | None,
    max_concurrent_evals: int,
    objective_metric: str,
) -> list[dict[str, object]]:
    history: list[dict[str, object]] = []
    low_vec = np.tile(low, n_stages)
    high_vec = np.tile(high, n_stages)
    span = high_vec - low_vec
    dim = len(low_vec)
    batch_size = max(1, min(swarm_size, eval_budget))
    positions = rng.uniform(low_vec, high_vec, size=(batch_size, dim))
    velocities = rng.uniform(-span * init_vel_frac, span * init_vel_frac, size=(batch_size, dim))
    personal_best_pos = positions.copy()
    personal_best_rows: list[dict[str, object] | None] = [None] * batch_size
    global_best_pos: np.ndarray | None = None
    global_best_row: dict[str, object] | None = None
    eval_idx = 0
    iteration = 0
    cumulative_sim_cost = 0.0

    def rank_key(row: dict[str, object]) -> tuple[float, float]:
        feasible_bonus = 0.0 if row["feasible"] else 1.0
        return (feasible_bonus, -float(row["objective_usd"]))

    while eval_idx < eval_budget:
        iteration += 1
        batch = min(batch_size, eval_budget - eval_idx)
        tasks: list[tuple[int, int, np.ndarray, Path]] = []
        for particle_idx in range(batch):
            eval_idx += 1
            cand = positions[particle_idx].copy()
            tasks.append((eval_idx, particle_idx, cand, output_dir / f"pso_eval_{eval_idx:05d}"))

        with ThreadPoolExecutor(max_workers=max(1, min(max_concurrent_evals, len(tasks)))) as executor:
            futures = [
                executor.submit(
                    evaluate_candidate,
                    base_cfg=base_cfg,
                    vars_flat=cand.tolist(),
                    n_stages=n_stages,
                    stage_tsteps=stage_tsteps,
                    work_dir=work_dir,
                    perm_realization=perm_realization,
                )
                for _, _, cand, work_dir in tasks
            ]
            results = [future.result() for future in futures]

        for (eval_idx_item, particle_idx, cand, _), result in zip(tasks, results):
            cumulative_sim_cost += float(result["NORMALIZED_SIM_COST"])
            row = summarize_result(
                result,
                eval_idx=eval_idx_item,
                simulator_calls=eval_idx_item,
                cumulative_sim_cost=cumulative_sim_cost,
                vars_flat=cand.tolist(),
                objective_metric=objective_metric,
            )
            row["method"] = "pso"
            row["iteration"] = iteration
            row["particle_idx"] = particle_idx
            history.append(row)
            print(
                f"[pso iter={iteration} eval={eval_idx_item}/{eval_budget}] objective={row['objective_usd']:.2f} "
                f"feasible={row['feasible']} violation_l1={row['violation_l1']:.4f} "
                f"cum_cost={row['cumulative_sim_cost']:.2f}"
            )

            prev_personal = personal_best_rows[particle_idx]
            if prev_personal is None or rank_key(row) < rank_key(prev_personal):
                personal_best_rows[particle_idx] = row
                personal_best_pos[particle_idx] = cand.copy()
            if global_best_row is None or rank_key(row) < rank_key(global_best_row):
                global_best_row = row
                global_best_pos = cand.copy()

        if global_best_pos is None:
            break

        for particle_idx in range(batch_size):
            r1 = rng.random(dim)
            r2 = rng.random(dim)
            cognitive_term = cognitive * r1 * (personal_best_pos[particle_idx] - positions[particle_idx])
            social_term = social * r2 * (global_best_pos - positions[particle_idx])
            velocities[particle_idx] = inertia * velocities[particle_idx] + cognitive_term + social_term
            positions[particle_idx] = np.clip(positions[particle_idx] + velocities[particle_idx], low_vec, high_vec)

    return history


def summarize_delivery_repair(
    history: list[dict[str, object]],
    *,
    base_cfg: dict,
    output_dir: Path,
    n_stages: int,
    stage_tsteps: list[int],
    perm_realization: int | None,
    stage1_scales: list[float],
    top_k: int,
    objective_metric: str,
) -> dict[str, object]:
    raw_total_cost = float(history[-1]["cumulative_sim_cost"]) if history else 0.0
    candidate_pool = sorted(
        [row for row in history if bool(row["feasible"]) or only_early_wc_violated(row)],
        key=lambda row: float(row["objective_usd"]),
        reverse=True,
    )[: max(1, top_k)]

    delivered_best_feasible = None
    delivered_source = None
    candidate_results: list[dict[str, object]] = []
    cumulative_additional_cost = 0.0

    for rank, row in enumerate(candidate_pool, start=1):
        candidate_info = {
            "rank": rank,
            "source_eval_idx": int(row["eval_idx"]),
            "raw_npv_usd": float(row["npv_usd"]),
            "raw_discounted_npv_usd": float(row["discounted_npv_usd"]),
            "raw_objective_usd": float(row["objective_usd"]),
            "raw_feasible": bool(row["feasible"]),
            "raw_constraint_slacks": {
                key: row.get(key) for key in ("g_winj", "g_wprod", "g_liq", "g_wc", "g_wc_early", "g_bt_spread")
            },
            "repair": None,
        }
        if bool(row["feasible"]):
            candidate_info["delivered_feasible"] = True
            candidate_info["delivered_npv_usd"] = float(row["npv_usd"])
            candidate_info["delivered_discounted_npv_usd"] = float(row["discounted_npv_usd"])
            candidate_info["delivered_objective_usd"] = float(row["objective_usd"])
            candidate_info["delivery_additional_normalized_sim_cost"] = 0.0
            candidate_info["delivery_vars_flat"] = [float(value) for value in row["vars_flat"]]
            if delivered_best_feasible is None or float(row["objective_usd"]) > float(delivered_best_feasible["objective_usd"]):
                delivered_best_feasible = {
                    "npv_usd": float(row["npv_usd"]),
                    "discounted_npv_usd": float(row["discounted_npv_usd"]),
                    "objective_metric": objective_metric,
                    "objective_usd": float(row["objective_usd"]),
                    "vars_flat": [float(value) for value in row["vars_flat"]],
                    "source_eval_idx": int(row["eval_idx"]),
                    "delivery_additional_normalized_sim_cost": 0.0,
                    "delivery_total_normalized_sim_cost": raw_total_cost,
                    "delivery_source": "raw_feasible",
                    "constraint_slacks": candidate_info["raw_constraint_slacks"],
                }
                delivered_source = "raw_feasible"
        elif only_early_wc_violated(row):
            repair = repair_early_wc_by_stage1_scaling(
                base_cfg,
                vars_flat=[float(value) for value in row["vars_flat"]],
                n_stages=n_stages,
                stage_tsteps=stage_tsteps,
                work_dir_root=output_dir / "delivery_repair" / f"eval_{int(row['eval_idx']):05d}",
                perm_realization=perm_realization,
                stage1_scales=stage1_scales,
                objective_metric=objective_metric,
            )
            cumulative_additional_cost += float(repair["total_repair_normalized_cost"])
            candidate_info["repair"] = repair
            candidate_info["delivery_additional_normalized_sim_cost"] = float(repair["total_repair_normalized_cost"])
            if repair["best_feasible"] is not None:
                best = repair["best_feasible"]
                candidate_info["delivered_feasible"] = True
                candidate_info["delivered_npv_usd"] = float(best["npv_usd"])
                candidate_info["delivered_discounted_npv_usd"] = float(best["discounted_npv_usd"])
                candidate_info["delivered_objective_usd"] = float(best["objective_usd"])
                candidate_info["delivery_vars_flat"] = [float(value) for value in best["vars_flat"]]
                if delivered_best_feasible is None or float(best["objective_usd"]) > float(delivered_best_feasible["objective_usd"]):
                    delivered_best_feasible = {
                        "npv_usd": float(best["npv_usd"]),
                        "discounted_npv_usd": float(best["discounted_npv_usd"]),
                        "objective_metric": objective_metric,
                        "objective_usd": float(best["objective_usd"]),
                        "vars_flat": [float(value) for value in best["vars_flat"]],
                        "source_eval_idx": int(row["eval_idx"]),
                        "delivery_additional_normalized_sim_cost": float(repair["total_repair_normalized_cost"]),
                        "delivery_total_normalized_sim_cost": raw_total_cost + cumulative_additional_cost,
                        "delivery_source": "repaired_early_wc",
                        "constraint_slacks": best["constraint_slacks"],
                        "repair": repair,
                    }
                    delivered_source = "repaired_early_wc"
            else:
                candidate_info["delivered_feasible"] = False
                candidate_info["delivered_npv_usd"] = None
                candidate_info["delivery_vars_flat"] = None
        else:
            candidate_info["delivered_feasible"] = False
            candidate_info["delivered_npv_usd"] = None
            candidate_info["delivery_additional_normalized_sim_cost"] = 0.0
            candidate_info["delivery_vars_flat"] = None
        candidate_results.append(candidate_info)

    return {
        "candidate_pool_size": len(candidate_pool),
        "top_k": int(top_k),
        "delivery_source": delivered_source,
        "candidate_results": candidate_results,
        "additional_normalized_sim_cost": cumulative_additional_cost,
        "delivered_total_normalized_sim_cost": raw_total_cost + cumulative_additional_cost,
        "delivered_case_success": delivered_best_feasible is not None,
        "delivered_best_feasible": delivered_best_feasible,
    }


def write_outputs(
    history: list[dict[str, object]],
    *,
    output_dir: Path,
    threshold: float | None,
    base_cfg: dict,
    n_stages: int,
    stage_tsteps: list[int],
    perm_realization: int | None,
    delivery_repair_early_wc: bool,
    repair_stage1_scales: list[float],
    delivery_repair_top_k: int,
    objective_metric: str,
) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "history.csv"
    json_path = output_dir / "summary.json"

    fieldnames = [
        "method",
        "iteration",
        "eval_idx",
        "simulator_calls",
        "normalized_sim_cost",
        "cumulative_sim_cost",
        "npv_usd",
        "discounted_npv_usd",
        "objective_usd",
        "feasible",
        "violation_l1",
        "g_winj",
        "g_wprod",
        "g_liq",
        "g_wc",
        "g_wc_early",
        "g_bt_spread",
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in history:
            writer.writerow({name: row.get(name) for name in fieldnames})

    best_feasible = None
    best_overall = None
    calls_to_threshold = None
    normalized_cost_to_threshold = None
    first_feasible = None
    for row in history:
        objective_usd = float(row["objective_usd"])
        if best_overall is None or objective_usd > float(best_overall["objective_usd"]):
            best_overall = row
        if row["feasible"]:
            if first_feasible is None:
                first_feasible = row
            if best_feasible is None or objective_usd > float(best_feasible["objective_usd"]):
                best_feasible = row
            if threshold is not None and calls_to_threshold is None and objective_usd >= threshold:
                calls_to_threshold = int(row["simulator_calls"])
                normalized_cost_to_threshold = float(row["cumulative_sim_cost"])

    summary = {
        "n_evals": len(history),
        "objective_metric": objective_metric,
        "threshold_npv_usd": threshold,
        "mean_objective_usd": None if not history else float(np.mean([float(row["objective_usd"]) for row in history])),
        "mean_npv_usd": None if not history else float(np.mean([float(row["npv_usd"]) for row in history])),
        "mean_discounted_npv_usd": None if not history else float(np.mean([float(row["discounted_npv_usd"]) for row in history])),
        "feasibility_rate": sum(1 for row in history if row["feasible"]) / len(history) if history else 0.0,
        "total_normalized_sim_cost": float(history[-1]["cumulative_sim_cost"]) if history else 0.0,
        "first_feasible": first_feasible,
        "simulator_calls_to_first_feasible": None if first_feasible is None else int(first_feasible["simulator_calls"]),
        "normalized_cost_to_first_feasible": None if first_feasible is None else float(first_feasible["cumulative_sim_cost"]),
        "calls_to_threshold": calls_to_threshold,
        "normalized_cost_to_threshold": normalized_cost_to_threshold,
        "best_overall": best_overall,
        "best_feasible": best_feasible,
        "history_path": str(csv_path.resolve()),
    }
    if delivery_repair_early_wc:
        summary["delivery_repair"] = summarize_delivery_repair(
            history,
            base_cfg=base_cfg,
            output_dir=output_dir,
            n_stages=n_stages,
            stage_tsteps=stage_tsteps,
            perm_realization=perm_realization,
            stage1_scales=repair_stage1_scales,
            top_k=delivery_repair_top_k,
            objective_metric=objective_metric,
        )
    json_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"history: {csv_path.resolve()}")
    print(f"summary: {json_path.resolve()}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run non-learning baselines on the staged Egg control problem")
    parser.add_argument("--config", type=Path, default=Path("cbo_flow/egg_config_30x30x7.yaml"))
    parser.add_argument("--method", choices=["random", "lhs", "cem", "pso"], required=True)
    parser.add_argument("--n-stages", type=int, default=4)
    parser.add_argument("--eval-budget", type=int, default=16)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--perm-realization", type=int, default=None)
    parser.add_argument("--threshold-npv-usd", type=float, default=None)
    parser.add_argument("--objective-metric", choices=["npv_usd", "discounted_npv_usd"], default="npv_usd")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/h1_baselines"))
    parser.add_argument("--population", type=int, default=8)
    parser.add_argument("--elite-frac", type=float, default=0.25)
    parser.add_argument("--init-std-frac", type=float, default=0.30)
    parser.add_argument("--swarm-size", type=int, default=4)
    parser.add_argument("--pso-inertia", type=float, default=0.6)
    parser.add_argument("--pso-cognitive", type=float, default=1.5)
    parser.add_argument("--pso-social", type=float, default=1.5)
    parser.add_argument("--pso-init-vel-frac", type=float, default=0.20)
    parser.add_argument("--max-concurrent-evals", type=int, default=4)
    parser.add_argument("--delivery-repair-early-wc", action="store_true")
    parser.add_argument("--repair-stage1-scales", type=float, nargs="*", default=[0.95, 0.9, 0.85, 0.8, 0.75])
    parser.add_argument("--delivery-repair-top-k", type=int, default=3)
    args = parser.parse_args()

    repo_root, base_cfg = load_base_config(args.config)
    rng = np.random.default_rng(args.seed)
    low, high = get_injection_bounds(base_cfg)
    stage_tsteps = default_stage_tsteps(base_cfg, n_stages=args.n_stages)

    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir = output_dir / f"{args.method}_s{args.seed}_n{args.n_stages}"

    if args.method == "random":
        history = run_random_search(
            rng=rng,
            base_cfg=base_cfg,
            output_dir=output_dir,
            n_stages=args.n_stages,
            stage_tsteps=stage_tsteps,
            low=low,
            high=high,
            eval_budget=args.eval_budget,
            perm_realization=args.perm_realization,
            max_concurrent_evals=args.max_concurrent_evals,
            objective_metric=args.objective_metric,
        )
    elif args.method == "lhs":
        history = run_lhs_search(
            rng=rng,
            base_cfg=base_cfg,
            output_dir=output_dir,
            n_stages=args.n_stages,
            stage_tsteps=stage_tsteps,
            low=low,
            high=high,
            eval_budget=args.eval_budget,
            perm_realization=args.perm_realization,
            max_concurrent_evals=args.max_concurrent_evals,
            objective_metric=args.objective_metric,
        )
    elif args.method == "cem":
        history = run_cem_search(
            rng=rng,
            base_cfg=base_cfg,
            output_dir=output_dir,
            n_stages=args.n_stages,
            stage_tsteps=stage_tsteps,
            low=low,
            high=high,
            eval_budget=args.eval_budget,
            population=args.population,
            elite_frac=args.elite_frac,
            init_std_frac=args.init_std_frac,
            perm_realization=args.perm_realization,
            max_concurrent_evals=args.max_concurrent_evals,
            objective_metric=args.objective_metric,
        )
    else:
        history = run_pso_search(
            rng=rng,
            base_cfg=base_cfg,
            output_dir=output_dir,
            n_stages=args.n_stages,
            stage_tsteps=stage_tsteps,
            low=low,
            high=high,
            eval_budget=args.eval_budget,
            swarm_size=args.swarm_size,
            inertia=args.pso_inertia,
            cognitive=args.pso_cognitive,
            social=args.pso_social,
            init_vel_frac=args.pso_init_vel_frac,
            perm_realization=args.perm_realization,
            max_concurrent_evals=args.max_concurrent_evals,
            objective_metric=args.objective_metric,
        )
    write_outputs(
        history,
        output_dir=output_dir,
        threshold=args.threshold_npv_usd,
        base_cfg=base_cfg,
        n_stages=args.n_stages,
        stage_tsteps=stage_tsteps,
        perm_realization=args.perm_realization,
        delivery_repair_early_wc=args.delivery_repair_early_wc,
        repair_stage1_scales=[float(value) for value in args.repair_stage1_scales],
        delivery_repair_top_k=args.delivery_repair_top_k,
        objective_metric=args.objective_metric,
    )


if __name__ == "__main__":
    main()
