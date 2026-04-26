#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path
from typing import Any

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from stable_baselines3 import PPO

from cbo_flow.experiment_utils import load_base_config
from cbo_flow.train_ppo import evaluate_policy, make_env


def run_command(cmd: list[str], *, cwd: Path) -> None:
    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def load_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def maybe_mean(values: list[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return None
    return float(statistics.fmean(clean))


def maybe_std(values: list[float | None]) -> float | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return None
    if len(clean) < 2:
        return 0.0
    return float(statistics.stdev(clean))


def metric_from_baseline_summary(
    *,
    method: str,
    summary: dict[str, Any],
    test_perm_realization: int,
    seed: int,
    summary_path: Path,
    repaired: bool,
) -> dict[str, Any]:
    objective_metric = str(summary.get("objective_metric", "npv_usd"))
    best_overall = summary.get("best_overall")

    def best_repair_value_from_delivery() -> tuple[float | None, float | None, float | None]:
        best_objective = None
        best_npv = None
        best_discounted = None
        for candidate in summary.get("delivery_repair", {}).get("candidate_results", []):
            repair = candidate.get("repair") or {}
            for row in repair.get("history", []):
                objective = row.get("objective_usd")
                npv = row.get("npv_usd")
                discounted = row.get("discounted_npv_usd")
                if objective is None and npv is None:
                    continue
                objective_value = float(objective if objective is not None else npv)
                if best_objective is None or objective_value > best_objective:
                    best_objective = objective_value
                    best_npv = None if npv is None else float(npv)
                    best_discounted = None if discounted is None else float(discounted)
        return best_objective, best_npv, best_discounted

    if repaired:
        delivery = summary.get("delivery_repair", {})
        best_feasible = delivery.get("delivered_best_feasible")
        case_success = bool(delivery.get("delivered_case_success", False) and best_feasible is not None)
        delivered_cost = float(delivery.get("delivered_total_normalized_sim_cost", summary.get("total_normalized_sim_cost", 0.0)))
        first_feasible_cost = delivered_cost if case_success else None
        mean_objective_usd, mean_npv_usd, mean_discounted_npv_usd = best_repair_value_from_delivery()
    else:
        best_feasible = summary.get("best_feasible")
        case_success = best_feasible is not None
        delivered_cost = float(summary.get("total_normalized_sim_cost", 0.0))
        first_feasible_cost = None if summary.get("normalized_cost_to_first_feasible") is None else float(summary["normalized_cost_to_first_feasible"])
        mean_npv_usd = None if best_overall is None else float(best_overall["npv_usd"])
        mean_discounted_npv_usd = None if best_overall is None else float(best_overall.get("discounted_npv_usd", best_overall["npv_usd"]))
        mean_objective_usd = None if best_overall is None else float(best_overall.get("objective_usd", best_overall["npv_usd"]))
    return {
        "method": method,
        "seed": int(seed),
        "test_perm_realization": int(test_perm_realization),
        "objective_metric": objective_metric,
        "mean_objective_usd": mean_objective_usd,
        "mean_npv_usd": mean_npv_usd,
        "mean_discounted_npv_usd": mean_discounted_npv_usd,
        "delivered_feasible_objective_usd": None if best_feasible is None else float(best_feasible.get("objective_usd", best_feasible["npv_usd"])),
        "delivered_feasible_npv_usd": None if best_feasible is None else float(best_feasible["npv_usd"]),
        "delivered_feasible_discounted_npv_usd": None if best_feasible is None else float(best_feasible.get("discounted_npv_usd", best_feasible["npv_usd"])),
        "case_success": 1.0 if case_success else 0.0,
        "feasibility_rate": 1.0 if (repaired and case_success) else float(summary.get("feasibility_rate", 0.0)),
        "deployment_normalized_sim_cost": delivered_cost,
        "amortized_total_cost": delivered_cost,
        "normalized_cost_to_first_feasible": first_feasible_cost,
        "total_normalized_training_cost": 0.0,
        "summary_path": str(summary_path.resolve()),
    }


def evaluate_transfer_case(
    *,
    model_path: Path,
    config_path: Path,
    n_stages: int,
    seed: int,
    test_perm_realization: int,
    episode_root: Path,
    eval_repair_early_wc: bool,
    repair_stage1_scales: list[float],
    reward_config: dict[str, Any],
    objective_metric: str,
) -> dict[str, Any]:
    model = PPO.load(model_path)
    env = make_env(
        config_path=config_path.resolve(),
        n_stages=n_stages,
        seed=seed,
        perm_realizations=[test_perm_realization],
        episode_root=episode_root,
        objective_metric=objective_metric,
        npv_scale=float(reward_config.get("npv_scale", 1.0e-5)),
        violation_penalty=float(reward_config.get("violation_penalty", 5.0)),
        slack_penalty_scale=float(reward_config.get("slack_penalty_scale", 0.25)),
        wc_early_penalty_weight=float(reward_config.get("wc_early_penalty_weight", 1.0)),
        terminal_npv_bonus_scale=float(reward_config.get("terminal_npv_bonus_scale", 0.0)),
        terminal_feasible_bonus=float(reward_config.get("terminal_feasible_bonus", 0.0)),
        terminal_infeasible_penalty=float(reward_config.get("terminal_infeasible_penalty", 0.0)),
    )
    rows = evaluate_policy(
        model,
        env,
        episodes=1,
        seed=seed,
        repair_early_wc=eval_repair_early_wc,
        repair_stage1_scales=repair_stage1_scales,
        objective_metric=objective_metric,
    )
    row = rows[0]
    raw_objective = float(row.get("raw_objective_usd", row.get("objective_usd", row["npv_usd"])))
    raw_npv = float(row.get("raw_npv_usd", row["npv_usd"]))
    raw_discounted_npv = float(row.get("raw_discounted_npv_usd", row.get("discounted_npv_usd", row["npv_usd"])))
    raw_feasible = bool(row.get("raw_feasible", row["feasible"]))
    raw_cost = float(row.get("raw_normalized_sim_cost", row["normalized_sim_cost"]))
    repaired_objective = float(row.get("objective_usd", row["npv_usd"]))
    repaired_npv = float(row["npv_usd"])
    repaired_discounted_npv = float(row.get("discounted_npv_usd", row["npv_usd"]))
    repaired_feasible = bool(row["feasible"])
    repaired_cost = float(row["normalized_sim_cost"])
    repair_best_objective = repaired_objective
    repair_best_npv = repaired_npv
    repair_best_discounted_npv = repaired_discounted_npv
    for repair_row in row.get("repair", {}).get("history", []):
        objective = repair_row.get("objective_usd")
        npv = repair_row.get("npv_usd")
        discounted = repair_row.get("discounted_npv_usd")
        if objective is None and npv is None:
            continue
        objective_value = float(objective if objective is not None else npv)
        if objective_value > repair_best_objective:
            repair_best_objective = objective_value
            repair_best_npv = float(npv if npv is not None else objective_value)
            repair_best_discounted_npv = float(discounted if discounted is not None else repair_best_npv)
    return {
        "raw": {
            "objective_metric": objective_metric,
            "mean_objective_usd": raw_objective,
            "mean_npv_usd": raw_npv,
            "mean_discounted_npv_usd": raw_discounted_npv,
            "delivered_feasible_objective_usd": raw_objective if raw_feasible else None,
            "delivered_feasible_npv_usd": raw_npv if raw_feasible else None,
            "delivered_feasible_discounted_npv_usd": raw_discounted_npv if raw_feasible else None,
            "case_success": 1.0 if raw_feasible else 0.0,
            "feasibility_rate": 1.0 if raw_feasible else 0.0,
            "deployment_normalized_sim_cost": raw_cost,
            "normalized_cost_to_first_feasible": raw_cost if raw_feasible else None,
            "perm_realization": int(test_perm_realization),
        },
        "repaired": {
            "objective_metric": objective_metric,
            "mean_objective_usd": repair_best_objective,
            "mean_npv_usd": repair_best_npv,
            "mean_discounted_npv_usd": repair_best_discounted_npv,
            "delivered_feasible_objective_usd": repaired_objective if repaired_feasible else None,
            "delivered_feasible_npv_usd": repaired_npv if repaired_feasible else None,
            "delivered_feasible_discounted_npv_usd": repaired_discounted_npv if repaired_feasible else None,
            "case_success": 1.0 if repaired_feasible else 0.0,
            "feasibility_rate": 1.0 if repaired_feasible else 0.0,
            "deployment_normalized_sim_cost": repaired_cost,
            "normalized_cost_to_first_feasible": repaired_cost if repaired_feasible else None,
            "perm_realization": int(test_perm_realization),
            "repair_used": bool(row.get("repair_used", False)),
            "repair": row.get("repair"),
            "constraint_slacks": row.get("constraint_slacks"),
        },
        "episode_row": row,
    }


def aggregate_rows(rows: list[dict[str, Any]], *, method: str) -> dict[str, Any]:
    return {
        "method": method,
        "n_cases": len(rows),
        "objective_metric": rows[0]["objective_metric"] if rows else "npv_usd",
        "mean_objective_usd_mean": maybe_mean([row["mean_objective_usd"] for row in rows]),
        "mean_objective_usd_std": maybe_std([row["mean_objective_usd"] for row in rows]),
        "mean_npv_usd_mean": maybe_mean([row["mean_npv_usd"] for row in rows]),
        "mean_npv_usd_std": maybe_std([row["mean_npv_usd"] for row in rows]),
        "mean_discounted_npv_usd_mean": maybe_mean([row["mean_discounted_npv_usd"] for row in rows]),
        "mean_discounted_npv_usd_std": maybe_std([row["mean_discounted_npv_usd"] for row in rows]),
        "delivered_feasible_objective_usd_mean": maybe_mean([row["delivered_feasible_objective_usd"] for row in rows]),
        "delivered_feasible_objective_usd_std": maybe_std([row["delivered_feasible_objective_usd"] for row in rows]),
        "delivered_feasible_npv_usd_mean": maybe_mean([row["delivered_feasible_npv_usd"] for row in rows]),
        "delivered_feasible_npv_usd_std": maybe_std([row["delivered_feasible_npv_usd"] for row in rows]),
        "delivered_feasible_discounted_npv_usd_mean": maybe_mean([row["delivered_feasible_discounted_npv_usd"] for row in rows]),
        "delivered_feasible_discounted_npv_usd_std": maybe_std([row["delivered_feasible_discounted_npv_usd"] for row in rows]),
        "case_success_rate_mean": maybe_mean([row["case_success"] for row in rows]),
        "case_success_rate_std": maybe_std([row["case_success"] for row in rows]),
        "feasibility_rate_mean": maybe_mean([row["feasibility_rate"] for row in rows]),
        "feasibility_rate_std": maybe_std([row["feasibility_rate"] for row in rows]),
        "deployment_normalized_sim_cost_mean": maybe_mean([row["deployment_normalized_sim_cost"] for row in rows]),
        "deployment_normalized_sim_cost_std": maybe_std([row["deployment_normalized_sim_cost"] for row in rows]),
        "amortized_total_cost_mean": maybe_mean([row["amortized_total_cost"] for row in rows]),
        "amortized_total_cost_std": maybe_std([row["amortized_total_cost"] for row in rows]),
        "normalized_cost_to_first_feasible_mean": maybe_mean([row["normalized_cost_to_first_feasible"] for row in rows]),
        "normalized_cost_to_first_feasible_std": maybe_std([row["normalized_cost_to_first_feasible"] for row in rows]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run the H2 transfer experiment over held-out permeability realizations")
    parser.add_argument("--config", type=Path, default=Path("cbo_flow/egg_config_30x30x7.yaml"))
    parser.add_argument("--n-stages", type=int, default=2)
    parser.add_argument("--objective-metric", choices=["npv_usd", "discounted_npv_usd"], default="npv_usd")
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--train-realizations", type=int, nargs="+", default=[1])
    parser.add_argument("--test-realizations", type=int, nargs="+", default=[2, 3, 4])
    parser.add_argument("--reuse-ppo-dir", type=Path, default=None)
    parser.add_argument("--output-dir", type=Path, default=Path("runs/h2_transfer"))
    parser.add_argument("--threshold-npv-usd", type=float, default=180000.0)
    parser.add_argument("--random-eval-budget", type=int, default=16)
    parser.add_argument("--cem-eval-budget", type=int, default=16)
    parser.add_argument("--cem-population", type=int, default=4)
    parser.add_argument("--cem-elite-frac", type=float, default=0.25)
    parser.add_argument("--cem-init-std-frac", type=float, default=0.30)
    parser.add_argument("--pso-eval-budget", type=int, default=0)
    parser.add_argument("--pso-swarm-size", type=int, default=4)
    parser.add_argument("--pso-inertia", type=float, default=0.6)
    parser.add_argument("--pso-cognitive", type=float, default=1.5)
    parser.add_argument("--pso-social", type=float, default=1.5)
    parser.add_argument("--pso-init-vel-frac", type=float, default=0.20)
    parser.add_argument("--baseline-max-concurrent-evals", type=int, default=4)
    parser.add_argument("--baseline-delivery-repair-early-wc", action="store_true")
    parser.add_argument("--baseline-repair-stage1-scales", type=float, nargs="*", default=[0.95, 0.9, 0.85, 0.8, 0.75])
    parser.add_argument("--baseline-delivery-repair-top-k", type=int, default=3)
    parser.add_argument("--ppo-total-timesteps", type=int, default=16)
    parser.add_argument("--ppo-rollout-steps", type=int, default=4)
    parser.add_argument("--ppo-batch-size", type=int, default=4)
    parser.add_argument("--ppo-npv-scale", type=float, default=1.0e-5)
    parser.add_argument("--ppo-violation-penalty", type=float, default=5.0)
    parser.add_argument("--ppo-slack-penalty-scale", type=float, default=0.25)
    parser.add_argument("--ppo-wc-early-penalty-weight", type=float, default=1.0)
    parser.add_argument("--ppo-terminal-npv-bonus-scale", type=float, default=0.0)
    parser.add_argument("--ppo-terminal-feasible-bonus", type=float, default=0.0)
    parser.add_argument("--ppo-terminal-infeasible-penalty", type=float, default=0.0)
    parser.add_argument("--ppo-eval-repair-early-wc", action="store_true")
    parser.add_argument("--ppo-repair-stage1-scales", type=float, nargs="*", default=[0.95, 0.9, 0.85, 0.8, 0.75])
    args = parser.parse_args()

    repo_root, _ = load_base_config(args.config)
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir.mkdir(parents=True, exist_ok=True)

    test_realizations = [int(value) for value in args.test_realizations]
    per_case_rows: list[dict[str, Any]] = []
    transfer_details: list[dict[str, Any]] = []

    for seed in args.seeds:
        if args.reuse_ppo_dir is not None:
            ppo_root = args.reuse_ppo_dir
            if not ppo_root.is_absolute():
                ppo_root = repo_root / ppo_root
        else:
            ppo_root = output_dir / "ppo_train"
            run_command(
                [
                    sys.executable,
                    str((repo_root / "cbo_flow" / "train_ppo.py").resolve()),
                    "--config",
                    str(args.config.resolve()),
                    "--n-stages",
                    str(args.n_stages),
                    "--objective-metric",
                    args.objective_metric,
                    "--total-timesteps",
                    str(args.ppo_total_timesteps),
                    "--rollout-steps",
                    str(args.ppo_rollout_steps),
                    "--batch-size",
                    str(args.ppo_batch_size),
                    "--npv-scale",
                    str(args.ppo_npv_scale),
                    "--violation-penalty",
                    str(args.ppo_violation_penalty),
                    "--slack-penalty-scale",
                    str(args.ppo_slack_penalty_scale),
                    "--wc-early-penalty-weight",
                    str(args.ppo_wc_early_penalty_weight),
                    "--terminal-npv-bonus-scale",
                    str(args.ppo_terminal_npv_bonus_scale),
                    "--terminal-feasible-bonus",
                    str(args.ppo_terminal_feasible_bonus),
                    "--terminal-infeasible-penalty",
                    str(args.ppo_terminal_infeasible_penalty),
                    *(["--eval-repair-early-wc"] if args.ppo_eval_repair_early_wc else []),
                    *(["--repair-stage1-scales", *[str(value) for value in args.ppo_repair_stage1_scales]] if args.ppo_repair_stage1_scales else []),
                    "--eval-episodes",
                    "1",
                    "--seed",
                    str(seed),
                    "--perm-realizations",
                    *[str(value) for value in args.train_realizations],
                    "--output-dir",
                    str(ppo_root.resolve()),
                    "--threshold-npv-usd",
                    str(args.threshold_npv_usd),
                ],
                cwd=repo_root,
            )

        ppo_summary_path = ppo_root / f"ppo_s{seed}_n{args.n_stages}" / "summary.json"
        ppo_model_path = ppo_root / f"ppo_s{seed}_n{args.n_stages}" / "ppo_model.zip"
        ppo_summary = load_json(ppo_summary_path)
        reward_config = dict(ppo_summary.get("env_reward_config", {}))
        training_cost = float(ppo_summary.get("total_normalized_training_cost", 0.0))

        for test_perm in test_realizations:
            transfer_result = evaluate_transfer_case(
                model_path=ppo_model_path,
                config_path=args.config,
                n_stages=args.n_stages,
                seed=10000 + seed * 100 + test_perm,
                test_perm_realization=test_perm,
                episode_root=output_dir / "ppo_transfer" / f"seed_{seed}" / f"perm_{test_perm}",
                eval_repair_early_wc=args.ppo_eval_repair_early_wc,
                repair_stage1_scales=args.ppo_repair_stage1_scales,
                reward_config=reward_config,
                objective_metric=args.objective_metric,
            )
            transfer_case_path = output_dir / "ppo_transfer" / f"seed_{seed}" / f"perm_{test_perm}" / "transfer_summary.json"
            transfer_case_path.parent.mkdir(parents=True, exist_ok=True)
            transfer_case_path.write_text(json.dumps(transfer_result, indent=2) + "\n")

            amortized_train_cost = training_cost / len(test_realizations)
            raw_row = {
                "method": "ppo_transfer_raw",
                "seed": int(seed),
                "test_perm_realization": int(test_perm),
                "objective_metric": args.objective_metric,
                "mean_objective_usd": float(transfer_result["raw"]["mean_objective_usd"]),
                "mean_npv_usd": float(transfer_result["raw"]["mean_npv_usd"]),
                "mean_discounted_npv_usd": float(transfer_result["raw"]["mean_discounted_npv_usd"]),
                "delivered_feasible_objective_usd": transfer_result["raw"]["delivered_feasible_objective_usd"],
                "delivered_feasible_npv_usd": transfer_result["raw"]["delivered_feasible_npv_usd"],
                "delivered_feasible_discounted_npv_usd": transfer_result["raw"]["delivered_feasible_discounted_npv_usd"],
                "case_success": float(transfer_result["raw"]["case_success"]),
                "feasibility_rate": float(transfer_result["raw"]["feasibility_rate"]),
                "deployment_normalized_sim_cost": float(transfer_result["raw"]["deployment_normalized_sim_cost"]),
                "amortized_total_cost": amortized_train_cost + float(transfer_result["raw"]["deployment_normalized_sim_cost"]),
                "normalized_cost_to_first_feasible": transfer_result["raw"]["normalized_cost_to_first_feasible"],
                "total_normalized_training_cost": training_cost,
                "summary_path": str(transfer_case_path.resolve()),
            }
            repaired_row = {
                "method": "ppo_transfer_repaired",
                "seed": int(seed),
                "test_perm_realization": int(test_perm),
                "objective_metric": args.objective_metric,
                "mean_objective_usd": float(transfer_result["repaired"]["mean_objective_usd"]),
                "mean_npv_usd": float(transfer_result["repaired"]["mean_npv_usd"]),
                "mean_discounted_npv_usd": float(transfer_result["repaired"]["mean_discounted_npv_usd"]),
                "delivered_feasible_objective_usd": transfer_result["repaired"]["delivered_feasible_objective_usd"],
                "delivered_feasible_npv_usd": transfer_result["repaired"]["delivered_feasible_npv_usd"],
                "delivered_feasible_discounted_npv_usd": transfer_result["repaired"]["delivered_feasible_discounted_npv_usd"],
                "case_success": float(transfer_result["repaired"]["case_success"]),
                "feasibility_rate": float(transfer_result["repaired"]["feasibility_rate"]),
                "deployment_normalized_sim_cost": float(transfer_result["repaired"]["deployment_normalized_sim_cost"]),
                "amortized_total_cost": amortized_train_cost + float(transfer_result["repaired"]["deployment_normalized_sim_cost"]),
                "normalized_cost_to_first_feasible": transfer_result["repaired"]["normalized_cost_to_first_feasible"],
                "total_normalized_training_cost": training_cost,
                "summary_path": str(transfer_case_path.resolve()),
            }
            per_case_rows.extend([raw_row, repaired_row])
            transfer_details.append(
                {
                    "seed": int(seed),
                    "test_perm_realization": int(test_perm),
                    "training_summary_path": str(ppo_summary_path.resolve()),
                    "transfer_summary_path": str(transfer_case_path.resolve()),
                }
            )

            random_root = output_dir / f"random_perm{test_perm}"
            cem_root = output_dir / f"cem_perm{test_perm}"
            pso_root = output_dir / f"pso_perm{test_perm}"
            run_command(
                [
                    sys.executable,
                    str((repo_root / "cbo_flow" / "search_baselines.py").resolve()),
                    "--config",
                    str(args.config.resolve()),
                    "--method",
                    "random",
                    "--n-stages",
                    str(args.n_stages),
                    "--eval-budget",
                    str(args.random_eval_budget),
                    "--seed",
                    str(seed),
                    "--perm-realization",
                    str(test_perm),
                    "--max-concurrent-evals",
                    str(args.baseline_max_concurrent_evals),
                    "--objective-metric",
                    args.objective_metric,
                    *(["--delivery-repair-early-wc"] if args.baseline_delivery_repair_early_wc else []),
                    *(["--repair-stage1-scales", *[str(value) for value in args.baseline_repair_stage1_scales]] if args.baseline_repair_stage1_scales else []),
                    "--delivery-repair-top-k",
                    str(args.baseline_delivery_repair_top_k),
                    "--output-dir",
                    str(random_root.resolve()),
                    "--threshold-npv-usd",
                    str(args.threshold_npv_usd),
                ],
                cwd=repo_root,
            )
            run_command(
                [
                    sys.executable,
                    str((repo_root / "cbo_flow" / "search_baselines.py").resolve()),
                    "--config",
                    str(args.config.resolve()),
                    "--method",
                    "cem",
                    "--n-stages",
                    str(args.n_stages),
                    "--eval-budget",
                    str(args.cem_eval_budget),
                    "--population",
                    str(args.cem_population),
                    "--elite-frac",
                    str(args.cem_elite_frac),
                    "--init-std-frac",
                    str(args.cem_init_std_frac),
                    "--seed",
                    str(seed),
                    "--perm-realization",
                    str(test_perm),
                    "--max-concurrent-evals",
                    str(args.baseline_max_concurrent_evals),
                    "--objective-metric",
                    args.objective_metric,
                    *(["--delivery-repair-early-wc"] if args.baseline_delivery_repair_early_wc else []),
                    *(["--repair-stage1-scales", *[str(value) for value in args.baseline_repair_stage1_scales]] if args.baseline_repair_stage1_scales else []),
                    "--delivery-repair-top-k",
                    str(args.baseline_delivery_repair_top_k),
                    "--output-dir",
                    str(cem_root.resolve()),
                    "--threshold-npv-usd",
                    str(args.threshold_npv_usd),
                ],
                cwd=repo_root,
            )
            if args.pso_eval_budget > 0:
                run_command(
                    [
                        sys.executable,
                        str((repo_root / "cbo_flow" / "search_baselines.py").resolve()),
                        "--config",
                        str(args.config.resolve()),
                        "--method",
                        "pso",
                        "--n-stages",
                        str(args.n_stages),
                        "--eval-budget",
                        str(args.pso_eval_budget),
                        "--swarm-size",
                        str(args.pso_swarm_size),
                        "--pso-inertia",
                        str(args.pso_inertia),
                        "--pso-cognitive",
                        str(args.pso_cognitive),
                        "--pso-social",
                        str(args.pso_social),
                        "--pso-init-vel-frac",
                        str(args.pso_init_vel_frac),
                        "--seed",
                        str(seed),
                        "--perm-realization",
                        str(test_perm),
                        "--max-concurrent-evals",
                        str(args.baseline_max_concurrent_evals),
                        "--objective-metric",
                        args.objective_metric,
                        *(["--delivery-repair-early-wc"] if args.baseline_delivery_repair_early_wc else []),
                        *(["--repair-stage1-scales", *[str(value) for value in args.baseline_repair_stage1_scales]] if args.baseline_repair_stage1_scales else []),
                        "--delivery-repair-top-k",
                        str(args.baseline_delivery_repair_top_k),
                        "--output-dir",
                        str(pso_root.resolve()),
                        "--threshold-npv-usd",
                        str(args.threshold_npv_usd),
                    ],
                    cwd=repo_root,
                )

            random_summary_path = random_root / f"random_s{seed}_n{args.n_stages}" / "summary.json"
            cem_summary_path = cem_root / f"cem_s{seed}_n{args.n_stages}" / "summary.json"
            random_summary = load_json(random_summary_path)
            cem_summary = load_json(cem_summary_path)
            pso_summary = None
            pso_summary_path = None
            if args.pso_eval_budget > 0:
                pso_summary_path = pso_root / f"pso_s{seed}_n{args.n_stages}" / "summary.json"
                pso_summary = load_json(pso_summary_path)
            per_case_rows.append(
                metric_from_baseline_summary(
                    method="random_scratch",
                    summary=random_summary,
                    test_perm_realization=test_perm,
                    seed=seed,
                    summary_path=random_summary_path,
                    repaired=False,
                )
            )
            per_case_rows.append(
                metric_from_baseline_summary(
                    method="cem_scratch",
                    summary=cem_summary,
                    test_perm_realization=test_perm,
                    seed=seed,
                    summary_path=cem_summary_path,
                    repaired=False,
                )
            )
            if args.baseline_delivery_repair_early_wc and random_summary.get("delivery_repair") is not None:
                per_case_rows.append(
                    metric_from_baseline_summary(
                        method="random_scratch_repaired",
                        summary=random_summary,
                        test_perm_realization=test_perm,
                        seed=seed,
                        summary_path=random_summary_path,
                        repaired=True,
                    )
                )
            if args.baseline_delivery_repair_early_wc and cem_summary.get("delivery_repair") is not None:
                per_case_rows.append(
                    metric_from_baseline_summary(
                        method="cem_scratch_repaired",
                        summary=cem_summary,
                        test_perm_realization=test_perm,
                        seed=seed,
                        summary_path=cem_summary_path,
                        repaired=True,
                    )
                )
            if pso_summary is not None and pso_summary_path is not None:
                per_case_rows.append(
                    metric_from_baseline_summary(
                        method="pso_scratch",
                        summary=pso_summary,
                        test_perm_realization=test_perm,
                        seed=seed,
                        summary_path=pso_summary_path,
                        repaired=False,
                    )
                )
            if args.baseline_delivery_repair_early_wc and pso_summary is not None and pso_summary.get("delivery_repair") is not None and pso_summary_path is not None:
                per_case_rows.append(
                    metric_from_baseline_summary(
                        method="pso_scratch_repaired",
                        summary=pso_summary,
                        test_perm_realization=test_perm,
                        seed=seed,
                        summary_path=pso_summary_path,
                        repaired=True,
                    )
                )

    csv_path = output_dir / "aggregate_table.csv"
    fieldnames = [
        "method",
        "seed",
        "test_perm_realization",
        "objective_metric",
        "mean_objective_usd",
        "mean_npv_usd",
        "mean_discounted_npv_usd",
        "delivered_feasible_objective_usd",
        "delivered_feasible_npv_usd",
        "delivered_feasible_discounted_npv_usd",
        "case_success",
        "feasibility_rate",
        "deployment_normalized_sim_cost",
        "amortized_total_cost",
        "normalized_cost_to_first_feasible",
        "total_normalized_training_cost",
        "summary_path",
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_case_rows:
            writer.writerow({name: row.get(name) for name in fieldnames})

    methods: dict[str, dict[str, Any]] = {}
    for method in [
        "random_scratch",
        "cem_scratch",
        "ppo_transfer_raw",
        "ppo_transfer_repaired",
        *(["pso_scratch"] if args.pso_eval_budget > 0 else []),
        *(
            ["random_scratch_repaired", "cem_scratch_repaired", *(["pso_scratch_repaired"] if args.pso_eval_budget > 0 else [])]
            if args.baseline_delivery_repair_early_wc
            else []
        ),
    ]:
        rows = [row for row in per_case_rows if row["method"] == method]
        methods[method] = aggregate_rows(rows, method=method)

    summary = {
        "config": str(args.config.resolve()),
        "objective_metric": args.objective_metric,
        "n_stages": args.n_stages,
        "train_realizations": [int(value) for value in args.train_realizations],
        "test_realizations": test_realizations,
        "seeds": [int(seed) for seed in args.seeds],
        "threshold_npv_usd": args.threshold_npv_usd,
        "reuse_ppo_dir": None if args.reuse_ppo_dir is None else str((repo_root / args.reuse_ppo_dir).resolve() if not args.reuse_ppo_dir.is_absolute() else args.reuse_ppo_dir.resolve()),
        "ppo_eval_repair_early_wc": bool(args.ppo_eval_repair_early_wc),
        "ppo_repair_stage1_scales": [float(value) for value in args.ppo_repair_stage1_scales],
        "baseline_max_concurrent_evals": args.baseline_max_concurrent_evals,
        "baseline_delivery_repair_early_wc": bool(args.baseline_delivery_repair_early_wc),
        "baseline_repair_stage1_scales": [float(value) for value in args.baseline_repair_stage1_scales],
        "baseline_delivery_repair_top_k": int(args.baseline_delivery_repair_top_k),
        "pso_eval_budget": int(args.pso_eval_budget),
        "pso_swarm_size": int(args.pso_swarm_size),
        "per_case_table": str(csv_path.resolve()),
        "transfer_details": transfer_details,
        "methods": methods,
    }
    summary_path = output_dir / "aggregate_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"aggregate_table: {csv_path.resolve()}")
    print(f"aggregate_summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
