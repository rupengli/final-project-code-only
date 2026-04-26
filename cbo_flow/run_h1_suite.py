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

from cbo_flow.experiment_utils import load_base_config


def run_command(cmd: list[str], *, cwd: Path) -> None:
    print(f"[run] {' '.join(cmd)}")
    subprocess.run(cmd, cwd=cwd, check=True)


def metric_from_summary(method: str, summary: dict[str, Any]) -> dict[str, Any]:
    best_feasible = summary.get("best_feasible")
    first_feasible = summary.get("first_feasible")
    objective_metric = str(summary.get("objective_metric", "npv_usd"))
    best_overall = summary.get("best_overall")
    return {
        "objective_metric": objective_metric,
        "mean_objective_usd": None
        if best_overall is None
        else float(best_overall.get("objective_usd", best_overall["npv_usd"])),
        "mean_npv_usd": None if best_overall is None else float(best_overall["npv_usd"]),
        "mean_discounted_npv_usd": None
        if best_overall is None
        else float(best_overall.get("discounted_npv_usd", best_overall["npv_usd"])),
        "best_feasible_objective_usd": None
        if best_feasible is None
        else float(best_feasible.get("objective_usd", best_feasible["npv_usd"])),
        "best_feasible_npv_usd": None if best_feasible is None else float(best_feasible["npv_usd"]),
        "feasibility_rate": float(summary.get("feasibility_rate", 0.0)),
        "normalized_cost_to_first_feasible": None
        if summary.get("normalized_cost_to_first_feasible") is None
        else float(summary["normalized_cost_to_first_feasible"]),
        "normalized_cost_to_threshold": None
        if summary.get("normalized_cost_to_threshold") is None
        else float(summary["normalized_cost_to_threshold"]),
        "simulator_calls_to_first_feasible": None
        if summary.get("simulator_calls_to_first_feasible") is None
        else int(summary["simulator_calls_to_first_feasible"]),
        "simulator_calls_to_threshold": None
        if summary.get("calls_to_threshold") is None
        else int(summary["calls_to_threshold"]),
        "total_normalized_sim_cost": float(
            summary.get("total_normalized_training_cost", summary.get("total_normalized_sim_cost", 0.0))
        ),
        "first_feasible_objective_usd": None
        if first_feasible is None
        else float(first_feasible.get("objective_usd", first_feasible["npv_usd"])),
        "first_feasible_npv_usd": None if first_feasible is None else float(first_feasible["npv_usd"]),
        "method": method,
    }


def best_repair_value_from_delivery(summary: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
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


def best_repair_value_from_episode(episode: dict[str, Any]) -> tuple[float | None, float | None, float | None]:
    best_objective = None
    best_npv = None
    best_discounted = None
    for row in episode.get("repair", {}).get("history", []):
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


def metric_from_baseline_delivery_summary(
    *,
    method: str,
    summary: dict[str, Any],
    threshold_npv_usd: float | None,
) -> dict[str, Any]:
    delivery = summary.get("delivery_repair", {})
    delivered = delivery.get("delivered_best_feasible")
    success = bool(delivery.get("delivered_case_success", False) and delivered is not None)
    objective_metric = str(summary.get("objective_metric", "npv_usd"))
    repaired_objective_usd, repaired_npv_usd, repaired_discounted_npv_usd = best_repair_value_from_delivery(summary)
    objective_usd = None if delivered is None else float(delivered.get("objective_usd", delivered["npv_usd"]))
    npv_usd = None if delivered is None else float(delivered["npv_usd"])
    total_cost = float(delivery.get("delivered_total_normalized_sim_cost", summary.get("total_normalized_sim_cost", 0.0)))
    threshold_cost = None
    if success and threshold_npv_usd is not None and objective_usd is not None and objective_usd >= threshold_npv_usd:
        threshold_cost = total_cost
    return {
        "objective_metric": objective_metric,
        "mean_objective_usd": repaired_objective_usd,
        "mean_npv_usd": repaired_npv_usd,
        "mean_discounted_npv_usd": repaired_discounted_npv_usd,
        "best_feasible_objective_usd": objective_usd,
        "best_feasible_npv_usd": npv_usd,
        "feasibility_rate": 1.0 if success else 0.0,
        "normalized_cost_to_first_feasible": total_cost if success else None,
        "normalized_cost_to_threshold": threshold_cost,
        "simulator_calls_to_first_feasible": int(summary.get("n_evals", 0)) if success else None,
        "simulator_calls_to_threshold": int(summary.get("n_evals", 0)) if threshold_cost is not None else None,
        "total_normalized_sim_cost": total_cost,
        "first_feasible_objective_usd": objective_usd,
        "first_feasible_npv_usd": npv_usd,
        "method": method,
    }


def metric_from_ppo_summary(
    summary: dict[str, Any],
    *,
    method: str,
    repaired: bool,
    threshold_npv_usd: float | None,
) -> dict[str, Any]:
    objective_metric = str(summary.get("objective_metric", "npv_usd"))
    episodes = summary.get("episodes", [])
    rows: list[dict[str, Any]] = []
    for episode_idx, episode in enumerate(episodes, start=1):
        if repaired:
            objective_usd, npv_usd, discounted_npv_usd = best_repair_value_from_episode(episode)
            if objective_usd is None:
                objective_usd = float(episode["objective_usd"])
                npv_usd = float(episode["npv_usd"])
                discounted_npv_usd = float(episode.get("discounted_npv_usd", episode["npv_usd"]))
        else:
            objective_usd = float(episode.get("raw_objective_usd", episode.get("objective_usd", episode["npv_usd"])))
            npv_usd = float(episode.get("raw_npv_usd", episode["npv_usd"]))
            discounted_npv_usd = float(episode.get("raw_discounted_npv_usd", episode.get("discounted_npv_usd", episode["npv_usd"])))
        feasible = bool(episode["feasible"]) if repaired else bool(episode.get("raw_feasible", episode["feasible"]))
        eval_cost = float(episode["normalized_sim_cost"]) if repaired else float(
            episode.get("raw_normalized_sim_cost", episode["normalized_sim_cost"])
        )
        rows.append(
            {
                "episode": episode_idx,
                "objective_usd": objective_usd,
                "npv_usd": npv_usd,
                "discounted_npv_usd": discounted_npv_usd,
                "feasible": feasible,
                "normalized_sim_cost": eval_cost,
            }
        )

    train_total_cost = float(summary.get("total_normalized_training_cost", 0.0))
    train_total_calls = int(summary.get("simulator_calls", 0))
    train_first_feasible_cost = summary.get("normalized_cost_to_first_feasible")
    train_first_feasible_calls = summary.get("simulator_calls_to_first_feasible")
    train_first_feasible_objective = None
    if summary.get("first_feasible") is not None:
        train_first_feasible_objective = float(summary["first_feasible"].get("objective_usd", summary["first_feasible"]["npv_usd"]))
    train_first_feasible_npv = None if summary.get("first_feasible") is None else float(summary["first_feasible"].get("npv_usd", 0.0))
    train_threshold_cost = summary.get("normalized_cost_to_threshold")
    train_threshold_calls = summary.get("calls_to_threshold")

    eval_total_cost = 0.0
    eval_first_feasible_cost = None
    eval_first_feasible_calls = None
    eval_first_feasible_objective = None
    eval_first_feasible_npv = None
    eval_threshold_cost = None
    eval_threshold_calls = None
    cumulative_cost = train_total_cost
    best_feasible = None
    feasible_rows = [row for row in rows if row["feasible"]]
    if feasible_rows:
        best_feasible = max(feasible_rows, key=lambda row: float(row["objective_usd"]))
    for row in rows:
        eval_total_cost += float(row["normalized_sim_cost"])
        cumulative_cost += float(row["normalized_sim_cost"])
        if row["feasible"] and eval_first_feasible_cost is None:
            eval_first_feasible_cost = float(cumulative_cost)
            eval_first_feasible_calls = train_total_calls + int(row["episode"])
            eval_first_feasible_objective = float(row["objective_usd"])
            eval_first_feasible_npv = float(row["npv_usd"])
        if threshold_npv_usd is not None and row["feasible"] and float(row["objective_usd"]) >= threshold_npv_usd:
            if eval_threshold_cost is None:
                eval_threshold_cost = float(cumulative_cost)
                eval_threshold_calls = train_total_calls + int(row["episode"])

    if train_first_feasible_cost is not None and (
        eval_first_feasible_cost is None or float(train_first_feasible_cost) <= float(eval_first_feasible_cost)
    ):
        normalized_cost_to_first_feasible = float(train_first_feasible_cost)
        simulator_calls_to_first_feasible = None if train_first_feasible_calls is None else int(train_first_feasible_calls)
        first_feasible_objective_usd = train_first_feasible_objective
        first_feasible_npv_usd = train_first_feasible_npv
    else:
        normalized_cost_to_first_feasible = eval_first_feasible_cost
        simulator_calls_to_first_feasible = eval_first_feasible_calls
        first_feasible_objective_usd = eval_first_feasible_objective
        first_feasible_npv_usd = eval_first_feasible_npv

    if train_threshold_cost is not None and (eval_threshold_cost is None or float(train_threshold_cost) <= float(eval_threshold_cost)):
        normalized_cost_to_threshold = float(train_threshold_cost)
        simulator_calls_to_threshold = None if train_threshold_calls is None else int(train_threshold_calls)
    else:
        normalized_cost_to_threshold = eval_threshold_cost
        simulator_calls_to_threshold = eval_threshold_calls

    if rows:
        best_objective_row = max(rows, key=lambda row: float(row["objective_usd"]))
    else:
        best_objective_row = None

    return {
        "objective_metric": objective_metric,
        "mean_objective_usd": None if best_objective_row is None else float(best_objective_row["objective_usd"]),
        "mean_npv_usd": None if best_objective_row is None else float(best_objective_row["npv_usd"]),
        "mean_discounted_npv_usd": None if best_objective_row is None else float(best_objective_row["discounted_npv_usd"]),
        "best_feasible_objective_usd": None if best_feasible is None else float(best_feasible["objective_usd"]),
        "best_feasible_npv_usd": None if best_feasible is None else float(best_feasible["npv_usd"]),
        "feasibility_rate": sum(1 for row in rows if row["feasible"]) / len(rows),
        "normalized_cost_to_first_feasible": normalized_cost_to_first_feasible,
        "normalized_cost_to_threshold": normalized_cost_to_threshold,
        "simulator_calls_to_first_feasible": simulator_calls_to_first_feasible,
        "simulator_calls_to_threshold": simulator_calls_to_threshold,
        "total_normalized_sim_cost": train_total_cost + eval_total_cost,
        "first_feasible_objective_usd": first_feasible_objective_usd,
        "first_feasible_npv_usd": first_feasible_npv_usd,
        "method": method,
    }


def maybe_mean(values: list[float]) -> float | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if not clean:
        return None
    return float(statistics.fmean(clean))


def maybe_std(values: list[float]) -> float | None:
    clean = [float(value) for value in values if value is not None and math.isfinite(float(value))]
    if len(clean) < 2:
        return 0.0 if clean else None
    return float(statistics.stdev(clean))


def aggregate_rows(rows: list[dict[str, Any]], *, method: str) -> dict[str, Any]:
    return {
        "method": method,
        "objective_metric": rows[0]["objective_metric"] if rows else "npv_usd",
        "n_seeds": len(rows),
        "mean_objective_usd_mean": maybe_mean([row["mean_objective_usd"] for row in rows]),
        "mean_objective_usd_std": maybe_std([row["mean_objective_usd"] for row in rows]),
        "mean_npv_usd_mean": maybe_mean([row["mean_npv_usd"] for row in rows]),
        "mean_npv_usd_std": maybe_std([row["mean_npv_usd"] for row in rows]),
        "mean_discounted_npv_usd_mean": maybe_mean([row["mean_discounted_npv_usd"] for row in rows]),
        "mean_discounted_npv_usd_std": maybe_std([row["mean_discounted_npv_usd"] for row in rows]),
        "best_feasible_objective_usd_mean": maybe_mean([row["best_feasible_objective_usd"] for row in rows]),
        "best_feasible_objective_usd_std": maybe_std([row["best_feasible_objective_usd"] for row in rows]),
        "best_feasible_npv_usd_mean": maybe_mean([row["best_feasible_npv_usd"] for row in rows]),
        "best_feasible_npv_usd_std": maybe_std([row["best_feasible_npv_usd"] for row in rows]),
        "feasibility_rate_mean": maybe_mean([row["feasibility_rate"] for row in rows]),
        "feasibility_rate_std": maybe_std([row["feasibility_rate"] for row in rows]),
        "normalized_cost_to_first_feasible_mean": maybe_mean([row["normalized_cost_to_first_feasible"] for row in rows]),
        "normalized_cost_to_first_feasible_std": maybe_std([row["normalized_cost_to_first_feasible"] for row in rows]),
        "normalized_cost_to_threshold_mean": maybe_mean([row["normalized_cost_to_threshold"] for row in rows]),
        "normalized_cost_to_threshold_std": maybe_std([row["normalized_cost_to_threshold"] for row in rows]),
        "total_normalized_sim_cost_mean": maybe_mean([row["total_normalized_sim_cost"] for row in rows]),
        "total_normalized_sim_cost_std": maybe_std([row["total_normalized_sim_cost"] for row in rows]),
    }


def load_summary(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def main() -> None:
    parser = argparse.ArgumentParser(description="Run and aggregate the H1 experiment suite")
    parser.add_argument("--config", type=Path, default=Path("cbo_flow/egg_config_30x30x7.yaml"))
    parser.add_argument("--n-stages", type=int, default=2)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--perm-realization", type=int, default=1)
    parser.add_argument("--threshold-npv-usd", type=float, default=None)
    parser.add_argument("--objective-metric", choices=["npv_usd", "discounted_npv_usd"], default="npv_usd")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/h1_suite"))
    parser.add_argument("--random-eval-budget", type=int, default=64)
    parser.add_argument("--cem-eval-budget", type=int, default=64)
    parser.add_argument("--cem-population", type=int, default=8)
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
    parser.add_argument("--ppo-total-timesteps", type=int, default=128)
    parser.add_argument("--ppo-rollout-steps", type=int, default=8)
    parser.add_argument("--ppo-batch-size", type=int, default=8)
    parser.add_argument("--ppo-eval-episodes", type=int, default=3)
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

    per_seed_rows: list[dict[str, Any]] = []

    for seed in args.seeds:
        random_out = output_dir / "random"
        cem_out = output_dir / "cem"
        pso_out = output_dir / "pso"
        ppo_out = output_dir / "ppo"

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
                str(args.perm_realization),
                "--max-concurrent-evals",
                str(args.baseline_max_concurrent_evals),
                "--objective-metric",
                args.objective_metric,
                *(["--delivery-repair-early-wc"] if args.baseline_delivery_repair_early_wc else []),
                *(["--repair-stage1-scales", *[str(value) for value in args.baseline_repair_stage1_scales]] if args.baseline_repair_stage1_scales else []),
                "--delivery-repair-top-k",
                str(args.baseline_delivery_repair_top_k),
                "--output-dir",
                str(random_out.resolve()),
                *(["--threshold-npv-usd", str(args.threshold_npv_usd)] if args.threshold_npv_usd is not None else []),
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
                    str(args.perm_realization),
                    "--max-concurrent-evals",
                    str(args.baseline_max_concurrent_evals),
                    "--objective-metric",
                    args.objective_metric,
                    *(["--delivery-repair-early-wc"] if args.baseline_delivery_repair_early_wc else []),
                    *(["--repair-stage1-scales", *[str(value) for value in args.baseline_repair_stage1_scales]] if args.baseline_repair_stage1_scales else []),
                    "--delivery-repair-top-k",
                    str(args.baseline_delivery_repair_top_k),
                    "--output-dir",
                    str(pso_out.resolve()),
                    *(["--threshold-npv-usd", str(args.threshold_npv_usd)] if args.threshold_npv_usd is not None else []),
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
                str(args.perm_realization),
                "--max-concurrent-evals",
                str(args.baseline_max_concurrent_evals),
                "--objective-metric",
                args.objective_metric,
                *(["--delivery-repair-early-wc"] if args.baseline_delivery_repair_early_wc else []),
                *(["--repair-stage1-scales", *[str(value) for value in args.baseline_repair_stage1_scales]] if args.baseline_repair_stage1_scales else []),
                "--delivery-repair-top-k",
                str(args.baseline_delivery_repair_top_k),
                "--output-dir",
                str(cem_out.resolve()),
                *(["--threshold-npv-usd", str(args.threshold_npv_usd)] if args.threshold_npv_usd is not None else []),
            ],
            cwd=repo_root,
        )
        run_command(
            [
                sys.executable,
                str((repo_root / "cbo_flow" / "train_ppo.py").resolve()),
                "--config",
                str(args.config.resolve()),
                "--n-stages",
                str(args.n_stages),
                "--total-timesteps",
                str(args.ppo_total_timesteps),
                "--rollout-steps",
                str(args.ppo_rollout_steps),
                "--batch-size",
                str(args.ppo_batch_size),
                "--objective-metric",
                args.objective_metric,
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
                "--eval-episodes",
                str(args.ppo_eval_episodes),
                *(["--eval-repair-early-wc"] if args.ppo_eval_repair_early_wc else []),
                *(["--repair-stage1-scales", *[str(value) for value in args.ppo_repair_stage1_scales]] if args.ppo_repair_stage1_scales else []),
                "--seed",
                str(seed),
                "--perm-realizations",
                str(args.perm_realization),
                "--output-dir",
                str(ppo_out.resolve()),
                *(["--threshold-npv-usd", str(args.threshold_npv_usd)] if args.threshold_npv_usd is not None else []),
            ],
            cwd=repo_root,
        )

        summary_specs = [
            ("random", random_out / f"random_s{seed}_n{args.n_stages}" / "summary.json"),
            ("cem", cem_out / f"cem_s{seed}_n{args.n_stages}" / "summary.json"),
            *((("pso", pso_out / f"pso_s{seed}_n{args.n_stages}" / "summary.json"),) if args.pso_eval_budget > 0 else ()),
            ("ppo_repaired", ppo_out / f"ppo_s{seed}_n{args.n_stages}" / "summary.json"),
        ]
        for method, summary_path in summary_specs:
            summary = load_summary(summary_path)
            metrics = metric_from_summary(method, summary)
            metrics["seed"] = seed
            metrics["summary_path"] = str(summary_path.resolve())
            if method in {"random", "cem", "pso"} and args.baseline_delivery_repair_early_wc and summary.get("delivery_repair") is not None:
                repaired_metrics = metric_from_baseline_delivery_summary(
                    method=f"{method}_repaired",
                    summary=summary,
                    threshold_npv_usd=args.threshold_npv_usd,
                )
                repaired_metrics["seed"] = seed
                repaired_metrics["summary_path"] = str(summary_path.resolve())
                per_seed_rows.append(repaired_metrics)
            if method == "ppo_repaired":
                metrics = metric_from_ppo_summary(
                    summary,
                    method="ppo_repaired",
                    repaired=True,
                    threshold_npv_usd=args.threshold_npv_usd,
                )
                metrics["seed"] = seed
                metrics["summary_path"] = str(summary_path.resolve())
            per_seed_rows.append(metrics)
            if method == "ppo_repaired":
                raw_metrics = metric_from_ppo_summary(
                    summary,
                    method="ppo_raw",
                    repaired=False,
                    threshold_npv_usd=args.threshold_npv_usd,
                )
                raw_metrics["seed"] = seed
                raw_metrics["summary_path"] = str(summary_path.resolve())
                per_seed_rows.append(raw_metrics)

    csv_path = output_dir / "aggregate_table.csv"
    fieldnames = [
        "method",
        "seed",
        "objective_metric",
        "mean_objective_usd",
        "mean_npv_usd",
        "mean_discounted_npv_usd",
        "best_feasible_objective_usd",
        "best_feasible_npv_usd",
        "first_feasible_objective_usd",
        "first_feasible_npv_usd",
        "feasibility_rate",
        "normalized_cost_to_first_feasible",
        "normalized_cost_to_threshold",
        "simulator_calls_to_first_feasible",
        "simulator_calls_to_threshold",
        "total_normalized_sim_cost",
        "summary_path",
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in per_seed_rows:
            writer.writerow({name: row.get(name) for name in fieldnames})

    aggregate = {
        "config": str(args.config.resolve()),
        "objective_metric": args.objective_metric,
        "n_stages": args.n_stages,
        "perm_realization": args.perm_realization,
        "threshold_npv_usd": args.threshold_npv_usd,
        "seeds": args.seeds,
        "baseline_max_concurrent_evals": args.baseline_max_concurrent_evals,
        "random_eval_budget": args.random_eval_budget,
        "cem_eval_budget": args.cem_eval_budget,
        "pso_eval_budget": args.pso_eval_budget,
        "pso_swarm_size": args.pso_swarm_size,
        "baseline_delivery_repair_early_wc": args.baseline_delivery_repair_early_wc,
        "baseline_repair_stage1_scales": args.baseline_repair_stage1_scales,
        "baseline_delivery_repair_top_k": args.baseline_delivery_repair_top_k,
        "ppo_reward_config": {
            "objective_metric": args.objective_metric,
            "npv_scale": args.ppo_npv_scale,
            "violation_penalty": args.ppo_violation_penalty,
            "slack_penalty_scale": args.ppo_slack_penalty_scale,
            "wc_early_penalty_weight": args.ppo_wc_early_penalty_weight,
            "terminal_npv_bonus_scale": args.ppo_terminal_npv_bonus_scale,
            "terminal_feasible_bonus": args.ppo_terminal_feasible_bonus,
            "terminal_infeasible_penalty": args.ppo_terminal_infeasible_penalty,
        },
        "ppo_eval_repair_early_wc": args.ppo_eval_repair_early_wc,
        "ppo_repair_stage1_scales": args.ppo_repair_stage1_scales,
        "per_seed_table": str(csv_path.resolve()),
        "methods": {},
    }
    methods = ["random", "cem", "ppo_raw", "ppo_repaired"]
    if args.pso_eval_budget > 0:
        methods.append("pso")
    if args.baseline_delivery_repair_early_wc:
        methods.extend(["random_repaired", "cem_repaired"])
        if args.pso_eval_budget > 0:
            methods.append("pso_repaired")
    for method in methods:
        rows = [row for row in per_seed_rows if row["method"] == method]
        aggregate["methods"][method] = aggregate_rows(rows, method=method)

    json_path = output_dir / "aggregate_summary.json"
    json_path.write_text(json.dumps(aggregate, indent=2) + "\n")
    print(f"aggregate_table: {csv_path.resolve()}")
    print(f"aggregate_summary: {json_path.resolve()}")


if __name__ == "__main__":
    main()
