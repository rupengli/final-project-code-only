#!/usr/bin/env python3
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import csv
import json
from pathlib import Path
import statistics
import sys
from typing import Any

import numpy as np

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from cbo_flow.experiment_utils import default_stage_tsteps, evaluate_sequence, get_injection_bounds, load_base_config


CONSTRAINT_KEYS = ("g_winj", "g_wprod", "g_liq", "g_wc", "g_wc_early", "g_bt_spread")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Local one-at-a-time sensitivity analysis around delivered feasible controls.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--summary-paths", nargs="+", required=True, help="One or more summary.json files to analyze.")
    parser.add_argument("--output-dir", required=True)
    parser.add_argument("--step-frac", type=float, default=0.05, help="Absolute perturbation as a fraction of full action range.")
    parser.add_argument("--max-concurrent-evals", type=int, default=4)
    parser.add_argument("--keep-workdirs", action="store_true")
    return parser.parse_args()


def flatten_action_sequence(action_sequence: list[list[float]]) -> list[float]:
    return [float(value) for stage in action_sequence for value in stage]


def load_anchor(summary_path: Path) -> dict[str, Any]:
    summary = json.loads(summary_path.read_text())
    best = summary.get("best_feasible")
    if not isinstance(best, dict):
        raise ValueError(f"{summary_path}: missing best_feasible")

    vars_flat = best.get("vars_flat")
    if vars_flat is None:
        repair = best.get("repair")
        if isinstance(repair, dict):
            repaired_best = repair.get("best_feasible")
            if isinstance(repaired_best, dict):
                vars_flat = repaired_best.get("vars_flat")
    if vars_flat is None:
        action_sequence = best.get("action_sequence")
        if isinstance(action_sequence, list):
            vars_flat = flatten_action_sequence(action_sequence)
    if vars_flat is None:
        raise ValueError(f"{summary_path}: unable to extract vars_flat from best_feasible")

    n_stages = len(vars_flat) // 8
    if n_stages < 1 or len(vars_flat) != n_stages * 8:
        raise ValueError(f"{summary_path}: invalid vars_flat length {len(vars_flat)}")

    return {
        "summary_path": str(summary_path),
        "seed": best.get("episode", best.get("seed")),
        "perm_realization": int(best.get("perm_realization", summary.get("perm_realization", 1))),
        "n_stages": n_stages,
        "vars_flat": [float(value) for value in vars_flat],
        "source_npv_usd": float(best["npv_usd"]),
    }


def evaluate_task(
    *,
    anchor_idx: int,
    anchor: dict[str, Any],
    var_idx: int,
    direction: str,
    perturbed_vars: list[float],
    actual_delta: float,
    base_cfg: dict,
    stage_tsteps: list[int],
    work_dir: Path,
    cleanup_workdir: bool,
) -> dict[str, Any]:
    result = evaluate_sequence(
        base_cfg,
        vars_flat=perturbed_vars,
        n_stages=int(anchor["n_stages"]),
        stage_tsteps=stage_tsteps,
        work_dir=work_dir,
        perm_realization=int(anchor["perm_realization"]),
        cleanup_workdir=cleanup_workdir,
    )
    constraint_slacks = {key: result.get(key) for key in CONSTRAINT_KEYS}
    feasible = all(value == 1 for value in result["C_ok"])
    return {
        "anchor_idx": anchor_idx,
        "summary_path": anchor["summary_path"],
        "perm_realization": int(anchor["perm_realization"]),
        "n_stages": int(anchor["n_stages"]),
        "var_idx": var_idx,
        "stage_idx": var_idx // 8 + 1,
        "well_idx": var_idx % 8 + 1,
        "direction": direction,
        "base_value": float(anchor["vars_flat"][var_idx]),
        "perturbed_value": float(perturbed_vars[var_idx]),
        "actual_delta": float(actual_delta),
        "npv_usd": float(result["NPV_USD"]),
        "delta_npv_usd": float(result["NPV_USD"] - anchor["base_npv_usd"]),
        "discounted_npv_usd": float(result["DISCOUNTED_NPV_USD"]),
        "delta_discounted_npv_usd": float(result["DISCOUNTED_NPV_USD"] - anchor["base_discounted_npv_usd"]),
        "feasible": feasible,
        "feasible_flip": feasible != bool(anchor["base_feasible"]),
        "constraint_slacks": constraint_slacks,
        "delta_g_wc_early": None
        if constraint_slacks["g_wc_early"] is None or anchor["base_constraint_slacks"]["g_wc_early"] is None
        else float(constraint_slacks["g_wc_early"] - anchor["base_constraint_slacks"]["g_wc_early"]),
        "normalized_sim_cost": float(result["NORMALIZED_SIM_COST"]),
    }


def aggregate_by_variable(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[int, list[dict[str, Any]]] = {}
    for row in rows:
        grouped.setdefault(int(row["var_idx"]), []).append(row)

    summary_rows: list[dict[str, Any]] = []
    for var_idx, var_rows in sorted(grouped.items()):
        abs_delta_npv = [abs(float(row["delta_npv_usd"])) for row in var_rows]
        abs_delta_discounted_npv = [abs(float(row["delta_discounted_npv_usd"])) for row in var_rows]
        abs_delta_wc_early = [
            abs(float(row["delta_g_wc_early"])) for row in var_rows if row["delta_g_wc_early"] is not None
        ]
        slopes = [
            abs(float(row["delta_npv_usd"]) / float(row["actual_delta"]))
            for row in var_rows
            if abs(float(row["actual_delta"])) > 1.0e-12
        ]
        feasible_flips = sum(1 for row in var_rows if bool(row["feasible_flip"]))
        infeasible_count = sum(1 for row in var_rows if not bool(row["feasible"]))
        summary_rows.append(
            {
                "var_idx": var_idx,
                "stage_idx": var_rows[0]["stage_idx"],
                "well_idx": var_rows[0]["well_idx"],
                "mean_abs_delta_npv_usd": statistics.mean(abs_delta_npv),
                "max_abs_delta_npv_usd": max(abs_delta_npv),
                "mean_abs_delta_discounted_npv_usd": statistics.mean(abs_delta_discounted_npv),
                "max_abs_delta_discounted_npv_usd": max(abs_delta_discounted_npv),
                "mean_abs_slope_npv_per_unit": statistics.mean(slopes) if slopes else 0.0,
                "mean_abs_delta_g_wc_early": statistics.mean(abs_delta_wc_early) if abs_delta_wc_early else 0.0,
                "feasible_flip_count": feasible_flips,
                "infeasible_eval_count": infeasible_count,
                "n_evals": len(var_rows),
            }
        )
    summary_rows.sort(
        key=lambda row: (
            -float(row["mean_abs_delta_npv_usd"]),
            -float(row["mean_abs_delta_g_wc_early"]),
            -int(row["feasible_flip_count"]),
        )
    )
    return summary_rows


def write_csv(path: Path, rows: list[dict[str, Any]], fieldnames: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        for row in rows:
            flat_row = row.copy()
            if "constraint_slacks" in flat_row:
                flat_row["constraint_slacks"] = json.dumps(flat_row["constraint_slacks"])
            writer.writerow(flat_row)


def main() -> None:
    args = parse_args()
    output_dir = Path(args.output_dir).resolve()
    output_dir.mkdir(parents=True, exist_ok=True)

    _, base_cfg = load_base_config(args.config)
    low, high = get_injection_bounds(base_cfg)
    full_range = float(high[0] - low[0])
    step_size = float(args.step_frac) * full_range
    if step_size <= 0.0:
        raise ValueError("--step-frac must produce a positive step")

    anchors = [load_anchor(Path(path).resolve()) for path in args.summary_paths]
    if not anchors:
        raise ValueError("No anchors loaded")

    for anchor_idx, anchor in enumerate(anchors):
        stage_tsteps = default_stage_tsteps(base_cfg, n_stages=int(anchor["n_stages"]))
        base_result = evaluate_sequence(
            base_cfg,
            vars_flat=list(anchor["vars_flat"]),
            n_stages=int(anchor["n_stages"]),
            stage_tsteps=stage_tsteps,
            work_dir=output_dir / "base_anchor_eval" / f"anchor_{anchor_idx:02d}",
            perm_realization=int(anchor["perm_realization"]),
            cleanup_workdir=not args.keep_workdirs,
        )
        anchor["base_npv_usd"] = float(base_result["NPV_USD"])
        anchor["base_discounted_npv_usd"] = float(base_result["DISCOUNTED_NPV_USD"])
        anchor["base_feasible"] = all(value == 1 for value in base_result["C_ok"])
        anchor["base_constraint_slacks"] = {key: base_result.get(key) for key in CONSTRAINT_KEYS}

    tasks: list[dict[str, Any]] = []
    for anchor_idx, anchor in enumerate(anchors):
        stage_tsteps = default_stage_tsteps(base_cfg, n_stages=int(anchor["n_stages"]))
        vars_flat = np.asarray(anchor["vars_flat"], dtype=np.float64)
        lower = np.tile(low, int(anchor["n_stages"]))
        upper = np.tile(high, int(anchor["n_stages"]))
        for var_idx in range(len(vars_flat)):
            base_value = float(vars_flat[var_idx])
            for direction, signed_step in (("minus", -step_size), ("plus", step_size)):
                candidate = vars_flat.copy()
                candidate[var_idx] = np.clip(base_value + signed_step, lower[var_idx], upper[var_idx])
                actual_delta = float(candidate[var_idx] - base_value)
                if abs(actual_delta) <= 1.0e-12:
                    continue
                work_dir = output_dir / "workdirs" / f"anchor_{anchor_idx:02d}" / f"var_{var_idx:02d}_{direction}"
                tasks.append(
                    {
                        "anchor_idx": anchor_idx,
                        "anchor": anchor,
                        "var_idx": var_idx,
                        "direction": direction,
                        "perturbed_vars": candidate.tolist(),
                        "actual_delta": actual_delta,
                        "stage_tsteps": stage_tsteps,
                        "work_dir": work_dir,
                    }
                )

    rows: list[dict[str, Any]] = []
    with ThreadPoolExecutor(max_workers=max(1, int(args.max_concurrent_evals))) as executor:
        futures = [
            executor.submit(
                evaluate_task,
                anchor_idx=int(task["anchor_idx"]),
                anchor=task["anchor"],
                var_idx=int(task["var_idx"]),
                direction=str(task["direction"]),
                perturbed_vars=list(task["perturbed_vars"]),
                actual_delta=float(task["actual_delta"]),
                base_cfg=base_cfg,
                stage_tsteps=list(task["stage_tsteps"]),
                work_dir=Path(task["work_dir"]),
                cleanup_workdir=not args.keep_workdirs,
            )
            for task in tasks
        ]
        for future in futures:
            rows.append(future.result())

    rows.sort(key=lambda row: (int(row["anchor_idx"]), int(row["var_idx"]), str(row["direction"])))
    variable_summary = aggregate_by_variable(rows)
    top_npv = variable_summary[:5]
    top_wc = sorted(variable_summary, key=lambda row: -float(row["mean_abs_delta_g_wc_early"]))[:5]

    details_csv = output_dir / "sensitivity_details.csv"
    summary_csv = output_dir / "sensitivity_by_variable.csv"
    write_csv(
        details_csv,
        rows,
        [
            "anchor_idx",
            "summary_path",
            "perm_realization",
            "n_stages",
            "var_idx",
            "stage_idx",
            "well_idx",
            "direction",
            "base_value",
            "perturbed_value",
            "actual_delta",
            "npv_usd",
            "delta_npv_usd",
            "discounted_npv_usd",
            "delta_discounted_npv_usd",
            "feasible",
            "feasible_flip",
            "delta_g_wc_early",
            "normalized_sim_cost",
            "constraint_slacks",
        ],
    )
    write_csv(
        summary_csv,
        variable_summary,
        [
            "var_idx",
            "stage_idx",
            "well_idx",
            "mean_abs_delta_npv_usd",
            "max_abs_delta_npv_usd",
            "mean_abs_delta_discounted_npv_usd",
            "max_abs_delta_discounted_npv_usd",
            "mean_abs_slope_npv_per_unit",
            "mean_abs_delta_g_wc_early",
            "feasible_flip_count",
            "infeasible_eval_count",
            "n_evals",
        ],
    )

    summary = {
        "config": str(Path(args.config).resolve()),
        "summary_paths": [anchor["summary_path"] for anchor in anchors],
        "n_anchors": len(anchors),
        "step_frac": float(args.step_frac),
        "step_size": step_size,
        "max_concurrent_evals": int(args.max_concurrent_evals),
        "details_csv": str(details_csv),
        "summary_csv": str(summary_csv),
        "anchors": [
            {
                "summary_path": anchor["summary_path"],
                "base_npv_usd": anchor["base_npv_usd"],
                "base_discounted_npv_usd": anchor["base_discounted_npv_usd"],
                "base_feasible": anchor["base_feasible"],
                "base_constraint_slacks": anchor["base_constraint_slacks"],
            }
            for anchor in anchors
        ],
        "top_by_mean_abs_delta_npv_usd": top_npv,
        "top_by_mean_abs_delta_discounted_npv_usd": sorted(
            variable_summary, key=lambda row: -float(row["mean_abs_delta_discounted_npv_usd"])
        )[:5],
        "top_by_mean_abs_delta_g_wc_early": top_wc,
    }
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))

    print(f"wrote: {summary_path}")
    print("top npv-sensitive variables:")
    for row in top_npv:
        print(
            f"  var={row['var_idx']} stage={row['stage_idx']} well={row['well_idx']} "
            f"mean_abs_delta_npv={row['mean_abs_delta_npv_usd']:.2f} "
            f"mean_abs_delta_g_wc_early={row['mean_abs_delta_g_wc_early']:.5f} "
            f"feasible_flips={row['feasible_flip_count']}/{row['n_evals']}"
        )
    print("top early-WC-sensitive variables:")
    for row in top_wc:
        print(
            f"  var={row['var_idx']} stage={row['stage_idx']} well={row['well_idx']} "
            f"mean_abs_delta_g_wc_early={row['mean_abs_delta_g_wc_early']:.5f} "
            f"mean_abs_delta_npv={row['mean_abs_delta_npv_usd']:.2f} "
            f"feasible_flips={row['feasible_flip_count']}/{row['n_evals']}"
        )


if __name__ == "__main__":
    main()
