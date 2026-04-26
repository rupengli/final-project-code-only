#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from cbo_flow.experiment_utils import default_stage_tsteps, evaluate_sequence, load_base_config


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Re-evaluate saved control solutions under a discounted objective config.")
    parser.add_argument("--config", required=True)
    parser.add_argument("--summary-paths", nargs="+", required=True)
    parser.add_argument("--output-csv", required=True)
    return parser.parse_args()


def extract_vars(summary_path: Path) -> tuple[list[float], int, int | None]:
    summary = json.loads(summary_path.read_text())
    best = summary.get("best_feasible")
    if not isinstance(best, dict):
        delivery = summary.get("delivery_repair")
        if isinstance(delivery, dict):
            delivered = delivery.get("delivered_best_feasible")
            if isinstance(delivered, dict):
                best = delivered
    if not isinstance(best, dict):
        raise ValueError(f"{summary_path}: missing best_feasible")
    vars_flat = best.get("vars_flat")
    if vars_flat is None:
        repair = best.get("repair")
        if isinstance(repair, dict) and isinstance(repair.get("best_feasible"), dict):
            vars_flat = repair["best_feasible"].get("vars_flat")
    if vars_flat is None and isinstance(best.get("action_sequence"), list):
        vars_flat = [float(value) for stage in best["action_sequence"] for value in stage]
    if vars_flat is None:
        raise ValueError(f"{summary_path}: unable to extract vars_flat")
    n_stages = len(vars_flat) // 8
    perm_realization = best.get("perm_realization", summary.get("perm_realization"))
    return [float(value) for value in vars_flat], n_stages, None if perm_realization is None else int(perm_realization)


def main() -> None:
    args = parse_args()
    repo_root, base_cfg = load_base_config(args.config)
    rows: list[dict[str, object]] = []
    for summary_path_raw in args.summary_paths:
        summary_path = Path(summary_path_raw).resolve()
        vars_flat, n_stages, perm_realization = extract_vars(summary_path)
        stage_tsteps = default_stage_tsteps(base_cfg, n_stages=n_stages)
        result = evaluate_sequence(
            base_cfg,
            vars_flat=vars_flat,
            n_stages=n_stages,
            stage_tsteps=stage_tsteps,
            work_dir=repo_root / "runs" / "discounted_probe" / summary_path.parent.name,
            perm_realization=perm_realization,
            cleanup_workdir=True,
        )
        rows.append(
            {
                "summary_path": str(summary_path),
                "n_stages": n_stages,
                "perm_realization": perm_realization,
                "npv_usd": float(result["NPV_USD"]),
                "discounted_npv_usd": float(result["DISCOUNTED_NPV_USD"]),
                "discount_rate_annual": float(result["DISCOUNT_RATE_ANNUAL"]),
                "feasible": all(value == 1 for value in result["C_ok"]),
                "g_wc_early": result.get("g_wc_early"),
            }
        )

    output_csv = Path(args.output_csv).resolve()
    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with output_csv.open("w", newline="") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "summary_path",
                "n_stages",
                "perm_realization",
                "npv_usd",
                "discounted_npv_usd",
                "discount_rate_annual",
                "feasible",
                "g_wc_early",
            ],
        )
        writer.writeheader()
        writer.writerows(rows)

    print(output_csv)


if __name__ == "__main__":
    main()
