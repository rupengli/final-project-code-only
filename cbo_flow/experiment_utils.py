#!/usr/bin/env python3
from __future__ import annotations

import copy
from pathlib import Path
from typing import Any

import numpy as np

from cbo_flow.egg_main import load_cfg, parse_tstep_blocks, run_egg_evaluation


OBJECTIVE_RESULT_KEYS = {
    "npv_usd": "NPV_USD",
    "discounted_npv_usd": "DISCOUNTED_NPV_USD",
}


def objective_result_key(metric: str) -> str:
    try:
        return OBJECTIVE_RESULT_KEYS[metric]
    except KeyError as exc:
        raise ValueError(f"Unsupported objective metric: {metric}") from exc


def objective_value_from_result(result: dict[str, Any], metric: str) -> float:
    return float(result[objective_result_key(metric)])


def repo_root_from_config(config_path: str | Path) -> Path:
    return Path(config_path).resolve().parents[1]


def resolve_config_paths(cfg: dict, *, repo_root: Path) -> dict:
    resolved = copy.deepcopy(cfg)
    paths = resolved.get("paths")
    if not isinstance(paths, dict):
        raise ValueError("Config.paths must be a mapping")
    for key in ("dataset_root", "work_dir"):
        value = paths.get(key)
        if isinstance(value, str):
            path = Path(value)
            if not path.is_absolute():
                paths[key] = str((repo_root / path).resolve())
    return resolved


def load_base_config(config_path: str | Path) -> tuple[Path, dict]:
    config_path = Path(config_path).resolve()
    repo_root = repo_root_from_config(config_path)
    cfg = resolve_config_paths(load_cfg(config_path), repo_root=repo_root)
    return repo_root, cfg


def get_injection_bounds(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    controls = cfg.get("controls")
    if not isinstance(controls, dict):
        raise ValueError("Config.controls must be a mapping")
    bounds = controls.get("bounds")
    if not isinstance(bounds, dict):
        raise ValueError("Config.controls.bounds must be a mapping")
    low = float(bounds.get("Q_INJ_MIN", 0.0))
    high = float(bounds.get("Q_INJ_MAX", 1.0))
    return np.full(8, low, dtype=np.float64), np.full(8, high, dtype=np.float64)


def default_stage_tsteps(cfg: dict, *, n_stages: int) -> list[int]:
    dataset_root = Path(cfg["paths"]["dataset_root"])
    schedule_path = dataset_root / "Eclipse" / "SCHEDULE_NEW.INC"
    _, blocks, _ = parse_tstep_blocks(schedule_path.read_text())
    base = len(blocks) // n_stages
    rem = len(blocks) % n_stages
    return [base + (1 if idx < rem else 0) for idx in range(n_stages)]


def build_eval_config(
    base_cfg: dict,
    *,
    vars_flat: list[float],
    n_stages: int,
    stage_tsteps: list[int],
    work_dir: Path,
    output_dir: str = "out_serial",
    perm_realization: int | None = None,
    disable_plots: bool = True,
) -> dict:
    cfg = copy.deepcopy(base_cfg)
    controls = cfg.get("controls")
    if not isinstance(controls, dict):
        raise ValueError("Config.controls must be a mapping")
    controls["n_stages"] = int(n_stages)
    controls["vars"] = [float(value) for value in vars_flat]
    controls["stage_tsteps"] = [int(value) for value in stage_tsteps]

    if perm_realization is not None:
        cfg["perm_realization"] = int(perm_realization)

    cfg["paths"]["work_dir"] = str(work_dir.resolve())
    cfg["paths"]["output_dir"] = output_dir

    if disable_plots:
        for key in ("plot", "plot_prod_wc"):
            block = cfg.get(key)
            if isinstance(block, dict):
                block["enable"] = False
    return cfg


def evaluate_sequence(
    base_cfg: dict,
    *,
    vars_flat: list[float],
    n_stages: int,
    stage_tsteps: list[int],
    work_dir: Path,
    perm_realization: int | None = None,
    disable_plots: bool = True,
    quiet: bool = True,
    cleanup_workdir: bool = True,
) -> dict[str, Any]:
    cfg = build_eval_config(
        base_cfg,
        vars_flat=vars_flat,
        n_stages=n_stages,
        stage_tsteps=stage_tsteps,
        work_dir=work_dir,
        perm_realization=perm_realization,
        disable_plots=disable_plots,
    )
    return run_egg_evaluation(
        cfg,
        allow_schedule_truncation=False,
        quiet=quiet,
        cleanup_workdir=cleanup_workdir,
    )


def repair_early_wc_by_stage1_scaling(
    base_cfg: dict,
    *,
    vars_flat: list[float],
    n_stages: int,
    stage_tsteps: list[int],
    work_dir_root: Path,
    perm_realization: int | None = None,
    stage1_scales: list[float] | None = None,
    objective_metric: str = "npv_usd",
) -> dict[str, Any]:
    if n_stages < 1:
        raise ValueError("n_stages must be >= 1")
    if len(vars_flat) != n_stages * 8:
        raise ValueError("vars_flat length mismatch")

    factors = stage1_scales or [0.95, 0.9, 0.85, 0.8, 0.75]
    history: list[dict[str, Any]] = []
    best_feasible: dict[str, Any] | None = None
    cumulative_cost = 0.0
    base = np.asarray(vars_flat, dtype=np.float64)
    low, high = get_injection_bounds(base_cfg)
    stage1_low = low.astype(np.float64)
    stage1_high = high.astype(np.float64)

    for idx, factor in enumerate(factors, start=1):
        candidate = base.copy()
        candidate[:8] = np.clip(candidate[:8] * float(factor), stage1_low, stage1_high)
        result = evaluate_sequence(
            base_cfg,
            vars_flat=candidate.tolist(),
            n_stages=n_stages,
            stage_tsteps=stage_tsteps,
            work_dir=work_dir_root / f"repair_scale_{idx:02d}",
            perm_realization=perm_realization,
            cleanup_workdir=True,
        )
        cumulative_cost += float(result["NORMALIZED_SIM_COST"])
        row = {
            "stage1_scale": float(factor),
            "normalized_sim_cost": float(result["NORMALIZED_SIM_COST"]),
            "cumulative_sim_cost": cumulative_cost,
            "npv_usd": float(result["NPV_USD"]),
            "discounted_npv_usd": float(result["DISCOUNTED_NPV_USD"]),
            "objective_metric": objective_metric,
            "objective_usd": objective_value_from_result(result, objective_metric),
            "feasible": all(value == 1 for value in result["C_ok"]),
            "constraint_slacks": {
                key: result.get(key)
                for key in ("g_winj", "g_wprod", "g_liq", "g_wc", "g_wc_early", "g_bt_spread")
            },
            "vars_flat": candidate.tolist(),
        }
        history.append(row)
        if row["feasible"] and (best_feasible is None or row["objective_usd"] > float(best_feasible["objective_usd"])):
            best_feasible = row

    return {
        "history": history,
        "best_feasible": best_feasible,
        "total_repair_normalized_cost": cumulative_cost,
    }
