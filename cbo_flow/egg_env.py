#!/usr/bin/env python3
from __future__ import annotations

import copy
import math
from pathlib import Path
from typing import Any

import gymnasium as gym
import numpy as np

from cbo_flow.egg_main import load_cfg, parse_tstep_blocks, run_egg_evaluation
from cbo_flow.experiment_utils import objective_value_from_result


class EggStageEnv(gym.Env[np.ndarray, np.ndarray]):
    metadata = {"render_modes": []}

    def __init__(
        self,
        config_path: str | Path,
        *,
        n_stages: int = 4,
        stage_tsteps: list[int] | None = None,
        episode_root: str | Path | None = None,
        disable_plots: bool = True,
        perm_realizations: list[int] | None = None,
        normalize_actions: bool = True,
        objective_metric: str = "npv_usd",
        npv_scale: float = 1.0e-5,
        violation_penalty: float = 5.0,
        slack_penalty_scale: float = 0.25,
        wc_early_penalty_weight: float = 1.0,
        terminal_npv_bonus_scale: float = 0.0,
        terminal_feasible_bonus: float = 0.0,
        terminal_infeasible_penalty: float = 0.0,
        hard_constraint_terminate: bool = False,
        cleanup_workdirs: bool = True,
    ) -> None:
        super().__init__()

        self.config_path = Path(config_path).resolve()
        self.repo_root = self.config_path.parents[1]
        self.base_cfg = self._resolve_config_paths(load_cfg(self.config_path))
        self.n_stages = int(n_stages)
        if self.n_stages < 1:
            raise ValueError("n_stages must be >= 1")

        self.stage_tsteps = stage_tsteps or self._default_stage_tsteps(self.n_stages)
        if len(self.stage_tsteps) != self.n_stages:
            raise ValueError("stage_tsteps must have one entry per stage")
        if any(value <= 0 for value in self.stage_tsteps):
            raise ValueError("stage_tsteps values must be positive")

        self.episode_root = Path(episode_root) if episode_root is not None else self.repo_root / "runs" / "rl_env"
        self.episode_root.mkdir(parents=True, exist_ok=True)

        self.disable_plots = disable_plots
        self.perm_realizations = list(perm_realizations or [])
        self.normalize_actions = bool(normalize_actions)
        self.objective_metric = str(objective_metric)
        self.npv_scale = float(npv_scale)
        self.violation_penalty = float(violation_penalty)
        self.slack_penalty_scale = float(slack_penalty_scale)
        self.wc_early_penalty_weight = float(wc_early_penalty_weight)
        self.terminal_npv_bonus_scale = float(terminal_npv_bonus_scale)
        self.terminal_feasible_bonus = float(terminal_feasible_bonus)
        self.terminal_infeasible_penalty = float(terminal_infeasible_penalty)
        self.hard_constraint_terminate = bool(hard_constraint_terminate)
        self.cleanup_workdirs = bool(cleanup_workdirs)

        bounds = self._get_bounds()
        self._action_low = np.full(8, bounds["Q_INJ_MIN"], dtype=np.float32)
        self._action_high = np.full(8, bounds["Q_INJ_MAX"], dtype=np.float32)
        if self.normalize_actions:
            self.action_space = gym.spaces.Box(
                low=np.full(8, -1.0, dtype=np.float32),
                high=np.full(8, 1.0, dtype=np.float32),
                dtype=np.float32,
            )
        else:
            self.action_space = gym.spaces.Box(low=self._action_low, high=self._action_high, dtype=np.float32)

        obs_shape = (26,)
        self.observation_space = gym.spaces.Box(
            low=np.full(obs_shape, -np.inf, dtype=np.float32),
            high=np.full(obs_shape, np.inf, dtype=np.float32),
            dtype=np.float32,
        )

        self._episode_idx = 0
        self._episode_root_current: Path | None = None
        self._actions: list[list[float]] = []
        self._current_stage = 0
        self._prev_objective = 0.0
        self._perm_realization: int | None = None
        self._last_result: dict[str, Any] | None = None

    def _resolve_config_paths(self, cfg: dict) -> dict:
        resolved = copy.deepcopy(cfg)
        paths = resolved.get("paths")
        if not isinstance(paths, dict):
            raise ValueError("Config.paths must be a mapping")
        for key in ("dataset_root", "work_dir"):
            value = paths.get(key)
            if isinstance(value, str):
                path = Path(value)
                if not path.is_absolute():
                    paths[key] = str((self.repo_root / path).resolve())
        return resolved

    def _get_bounds(self) -> dict[str, float]:
        controls = self.base_cfg.get("controls")
        if not isinstance(controls, dict):
            raise ValueError("Config.controls must be a mapping")
        bounds = controls.get("bounds")
        if not isinstance(bounds, dict):
            raise ValueError("Config.controls.bounds must be a mapping")
        q_inj_min = float(bounds.get("Q_INJ_MIN", 0.0))
        q_inj_max = float(bounds.get("Q_INJ_MAX", 1.0))
        return {"Q_INJ_MIN": q_inj_min, "Q_INJ_MAX": q_inj_max}

    def _default_stage_tsteps(self, n_stages: int) -> list[int]:
        dataset_root = Path(self.base_cfg["paths"]["dataset_root"])
        schedule_path = dataset_root / "Eclipse" / "SCHEDULE_NEW.INC"
        _, blocks, _ = parse_tstep_blocks(schedule_path.read_text())
        base = len(blocks) // n_stages
        rem = len(blocks) % n_stages
        return [base + (1 if idx < rem else 0) for idx in range(n_stages)]

    def _next_episode_root(self) -> Path:
        self._episode_idx += 1
        episode_root = self.episode_root / f"episode_{self._episode_idx:04d}"
        episode_root.mkdir(parents=True, exist_ok=True)
        return episode_root

    def _sample_perm_realization(self) -> int | None:
        if not self.perm_realizations:
            return int(self.base_cfg.get("perm_realization")) if self.base_cfg.get("perm_realization") is not None else None
        idx = int(self.np_random.integers(0, len(self.perm_realizations)))
        return int(self.perm_realizations[idx])

    def _normalize_action(self, action: np.ndarray) -> np.ndarray:
        span = self._action_high - self._action_low
        safe_span = np.where(span > 0.0, span, 1.0)
        return ((action - self._action_low) / safe_span).astype(np.float32)

    def _denormalize_action(self, action: np.ndarray) -> np.ndarray:
        if not self.normalize_actions:
            return np.clip(action, self._action_low, self._action_high).astype(np.float32)
        clipped = np.clip(action, -1.0, 1.0)
        scaled = 0.5 * (clipped + 1.0)
        return (self._action_low + scaled * (self._action_high - self._action_low)).astype(np.float32)

    @staticmethod
    def _signed_log1p(value: float, scale: float = 1.0) -> float:
        if not math.isfinite(value):
            return 50.0 if value > 0 else -50.0
        if scale <= 0:
            scale = 1.0
        magnitude = math.log1p(abs(value) / scale)
        return magnitude if value >= 0 else -magnitude

    def _build_observation(self, result: dict[str, Any] | None, last_action: np.ndarray | None) -> np.ndarray:
        action_features = np.zeros(8, dtype=np.float32) if last_action is None else self._normalize_action(last_action)
        if result is None:
            base = np.zeros(18, dtype=np.float32)
        else:
            snapshot = result["summary_snapshot"]
            base = np.array(
                [
                    self._current_stage / self.n_stages,
                    (self.n_stages - self._current_stage) / self.n_stages,
                    float(snapshot["YEARS"]) / 10.0,
                    objective_value_from_result(result, self.objective_metric) / 1.0e5,
                    float(snapshot["FOPT"]) / 1.0e5,
                    float(snapshot["FWPT"]) / 1.0e5,
                    float(snapshot["FWIT"]) / 1.0e5,
                    float(snapshot["FOPR"]) / 1.0e3,
                    float(snapshot["FWPR"]) / 1.0e3,
                    float(snapshot["FWIR"]) / 1.0e3,
                    float(snapshot["QLIQ"]) / 1.0e3,
                    float(snapshot["WC"]),
                    self._signed_log1p(float(result.get("g_winj", 0.0) or 0.0), scale=10.0),
                    self._signed_log1p(float(result.get("g_wprod", 0.0) or 0.0), scale=10.0),
                    self._signed_log1p(float(result.get("g_liq", 0.0) or 0.0), scale=10.0),
                    self._signed_log1p(float(result.get("g_wc", 0.0) or 0.0), scale=0.01),
                    self._signed_log1p(float(result.get("g_wc_early", 0.0) or 0.0), scale=0.01),
                    self._signed_log1p(float(result.get("g_bt_spread", 0.0) or 0.0), scale=1.0),
                ],
                dtype=np.float32,
            )
        return np.concatenate([base, action_features]).astype(np.float32)

    def _compute_reward(self, result: dict[str, Any], prev_objective: float, *, is_terminal: bool) -> float:
        objective_usd = objective_value_from_result(result, self.objective_metric)
        delta_npv = objective_usd - prev_objective
        violations = 0
        slack_penalty = 0.0
        for key in ("g_winj", "g_wprod", "g_liq", "g_wc", "g_wc_early", "g_bt_spread"):
            raw = result.get(key)
            if raw is None:
                continue
            penalty_weight = self.wc_early_penalty_weight if key == "g_wc_early" else 1.0
            value = float(raw)
            if not math.isfinite(value):
                violations += penalty_weight
                slack_penalty += 50.0 * penalty_weight
                continue
            if value > 0.0:
                violations += penalty_weight
                slack_penalty += math.log1p(value) * penalty_weight
        reward = delta_npv * self.npv_scale - violations * self.violation_penalty - slack_penalty * self.slack_penalty_scale
        if is_terminal:
            reward += objective_usd * self.terminal_npv_bonus_scale
            if all(value == 1 for value in result["C_ok"]):
                reward += self.terminal_feasible_bonus
            else:
                reward -= self.terminal_infeasible_penalty
        return reward

    def _build_stage_config(self, episode_root: Path) -> dict:
        cfg = copy.deepcopy(self.base_cfg)
        if self.disable_plots:
            for key in ("plot", "plot_prod_wc"):
                block = cfg.get(key)
                if isinstance(block, dict):
                    block["enable"] = False

        if self._perm_realization is not None:
            cfg["perm_realization"] = int(self._perm_realization)

        controls = cfg["controls"]
        controls["n_stages"] = len(self._actions)
        controls["vars"] = [value for stage in self._actions for value in stage]
        controls["stage_tsteps"] = self.stage_tsteps[: len(self._actions)]

        cfg["paths"]["work_dir"] = str((episode_root / f"stage_{len(self._actions):02d}").resolve())
        return cfg

    def reset(self, *, seed: int | None = None, options: dict[str, Any] | None = None) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        self._actions = []
        self._current_stage = 0
        self._prev_objective = 0.0
        self._last_result = None
        self._perm_realization = self._sample_perm_realization()
        self._episode_root_current = self._next_episode_root()
        info = {"perm_realization": self._perm_realization, "n_stages": self.n_stages}
        return self._build_observation(None, None), info

    def step(self, action: np.ndarray) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        if self._current_stage >= self.n_stages:
            raise RuntimeError("Episode is done; call reset() before step().")

        raw_action = np.asarray(action, dtype=np.float32)
        if raw_action.shape != (8,):
            raise ValueError("Action must have shape (8,)")
        action_arr = self._denormalize_action(raw_action)
        self._actions.append([float(value) for value in action_arr])
        self._current_stage += 1

        if self._episode_root_current is None:
            raise RuntimeError("Episode root is not initialized; call reset() first.")
        cfg = self._build_stage_config(self._episode_root_current)
        prev_objective = self._prev_objective
        result = run_egg_evaluation(
            cfg,
            allow_schedule_truncation=True,
            quiet=True,
            cleanup_workdir=self.cleanup_workdirs,
        )
        is_terminal = self._current_stage >= self.n_stages
        reward = self._compute_reward(result, prev_objective, is_terminal=is_terminal)
        self._prev_objective = objective_value_from_result(result, self.objective_metric)
        self._last_result = result

        terminated = is_terminal
        if self.hard_constraint_terminate and any(value == 0 for value in result["C_ok"]):
            terminated = True

        info = {
            "stage": self._current_stage,
            "perm_realization": self._perm_realization,
            "npv_usd": float(result["NPV_USD"]),
            "discounted_npv_usd": float(result["DISCOUNTED_NPV_USD"]),
            "objective_metric": self.objective_metric,
            "objective_usd": objective_value_from_result(result, self.objective_metric),
            "feasible": all(value == 1 for value in result["C_ok"]),
            "action_physical": [float(value) for value in action_arr],
            "normalized_sim_cost": float(result["NORMALIZED_SIM_COST"]),
            "run_tstep_blocks": int(result["RUN_TSTEP_BLOCKS"]),
            "full_horizon_tstep_blocks": int(result["FULL_HORIZON_TSTEP_BLOCKS"]),
            "result": result,
        }
        obs = self._build_observation(result, action_arr)
        return obs, float(reward), terminated, False, info

    def render(self) -> None:
        return None
