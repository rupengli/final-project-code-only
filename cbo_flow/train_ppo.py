#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys
from typing import Any

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from cbo_flow.egg_env import EggStageEnv
from cbo_flow.experiment_utils import load_base_config, repair_early_wc_by_stage1_scaling


class EpisodeStatsCallback(BaseCallback):
    def __init__(self, *, threshold_npv_usd: float | None = None) -> None:
        super().__init__()
        self.threshold_npv_usd = threshold_npv_usd
        self.objective_metric = "npv_usd"
        self.episodes: list[dict[str, Any]] = []
        self.calls_to_threshold: int | None = None
        self.normalized_cost_to_threshold: float | None = None
        self.total_normalized_sim_cost = 0.0
        self.first_feasible: dict[str, Any] | None = None

    def set_objective_metric(self, metric: str) -> None:
        self.objective_metric = str(metric)

    def _on_step(self) -> bool:
        infos = self.locals.get("infos", [])
        dones = self.locals.get("dones", [])
        for done, info in zip(dones, infos):
            self.total_normalized_sim_cost += float(info.get("normalized_sim_cost", 1.0))
            if not done:
                continue
            objective_usd = float(info.get("objective_usd", info.get("npv_usd", 0.0)))
            feasible = bool(info.get("feasible", False))
            episode = {
                "simulator_calls": int(self.num_timesteps),
                "normalized_sim_cost": float(self.total_normalized_sim_cost),
                "objective_metric": self.objective_metric,
                "objective_usd": objective_usd,
                "npv_usd": float(info.get("npv_usd", 0.0)),
                "discounted_npv_usd": float(info.get("discounted_npv_usd", info.get("npv_usd", 0.0))),
                "feasible": feasible,
            }
            self.episodes.append(episode)
            if feasible and self.first_feasible is None:
                self.first_feasible = episode
            if self.threshold_npv_usd is not None and feasible and objective_usd >= self.threshold_npv_usd:
                if self.calls_to_threshold is None:
                    self.calls_to_threshold = int(self.num_timesteps)
                    self.normalized_cost_to_threshold = float(self.total_normalized_sim_cost)
        return True


def make_env(
    *,
    config_path: Path,
    n_stages: int,
    seed: int,
    perm_realizations: list[int] | None,
    episode_root: Path,
    objective_metric: str = "npv_usd",
    npv_scale: float,
    violation_penalty: float,
    slack_penalty_scale: float,
    wc_early_penalty_weight: float,
    terminal_npv_bonus_scale: float,
    terminal_feasible_bonus: float,
    terminal_infeasible_penalty: float,
) -> EggStageEnv:
    env = EggStageEnv(
        config_path,
        n_stages=n_stages,
        episode_root=episode_root,
        disable_plots=True,
        cleanup_workdirs=True,
        perm_realizations=perm_realizations,
        objective_metric=objective_metric,
        npv_scale=npv_scale,
        violation_penalty=violation_penalty,
        slack_penalty_scale=slack_penalty_scale,
        wc_early_penalty_weight=wc_early_penalty_weight,
        terminal_npv_bonus_scale=terminal_npv_bonus_scale,
        terminal_feasible_bonus=terminal_feasible_bonus,
        terminal_infeasible_penalty=terminal_infeasible_penalty,
    )
    env.reset(seed=seed)
    return env


def evaluate_policy(
    model: PPO,
    env: EggStageEnv,
    *,
    episodes: int,
    seed: int,
    repair_early_wc: bool,
    repair_stage1_scales: list[float],
    objective_metric: str = "npv_usd",
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for episode_idx in range(episodes):
        obs, info = env.reset(seed=seed + episode_idx)
        terminated = False
        total_reward = 0.0
        total_normalized_sim_cost = 0.0
        final_info = info
        action_sequence: list[list[float]] = []
        while not terminated:
            action, _ = model.predict(obs, deterministic=True)
            obs, reward, terminated, truncated, final_info = env.step(action)
            total_reward += float(reward)
            total_normalized_sim_cost += float(final_info.get("normalized_sim_cost", 1.0))
            action_sequence.append([float(value) for value in final_info.get("action_physical", [])])
            if truncated:
                break
        rows.append(
            {
                "episode": episode_idx + 1,
                "total_reward": total_reward,
                "normalized_sim_cost": total_normalized_sim_cost,
                "npv_usd": float(final_info["npv_usd"]),
                "discounted_npv_usd": float(final_info.get("discounted_npv_usd", final_info["npv_usd"])),
                "objective_metric": objective_metric,
                "objective_usd": float(final_info.get("objective_usd", final_info["npv_usd"])),
                "feasible": bool(final_info["feasible"]),
                "perm_realization": final_info["perm_realization"],
                "action_sequence": action_sequence,
                "constraint_slacks": {
                    key: final_info["result"].get(key)
                    for key in ("g_winj", "g_wprod", "g_liq", "g_wc", "g_wc_early", "g_bt_spread")
                },
            }
        )
        row = rows[-1]
        only_early_wc_violated = (
            (row["constraint_slacks"].get("g_wc_early") or 0.0) > 0.0
            and all((row["constraint_slacks"].get(key) or 0.0) <= 0.0 for key in ("g_winj", "g_wprod", "g_liq", "g_wc", "g_bt_spread"))
        )
        if repair_early_wc and not row["feasible"] and only_early_wc_violated:
            action_flat = [value for stage in action_sequence for value in stage]
            repair = repair_early_wc_by_stage1_scaling(
                env.base_cfg,
                vars_flat=action_flat,
                n_stages=env.n_stages,
                stage_tsteps=env.stage_tsteps,
                work_dir_root=env.episode_root / f"repair_episode_{episode_idx + 1:04d}",
                perm_realization=final_info["perm_realization"],
                stage1_scales=repair_stage1_scales,
                objective_metric=objective_metric,
            )
            row["repair"] = repair
            if repair["best_feasible"] is not None:
                best = repair["best_feasible"]
                row["repair_used"] = True
                row["raw_normalized_sim_cost"] = row["normalized_sim_cost"]
                row["raw_npv_usd"] = row["npv_usd"]
                row["raw_discounted_npv_usd"] = row["discounted_npv_usd"]
                row["raw_objective_usd"] = row["objective_usd"]
                row["raw_feasible"] = row["feasible"]
                row["normalized_sim_cost"] = float(row["normalized_sim_cost"]) + float(repair["total_repair_normalized_cost"])
                row["npv_usd"] = float(best["npv_usd"])
                row["discounted_npv_usd"] = float(best["discounted_npv_usd"])
                row["objective_usd"] = float(best["objective_usd"])
                row["feasible"] = True
                row["action_sequence"][0] = [float(value) for value in best["vars_flat"][:8]]
                row["constraint_slacks"] = best["constraint_slacks"]
            else:
                row["repair_used"] = False
    return rows


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    best_feasible = None
    feasible_rows = [row for row in rows if row["feasible"]]
    if feasible_rows:
        best_feasible = max(feasible_rows, key=lambda row: float(row["objective_usd"]))
    return {
        "episodes": rows,
        "mean_npv_usd": sum(float(row["npv_usd"]) for row in rows) / len(rows),
        "mean_discounted_npv_usd": sum(float(row["discounted_npv_usd"]) for row in rows) / len(rows),
        "mean_objective_usd": sum(float(row["objective_usd"]) for row in rows) / len(rows),
        "feasibility_rate": sum(1 for row in rows if row["feasible"]) / len(rows),
        "mean_eval_normalized_sim_cost": sum(float(row["normalized_sim_cost"]) for row in rows) / len(rows),
        "best_feasible": best_feasible,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train PPO on the staged Egg control environment")
    parser.add_argument("--config", type=Path, default=Path("cbo_flow/egg_config_30x30x7.yaml"))
    parser.add_argument("--n-stages", type=int, default=4)
    parser.add_argument("--total-timesteps", type=int, default=128)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--perm-realizations", type=int, nargs="*", default=None)
    parser.add_argument("--eval-episodes", type=int, default=4)
    parser.add_argument("--threshold-npv-usd", type=float, default=None)
    parser.add_argument("--objective-metric", choices=["npv_usd", "discounted_npv_usd"], default="npv_usd")
    parser.add_argument("--output-dir", type=Path, default=Path("runs/h1_ppo"))
    parser.add_argument("--rollout-steps", type=int, default=4)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--npv-scale", type=float, default=1.0e-5)
    parser.add_argument("--violation-penalty", type=float, default=5.0)
    parser.add_argument("--slack-penalty-scale", type=float, default=0.25)
    parser.add_argument("--wc-early-penalty-weight", type=float, default=1.0)
    parser.add_argument("--terminal-npv-bonus-scale", type=float, default=0.0)
    parser.add_argument("--terminal-feasible-bonus", type=float, default=0.0)
    parser.add_argument("--terminal-infeasible-penalty", type=float, default=0.0)
    parser.add_argument("--eval-repair-early-wc", action="store_true")
    parser.add_argument("--repair-stage1-scales", type=float, nargs="*", default=[0.95, 0.9, 0.85, 0.8, 0.75])
    args = parser.parse_args()

    repo_root, _ = load_base_config(args.config)
    output_dir = args.output_dir
    if not output_dir.is_absolute():
        output_dir = repo_root / output_dir
    output_dir = output_dir / f"ppo_s{args.seed}_n{args.n_stages}"
    output_dir.mkdir(parents=True, exist_ok=True)

    train_episode_root = output_dir / "train_env"
    eval_episode_root = output_dir / "eval_env"

    vec_env = DummyVecEnv(
        [
            lambda: Monitor(
                make_env(
                    config_path=args.config.resolve(),
                    n_stages=args.n_stages,
                    seed=args.seed,
                    perm_realizations=args.perm_realizations,
                    episode_root=train_episode_root,
                    objective_metric=args.objective_metric,
                    npv_scale=args.npv_scale,
                    violation_penalty=args.violation_penalty,
                    slack_penalty_scale=args.slack_penalty_scale,
                    wc_early_penalty_weight=args.wc_early_penalty_weight,
                    terminal_npv_bonus_scale=args.terminal_npv_bonus_scale,
                    terminal_feasible_bonus=args.terminal_feasible_bonus,
                    terminal_infeasible_penalty=args.terminal_infeasible_penalty,
                )
            )
        ]
    )
    rollout_steps = max(args.rollout_steps, args.n_stages, 2)
    batch_size = max(2, min(args.batch_size, rollout_steps))
    model = PPO(
        "MlpPolicy",
        vec_env,
        verbose=1,
        seed=args.seed,
        n_steps=rollout_steps,
        batch_size=batch_size,
        gamma=0.99,
        learning_rate=3.0e-4,
    )
    callback = EpisodeStatsCallback(threshold_npv_usd=args.threshold_npv_usd)
    callback.set_objective_metric(args.objective_metric)
    model.learn(total_timesteps=args.total_timesteps, callback=callback, progress_bar=False)
    model_path = output_dir / "ppo_model.zip"
    model.save(model_path)

    eval_env = make_env(
        config_path=args.config.resolve(),
        n_stages=args.n_stages,
        seed=args.seed + 1000,
        perm_realizations=args.perm_realizations,
        episode_root=eval_episode_root,
        objective_metric=args.objective_metric,
        npv_scale=args.npv_scale,
        violation_penalty=args.violation_penalty,
        slack_penalty_scale=args.slack_penalty_scale,
        wc_early_penalty_weight=args.wc_early_penalty_weight,
        terminal_npv_bonus_scale=args.terminal_npv_bonus_scale,
        terminal_feasible_bonus=args.terminal_feasible_bonus,
        terminal_infeasible_penalty=args.terminal_infeasible_penalty,
    )
    eval_rows = evaluate_policy(
        model,
        eval_env,
        episodes=args.eval_episodes,
        seed=args.seed + 1000,
        repair_early_wc=args.eval_repair_early_wc,
        repair_stage1_scales=args.repair_stage1_scales,
        objective_metric=args.objective_metric,
    )
    summary = summarize(eval_rows)
    summary.update(
        {
            "model_path": str(model_path.resolve()),
            "train_output_dir": str(output_dir.resolve()),
            "total_timesteps": args.total_timesteps,
            "simulator_calls": args.total_timesteps,
            "env_reward_config": {
                "normalize_actions": True,
                "objective_metric": args.objective_metric,
                "npv_scale": args.npv_scale,
                "violation_penalty": args.violation_penalty,
                "slack_penalty_scale": args.slack_penalty_scale,
                "wc_early_penalty_weight": args.wc_early_penalty_weight,
                "terminal_npv_bonus_scale": args.terminal_npv_bonus_scale,
                "terminal_feasible_bonus": args.terminal_feasible_bonus,
                "terminal_infeasible_penalty": args.terminal_infeasible_penalty,
            },
            "eval_repair_early_wc": args.eval_repair_early_wc,
            "repair_stage1_scales": args.repair_stage1_scales,
            "train_perm_realizations": args.perm_realizations,
            "total_normalized_training_cost": callback.total_normalized_sim_cost,
            "first_feasible": callback.first_feasible,
            "simulator_calls_to_first_feasible": None if callback.first_feasible is None else callback.first_feasible["simulator_calls"],
            "normalized_cost_to_first_feasible": None if callback.first_feasible is None else callback.first_feasible["normalized_sim_cost"],
            "calls_to_threshold": callback.calls_to_threshold,
            "normalized_cost_to_threshold": callback.normalized_cost_to_threshold,
            "training_episodes": callback.episodes,
            "objective_metric": args.objective_metric,
            "threshold_objective_usd": args.threshold_npv_usd,
        }
    )
    summary_path = output_dir / "summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")

    print(f"model: {model_path.resolve()}")
    print(f"summary: {summary_path.resolve()}")
    print(f"eval_mean_objective_usd: {summary['mean_objective_usd']:.2f}")
    print(f"eval_feasibility_rate: {summary['feasibility_rate']:.3f}")
    if summary["best_feasible"] is not None:
        print(f"best_feasible_objective_usd: {summary['best_feasible']['objective_usd']:.2f}")


if __name__ == "__main__":
    main()
