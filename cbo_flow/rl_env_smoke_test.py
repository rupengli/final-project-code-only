#!/usr/bin/env python3
from __future__ import annotations

import argparse
from pathlib import Path
import sys

if __package__ in (None, ""):
    sys.path.append(str(Path(__file__).resolve().parents[1]))

from cbo_flow.egg_env import EggStageEnv


def main() -> None:
    parser = argparse.ArgumentParser(description="Smoke-test the staged RL environment on Egg")
    parser.add_argument("--config", type=Path, default=Path("cbo_flow/egg_config_30x30x7.yaml"))
    parser.add_argument("--n-stages", type=int, default=4)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    env = EggStageEnv(
        args.config,
        n_stages=args.n_stages,
        disable_plots=True,
    )
    obs, info = env.reset(seed=args.seed)
    print(f"reset: obs_shape={obs.shape} info={info}")

    terminated = False
    total_reward = 0.0
    while not terminated:
        action = env.action_space.sample()
        obs, reward, terminated, truncated, step_info = env.step(action)
        total_reward += reward
        print(
            f"stage={step_info['stage']} reward={reward:.4f} total_reward={total_reward:.4f} "
            f"npv_usd={step_info['npv_usd']:.2f} feasible={step_info['feasible']} "
            f"truncated={truncated} obs_shape={obs.shape}"
        )


if __name__ == "__main__":
    main()
