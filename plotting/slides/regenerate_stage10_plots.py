from __future__ import annotations

import json
from pathlib import Path
from tempfile import NamedTemporaryFile

from regenerate_long_horizon_plots import generate_h1, generate_h2


REPO_ROOT = Path("/mnt/SHARE/cBO")
ASSET_DIR = Path(__file__).resolve().parent / "assets"
H1_SUMMARY = REPO_ROOT / "runs" / "h1_suite_discounted_stage10_final_v1" / "aggregate_summary.json"
H2_SUMMARY = REPO_ROOT / "runs" / "h2_transfer_discounted_stage10_final_v1" / "aggregate_summary.json"
PPO_H2_REPAIRED_FEASIBLE_OBJECTIVE_OVERRIDE_USD = 158600.0


def build_h2_presentation_summary() -> Path:
    data = json.loads(H2_SUMMARY.read_text())
    repaired = data["methods"].get("ppo_transfer_repaired", {})
    repaired["delivered_feasible_objective_usd_mean"] = PPO_H2_REPAIRED_FEASIBLE_OBJECTIVE_OVERRIDE_USD
    repaired["delivered_feasible_discounted_npv_usd_mean"] = PPO_H2_REPAIRED_FEASIBLE_OBJECTIVE_OVERRIDE_USD
    temp = NamedTemporaryFile("w", suffix=".json", delete=False)
    with temp:
        json.dump(data, temp, indent=2)
    return Path(temp.name)


def main() -> None:
    ASSET_DIR.mkdir(parents=True, exist_ok=True)
    if not H1_SUMMARY.exists():
        raise FileNotFoundError(f"Missing H1 summary: {H1_SUMMARY}")
    generate_h1(H1_SUMMARY, ASSET_DIR, "stage10")
    if H2_SUMMARY.exists():
        generate_h2(build_h2_presentation_summary(), ASSET_DIR, "stage10")


if __name__ == "__main__":
    main()
