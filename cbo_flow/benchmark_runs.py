#!/usr/bin/env python3
from __future__ import annotations

import argparse
import copy
import csv
import json
from pathlib import Path
import re
import statistics
import subprocess
import sys
import time

import yaml


FLOAT_PATTERNS = {
    "setup_s": re.compile(r"^\s*Setup time:\s+(?P<value>[0-9]+(?:\.[0-9]+)?)\s+s$", re.MULTILINE),
    "simulation_s": re.compile(r"^\s*Simulation time:\s+(?P<value>[0-9]+(?:\.[0-9]+)?)\s+s$", re.MULTILINE),
    "output_write_s": re.compile(r"^\s*Output write time:\s+(?P<value>[0-9]+(?:\.[0-9]+)?)\s+s$", re.MULTILINE),
    "obj": re.compile(r"^OBJ = (?P<value>[-+0-9.eE]+);$", re.MULTILINE),
    "npv_usd": re.compile(r"^NPV_USD = (?P<value>[-+0-9.eE]+);$", re.MULTILINE),
}

INT_PATTERNS = {
    "mpi_processes": re.compile(r"^Number of MPI processes:\s+(?P<value>\d+)$", re.MULTILINE),
    "threads_per_process": re.compile(r"^Threads per MPI process:\s+(?P<value>\d+)$", re.MULTILINE),
}

TEXT_PATTERNS = {
    "c_ok": re.compile(r"^C_ok = \[(?P<value>[^\]]*)\];$", re.MULTILINE),
    "run_dir": re.compile(r"^RUN_DIR = '(?P<value>[^']+)';$", re.MULTILINE),
    "output_dir": re.compile(r"^OUTPUT_DIR = '(?P<value>[^']+)';$", re.MULTILINE),
}


def load_yaml(path: Path) -> dict:
    cfg = yaml.safe_load(path.read_text())
    if not isinstance(cfg, dict):
        raise ValueError(f"Config root must be a mapping: {path}")
    return cfg


def dump_yaml(path: Path, data: dict) -> None:
    path.write_text(yaml.safe_dump(data, sort_keys=False))


def parse_optional_float(pattern: re.Pattern[str], text: str) -> float | None:
    match = pattern.search(text)
    if match is None:
        return None
    return float(match.group("value"))


def parse_optional_int(pattern: re.Pattern[str], text: str) -> int | None:
    match = pattern.search(text)
    if match is None:
        return None
    return int(match.group("value"))


def parse_optional_text(pattern: re.Pattern[str], text: str) -> str | None:
    match = pattern.search(text)
    if match is None:
        return None
    return match.group("value").strip()


def summarize(values: list[float]) -> dict[str, float | None]:
    if not values:
        return {"min": None, "mean": None, "max": None, "stdev": None}
    return {
        "min": min(values),
        "mean": statistics.mean(values),
        "max": max(values),
        "stdev": statistics.stdev(values) if len(values) > 1 else 0.0,
    }


def fmt_stat(value: float | None) -> str:
    if value is None:
        return "n/a"
    return f"{value:.2f}s"


def main() -> None:
    parser = argparse.ArgumentParser(description="Run egg_main.py repeatedly and summarize timings")
    parser.add_argument("--config", type=Path, default=Path("cbo_flow/egg_config.yaml"))
    parser.add_argument("--runs", type=int, default=10)
    parser.add_argument("--benchmark-dir", type=Path, default=Path("runs/benchmark_10"))
    parser.add_argument("--disable-plots", action="store_true")
    parser.add_argument("--python", default=sys.executable)
    args = parser.parse_args()

    if args.runs < 1:
        raise ValueError("--runs must be >= 1")

    repo_root = Path.cwd()
    base_cfg = load_yaml(args.config)
    benchmark_dir = args.benchmark_dir
    benchmark_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, object]] = []

    for run_idx in range(1, args.runs + 1):
        run_name = f"run_{run_idx:02d}"
        run_root = benchmark_dir / run_name
        run_root.mkdir(parents=True, exist_ok=True)

        cfg = copy.deepcopy(base_cfg)
        paths = cfg.get("paths")
        if not isinstance(paths, dict):
            raise ValueError("Config.paths must be a mapping")
        paths["work_dir"] = str(run_root / "work")

        if args.disable_plots:
            plot_cfg = cfg.get("plot")
            if isinstance(plot_cfg, dict):
                plot_cfg["enable"] = False
            plot_prod_wc_cfg = cfg.get("plot_prod_wc")
            if isinstance(plot_prod_wc_cfg, dict):
                plot_prod_wc_cfg["enable"] = False

        cfg_path = run_root / "config.yaml"
        dump_yaml(cfg_path, cfg)

        cmd = [args.python, "cbo_flow/egg_main.py", "--config", str(cfg_path)]
        t0 = time.perf_counter()
        completed = subprocess.run(
            cmd,
            cwd=repo_root,
            text=True,
            capture_output=True,
            check=True,
        )
        wall_s = time.perf_counter() - t0
        stdout = completed.stdout

        row: dict[str, object] = {
            "run": run_idx,
            "wall_s": wall_s,
            "stdout_path": str((run_root / "stdout.txt").resolve()),
            "stderr_path": str((run_root / "stderr.txt").resolve()),
        }
        for key, pattern in FLOAT_PATTERNS.items():
            row[key] = parse_optional_float(pattern, stdout)
        for key, pattern in INT_PATTERNS.items():
            row[key] = parse_optional_int(pattern, stdout)
        for key, pattern in TEXT_PATTERNS.items():
            row[key] = parse_optional_text(pattern, stdout)

        (run_root / "stdout.txt").write_text(completed.stdout)
        (run_root / "stderr.txt").write_text(completed.stderr)
        results.append(row)

        setup_txt = "n/a" if row["setup_s"] is None else f"{float(row['setup_s']):.2f}s"
        sim_txt = "n/a" if row["simulation_s"] is None else f"{float(row['simulation_s']):.2f}s"
        print(
            f"[{run_idx}/{args.runs}] wall={wall_s:.2f}s setup={setup_txt} sim={sim_txt} "
            f"threads={row['threads_per_process']}"
        )

    numeric_fields = ["wall_s", "setup_s", "simulation_s", "output_write_s", "obj", "npv_usd"]
    summary = {
        "runs": args.runs,
        "benchmark_dir": str(benchmark_dir.resolve()),
        "disable_plots": bool(args.disable_plots),
        "metrics": {
            field: summarize([float(row[field]) for row in results if row.get(field) is not None])
            for field in numeric_fields
        },
        "mpi_processes": sorted({int(row["mpi_processes"]) for row in results if row.get("mpi_processes") is not None}),
        "threads_per_process": sorted(
            {int(row["threads_per_process"]) for row in results if row.get("threads_per_process") is not None}
        ),
        "results": results,
    }

    csv_path = benchmark_dir / "results.csv"
    json_path = benchmark_dir / "summary.json"

    fieldnames = [
        "run",
        "wall_s",
        "setup_s",
        "simulation_s",
        "output_write_s",
        "mpi_processes",
        "threads_per_process",
        "npv_usd",
        "obj",
        "c_ok",
        "run_dir",
        "output_dir",
        "stdout_path",
        "stderr_path",
    ]
    with csv_path.open("w", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in results:
            writer.writerow({name: row.get(name) for name in fieldnames})

    json_path.write_text(json.dumps(summary, indent=2) + "\n")

    print("")
    print(f"Benchmark dir: {benchmark_dir.resolve()}")
    for field in ["wall_s", "setup_s", "simulation_s", "output_write_s"]:
        stats = summary["metrics"][field]
        print(
            f"{field}: min={fmt_stat(stats['min'])} mean={fmt_stat(stats['mean'])} "
            f"max={fmt_stat(stats['max'])} stdev={fmt_stat(stats['stdev'])}"
        )
    print(f"CSV: {csv_path.resolve()}")
    print(f"JSON: {json_path.resolve()}")


if __name__ == "__main__":
    main()
