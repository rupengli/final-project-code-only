#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import yaml


CONSTRAINT_SPECS = [
    ("C1_PeakFieldWaterInjectionRate", "g_winj"),
    ("C2_PeakFieldWaterProductionRate", "g_wprod"),
    ("C3_PeakFieldLiquidRate", "g_liq"),
    ("C4_PeakFieldWaterCut", "g_wc"),
    ("C5_EarlyWaterCutUpToYears", "g_wc_early"),
    ("C6_BreakthroughTimeSpreadAcrossProducers", "g_bt_spread"),
]


def require_len(name: str, values: list[float], n: int) -> None:
    if len(values) != n:
        raise ValueError(f"{name} must have length {n}, got {len(values)}")


def load_cfg(path: Path) -> dict:
    text = path.read_text()
    if path.suffix.lower() == ".json":
        cfg = json.loads(text)
    else:
        cfg = yaml.safe_load(text)
    if not isinstance(cfg, dict):
        raise ValueError("Config root must be a mapping")
    return cfg


def save_effective_config(work_dir: Path, cfg: dict) -> None:
    work_dir.mkdir(parents=True, exist_ok=True)
    (work_dir / "effective_config.json").write_text(json.dumps(cfg, indent=2, sort_keys=True) + "\n")


def get_required(mapping: dict, key: str):
    if key not in mapping:
        raise KeyError(f"Missing config key: {key}")
    return mapping[key]


def get_required_path(mapping: dict, key: str) -> Path:
    value = get_required(mapping, key)
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{key} must be a non-empty string")
    return Path(value)


def get_optional_bool(mapping: dict, key: str) -> bool | None:
    value = mapping.get(key)
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"1", "true", "yes", "on"}:
            return True
        if lowered in {"0", "false", "no", "off"}:
            return False
    raise ValueError(f"{key} must be a boolean")


def get_optional_str(mapping: dict, key: str) -> str | None:
    value = mapping.get(key)
    if value is None:
        return None
    if not isinstance(value, str):
        raise ValueError(f"{key} must be a string")
    return value


def get_optional_float(mapping: dict, key: str) -> float | None:
    value = mapping.get(key)
    if value is None:
        return None
    return float(value)


def get_optional_str_list(mapping: dict, key: str) -> list[str]:
    value = mapping.get(key)
    if value is None:
        return []
    if not isinstance(value, list):
        raise ValueError(f"{key} must be a list")
    out: list[str] = []
    for item in value:
        if isinstance(item, (str, int, float)):
            out.append(str(item))
        else:
            raise ValueError(f"{key} entries must be strings or scalars")
    return out


def get_optional_env(mapping: dict, key: str) -> dict[str, str]:
    value = mapping.get(key)
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"{key} must be a mapping")
    out: dict[str, str] = {}
    for env_key, env_value in value.items():
        if not isinstance(env_key, str) or not env_key:
            raise ValueError(f"{key} keys must be non-empty strings")
        if not isinstance(env_value, (str, int, float)):
            raise ValueError(f"{key}[{env_key!r}] must be a string or scalar")
        out[env_key] = str(env_value)
    return out


def get_required_float(mapping: dict, key: str) -> float:
    return float(get_required(mapping, key))


def patch_schedule_new_inc(text: str, inj_rates: list[float]) -> str:
    require_len("inj_rates", inj_rates, 8)
    rx = re.compile(
        r"^(?P<prefix>\s*'INJECT(?P<idx>[1-8])'\s+.*?\s'RATE'\s+)(?P<value>[-+0-9.eEdD]+)(?P<suffix>\s+.*)$",
        flags=re.IGNORECASE | re.MULTILINE,
    )

    def replace(match: re.Match[str]) -> str:
        idx = int(match.group("idx")) - 1
        return f"{match.group('prefix')}{inj_rates[idx]:g}{match.group('suffix')}"

    out, count = rx.subn(replace, text)
    if count == 0:
        raise ValueError("Failed to patch injector rates in SCHEDULE_NEW.INC")
    return out


def patch_wconprod_bhp(deck_text: str, prod_bhp: list[float]) -> str:
    require_len("prod_bhp", prod_bhp, 4)
    rx = re.compile(
        r"^(?P<prefix>\s*'PROD(?P<idx>[1-4])'\s+'OPEN'\s+'BHP'\s+5\*\s+)(?P<value>[-+0-9.eEdD]+)(?P<suffix>\s*/\s*)$",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    seen: set[int] = set()

    def replace(match: re.Match[str]) -> str:
        idx = int(match.group("idx")) - 1
        seen.add(idx)
        return f"{match.group('prefix')}{prod_bhp[idx]:g}{match.group('suffix')}"

    out = rx.sub(replace, deck_text)
    if len(seen) != 4:
        raise ValueError("Failed to patch all producer BHP targets")
    return out


def patch_perm_include(deck_text: str, include_path: str) -> str:
    rx_real = re.compile(
        r"^(?P<lead>\s*INCLUDE\s*)\n(?P<path>\s*'.*?Permeability_Realizations/.*?'\s*/\s*)$",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    out, count = rx_real.subn(lambda m: f"{m.group('lead')}\n   '{include_path}' /", deck_text, count=1)
    if count == 1:
        return out

    rx_mdarcy = re.compile(
        r"^(?P<lead>\s*INCLUDE\s*)\n(?P<path>\s*mDARCY\.INC\s*)\n(?P<end>\s*/\s*)$",
        flags=re.IGNORECASE | re.MULTILINE,
    )
    out, count = rx_mdarcy.subn(
        lambda m: f"{m.group('lead')}\n   '{include_path}'\n{m.group('end')}",
        deck_text,
        count=1,
    )
    if count != 1:
        raise ValueError("Failed to patch permeability include")
    return out


def format_wconinje_block(inj_rates: list[float]) -> str:
    require_len("inj_rates", inj_rates, 8)
    lines = ["WCONINJE\n"]
    for idx, rate in enumerate(inj_rates, start=1):
        lines.append(f"'INJECT{idx}'\t'WATER'\t'OPEN'\t'RATE'\t{rate:g} 1* 420/\n")
    lines.append("/\n")
    return "".join(lines)


def format_wconprod_block(prod_bhp: list[float]) -> str:
    require_len("prod_bhp", prod_bhp, 4)
    lines = ["WCONPROD\n"]
    for idx, bhp in enumerate(prod_bhp, start=1):
        lines.append(f"    'PROD{idx}' 'OPEN' 'BHP' 5*  {bhp:g}/\n")
    lines.append("/\n")
    return "".join(lines)


def parse_tstep_blocks(schedule_text: str) -> tuple[str, list[str], str]:
    lines = schedule_text.splitlines(keepends=True)

    start = None
    for i, line in enumerate(lines):
        if line.strip().upper() == "WCONINJE":
            start = i
            break
    if start is None:
        raise ValueError("SCHEDULE_NEW.INC must contain WCONINJE")

    end = None
    for j in range(start + 1, len(lines)):
        if lines[j].strip() == "/":
            end = j
            break
    if end is None:
        raise ValueError("Failed to locate end of WCONINJE block")

    header = "".join(lines[: end + 1])
    rest = lines[end + 1 :]

    blocks: list[str] = []
    footer: list[str] = []
    k = 0
    while k < len(rest):
        token = rest[k].strip().upper()
        if not token or token.startswith("--"):
            k += 1
            continue
        if token == "END":
            footer = rest[k:]
            break
        if token != "TSTEP":
            raise ValueError(f"Unsupported keyword after WCONINJE: {rest[k].strip()}")
        begin = k
        k += 1
        while k < len(rest):
            if "/" in rest[k]:
                k += 1
                break
            k += 1
        blocks.append("".join(rest[begin:k]))

    if not blocks:
        raise ValueError("No TSTEP blocks found in SCHEDULE_NEW.INC")
    return header, blocks, "".join(footer)


def build_multistage_schedule(
    schedule_text: str,
    *,
    stage_inj_rates: list[list[float]],
    stage_prod_bhp: list[list[float]],
    stage_tsteps: list[int] | None,
) -> str:
    header, blocks, footer = parse_tstep_blocks(schedule_text)
    n_stages = len(stage_inj_rates)
    if len(stage_prod_bhp) != n_stages:
        raise ValueError("stage_prod_bhp length mismatch")

    if stage_tsteps is None:
        base = len(blocks) // n_stages
        rem = len(blocks) % n_stages
        stage_tsteps = [base + (1 if idx < rem else 0) for idx in range(n_stages)]
    if len(stage_tsteps) != n_stages:
        raise ValueError("stage_tsteps length must equal n_stages")
    if any(value <= 0 for value in stage_tsteps):
        raise ValueError("stage_tsteps values must be positive")
    if sum(stage_tsteps) != len(blocks):
        raise ValueError("stage_tsteps must sum to the number of TSTEP blocks")

    out = [format_wconinje_block(stage_inj_rates[0]), "\n"]
    cursor = 0
    for stage_idx in range(n_stages):
        if stage_idx > 0:
            out.append(format_wconinje_block(stage_inj_rates[stage_idx]))
            out.append("\n")
            out.append(format_wconprod_block(stage_prod_bhp[stage_idx]))
            out.append("\n")
        count = stage_tsteps[stage_idx]
        out.extend(blocks[cursor : cursor + count])
        cursor += count
        out.append("\n")
    out.append(footer)
    return "".join(out) if header.startswith("WCONINJE") else header + "\n" + "".join(out)


def build_partial_multistage_schedule(
    schedule_text: str,
    *,
    stage_inj_rates: list[list[float]],
    stage_prod_bhp: list[list[float]],
    stage_tsteps: list[int],
) -> str:
    header, blocks, footer = parse_tstep_blocks(schedule_text)
    n_stages = len(stage_inj_rates)
    if len(stage_prod_bhp) != n_stages:
        raise ValueError("stage_prod_bhp length mismatch")
    if len(stage_tsteps) != n_stages:
        raise ValueError("stage_tsteps length must equal n_stages")
    if any(value <= 0 for value in stage_tsteps):
        raise ValueError("stage_tsteps values must be positive")

    used_blocks = sum(stage_tsteps)
    if used_blocks > len(blocks):
        raise ValueError("stage_tsteps must sum to at most the number of TSTEP blocks")

    out = [format_wconinje_block(stage_inj_rates[0]), "\n"]
    cursor = 0
    for stage_idx in range(n_stages):
        if stage_idx > 0:
            out.append(format_wconinje_block(stage_inj_rates[stage_idx]))
            out.append("\n")
            out.append(format_wconprod_block(stage_prod_bhp[stage_idx]))
            out.append("\n")
        count = stage_tsteps[stage_idx]
        out.extend(blocks[cursor : cursor + count])
        cursor += count
        out.append("\n")
    out.append(footer)
    return "".join(out) if header.startswith("WCONINJE") else header + "\n" + "".join(out)


def prepare_workdir(
    *,
    dataset_root: Path,
    work_dir: Path,
    stage_inj_rates: list[list[float]],
    stage_prod_bhp: list[list[float]],
    stage_tsteps: list[int] | None,
    permeability_include: str | None,
    allow_schedule_truncation: bool = False,
) -> None:
    src_ecl = dataset_root / "Eclipse"
    if not src_ecl.exists():
        raise FileNotFoundError(f"Missing Eclipse directory: {src_ecl}")

    if work_dir.exists():
        shutil.rmtree(work_dir)
    (work_dir / "Eclipse").mkdir(parents=True, exist_ok=True)

    for path in src_ecl.rglob("*"):
        rel = path.relative_to(src_ecl)
        target = work_dir / "Eclipse" / rel
        if path.is_dir():
            target.mkdir(parents=True, exist_ok=True)
        else:
            shutil.copy2(path, target)

    src_perm = dataset_root / "Permeability_Realizations"
    if not src_perm.exists():
        raise FileNotFoundError(f"Missing Permeability_Realizations directory: {src_perm}")
    (work_dir / "Permeability_Realizations").symlink_to(src_perm.resolve(), target_is_directory=True)

    schedule_path = work_dir / "Eclipse" / "SCHEDULE_NEW.INC"
    schedule_text = schedule_path.read_text()
    schedule_text = patch_schedule_new_inc(schedule_text, stage_inj_rates[0])
    block_count = len(parse_tstep_blocks(schedule_text)[1])
    if allow_schedule_truncation and stage_tsteps is not None and sum(stage_tsteps) < block_count:
        schedule_text = build_partial_multistage_schedule(
            schedule_text,
            stage_inj_rates=stage_inj_rates,
            stage_prod_bhp=stage_prod_bhp,
            stage_tsteps=stage_tsteps,
        )
    elif len(stage_inj_rates) > 1:
        schedule_text = build_multistage_schedule(
            schedule_text,
            stage_inj_rates=stage_inj_rates,
            stage_prod_bhp=stage_prod_bhp,
            stage_tsteps=stage_tsteps,
        )
    schedule_path.write_text(schedule_text)

    deck_path = work_dir / "Eclipse" / "Egg_Model_ECL.DATA"
    deck_text = deck_path.read_text()
    deck_text = patch_wconprod_bhp(deck_text, stage_prod_bhp[0])
    if permeability_include is not None:
        deck_text = patch_perm_include(deck_text, permeability_include)
    deck_path.write_text(deck_text)


def split_cells(line: str) -> list[str]:
    parts = line.rstrip("\n").split(":")
    if len(parts) < 3:
        return []
    return [cell.strip() for cell in parts[1:-1]]


def merge_headers(header_lines: list[str]) -> list[str]:
    rows = [split_cells(line) for line in header_lines]
    if not rows or any(not row for row in rows):
        raise ValueError("Failed to parse table header")
    ncols = min(len(row) for row in rows)
    merged: list[str] = []
    for col_idx in range(ncols):
        pieces = [rows[row_idx][col_idx] for row_idx in range(len(rows))]
        merged.append(" ".join(piece for piece in pieces if piece))
    return merged


def parse_table(lines: list[str]) -> tuple[dict[str, dict[str, str]], int]:
    columns = merge_headers(lines[:3])
    rows: dict[str, dict[str, str]] = {}
    i = 3
    while i < len(lines):
        line = lines[i]
        if line.startswith(" :--------") or line.startswith(":--------"):
            return rows, i + 1
        if not line.startswith(":"):
            i += 1
            continue
        cells = split_cells(line)
        if not cells:
            i += 1
            continue
        row_name = cells[0]
        row_map: dict[str, str] = {}
        for idx in range(min(len(columns), len(cells))):
            row_map[columns[idx]] = cells[idx]
        rows[row_name] = row_map
        i += 1
    return rows, i


def find_col(columns: list[str], must_have: list[str]) -> str:
    tokens = [tok.upper() for tok in must_have]
    for col in columns:
        upper = col.upper()
        if all(tok in upper for tok in tokens):
            return col
    raise KeyError(f"Could not find column containing {must_have!r}")


def detect_prt_path(output_dir: Path) -> Path:
    prts = sorted(output_dir.glob("*.PRT"))
    if len(prts) != 1:
        raise ValueError(f"Expected exactly 1 .PRT in {output_dir}, found {len(prts)}")
    return prts[0]


def evaluate_outputs(
    *,
    output_dir: Path,
    eps: float,
    oil_price_usd_per_sm3: float,
    wprod_cost_usd_per_sm3: float,
    winj_cost_usd_per_sm3: float,
    discount_rate_annual: float,
    qliq_max: float | None,
    qwprod_max: float | None,
    qwinj_max: float | None,
    wc_max: float | None,
) -> dict:
    prt_path = detect_prt_path(output_dir)
    lines = prt_path.read_text(errors="replace").splitlines(keepends=True)

    cum_idxs = [idx for idx, line in enumerate(lines) if "CUMULATIVE PRODUCTION/INJECTION TOTALS" in line]
    if not cum_idxs:
        raise ValueError(f"Could not find cumulative totals in {prt_path}")
    i = cum_idxs[-1] + 1
    while i < len(lines) and " :  WELL  :" not in lines[i]:
        i += 1
    rows, _ = parse_table(lines[i:])
    field = rows["FIELD"]
    cols = list(field.keys())
    fopt_t = float(field[find_col(cols, ["OIL", "PROD"])].strip())
    fwpt_t = float(field[find_col(cols, ["WATER", "PROD"])].strip())
    fwit_t = float(field[find_col(cols, ["WATER", "INJ"])].strip())

    npv = oil_price_usd_per_sm3 * fopt_t - wprod_cost_usd_per_sm3 * fwpt_t - winj_cost_usd_per_sm3 * fwit_t
    obj = -npv

    discounted_npv = npv
    if discount_rate_annual > 0.0:
        from resdata.summary import Summary  # type: ignore[import-not-found]

        summary = Summary(str(detect_smspec_path(output_dir)))

        def vec(key: str) -> list[float]:
            if not summary.has_key(key):
                raise KeyError(f"Missing summary key {key}")
            return [float(value) for value in summary.numpy_vector(key)]

        years = vec("YEARS")
        fopt = vec("FOPT")
        fwpt = vec("FWPT")
        fwit = vec("FWIT")
        volume_scale = 1.0
        if abs(fopt[-1]) > eps and abs(fopt_t) > eps:
            volume_scale = fopt_t / fopt[-1]
        discounted_npv = 0.0
        prev_year = 0.0
        prev_fopt = 0.0
        prev_fwpt = 0.0
        prev_fwit = 0.0
        for year, cur_fopt, cur_fwpt, cur_fwit in zip(years, fopt, fwpt, fwit):
            dfopt = (cur_fopt - prev_fopt) * volume_scale
            dfwpt = (cur_fwpt - prev_fwpt) * volume_scale
            dfwit = (cur_fwit - prev_fwit) * volume_scale
            cash_increment = (
                oil_price_usd_per_sm3 * dfopt
                - wprod_cost_usd_per_sm3 * dfwpt
                - winj_cost_usd_per_sm3 * dfwit
            )
            interval_mid_year = 0.5 * (prev_year + year)
            discount_factor = (1.0 + discount_rate_annual) ** interval_mid_year
            discounted_npv += cash_increment / discount_factor
            prev_year = year
            prev_fopt = cur_fopt
            prev_fwpt = cur_fwpt
            prev_fwit = cur_fwit

    fopr: list[float] = []
    fwpr: list[float] = []
    fwir: list[float] = []
    j = 0
    while j < len(lines):
        line = lines[j]
        if "PRODUCTION REPORT" in line:
            j += 1
            while j < len(lines) and " :  WELL  :" not in lines[j]:
                j += 1
            rows, consumed = parse_table(lines[j:])
            field = rows["FIELD"]
            cols = list(field.keys())
            fopr.append(float(field[find_col(cols, ["OIL", "RATE"])].strip()))
            fwpr.append(float(field[find_col(cols, ["WATER", "RATE"])].strip()))
            j += consumed
            continue
        if "INJECTION REPORT" in line:
            j += 1
            while j < len(lines) and " :  WELL  :" not in lines[j]:
                j += 1
            rows, consumed = parse_table(lines[j:])
            field = rows["FIELD"]
            cols = list(field.keys())
            fwir.append(float(field[find_col(cols, ["WATER", "RATE"])].strip()))
            j += consumed
            continue
        j += 1

    qliq = [qo + qw for qo, qw in zip(fopr, fwpr)]
    wc = [qw / (qo + qw + eps) for qo, qw in zip(fopr, fwpr)]
    fopr_peak = max(fopr)
    fwpr_peak = max(fwpr)
    fwir_peak = max(fwir)
    qliq_peak = max(qliq)
    wc_peak = max(wc)

    return {
        "FOPT_T_sm3": fopt_t,
        "FWPT_T_sm3": fwpt_t,
        "FWIT_T_sm3": fwit_t,
        "NPV_USD": npv,
        "DISCOUNTED_NPV_USD": discounted_npv,
        "DISCOUNT_RATE_ANNUAL": discount_rate_annual,
        "OBJ": obj,
        "FOPR_peak": fopr_peak,
        "FWPR_peak": fwpr_peak,
        "FWIR_peak": fwir_peak,
        "Qliq_peak": qliq_peak,
        "WC_peak": wc_peak,
        "g_liq": None if qliq_max is None else qliq_peak - qliq_max,
        "g_wprod": None if qwprod_max is None else fwpr_peak - qwprod_max,
        "g_winj": None if qwinj_max is None else fwir_peak - qwinj_max,
        "g_wc": None if wc_max is None else wc_peak - wc_max,
    }


def detect_smspec_path(output_dir: Path) -> Path:
    smspec = sorted(output_dir.glob("*.SMSPEC"))
    if len(smspec) != 1:
        raise ValueError(f"Expected exactly 1 .SMSPEC in {output_dir}, found {len(smspec)}")
    return smspec[0]


def compute_breakthrough_constraints(
    *,
    output_dir: Path,
    eps: float,
    c5_cfg: dict | None,
    c6_cfg: dict | None,
) -> dict:
    if not c5_cfg and not c6_cfg:
        return {}

    from resdata.summary import Summary  # type: ignore[import-not-found]

    summary = Summary(str(detect_smspec_path(output_dir)))

    def vec(key: str) -> list[float]:
        if not summary.has_key(key):
            raise KeyError(f"Missing summary key {key}")
        return [float(value) for value in summary.numpy_vector(key)]

    years = vec("YEARS")
    out: dict = {}

    if c5_cfg and bool(c5_cfg.get("enable", False)):
        fopr = vec("FOPR")
        fwpr = vec("FWPR")
        horizon = float(c5_cfg.get("years", 2.0))
        wc_eps = float(c5_cfg.get("wc_eps", 0.01))
        idxs = [idx for idx, year in enumerate(years) if year <= horizon]
        if not idxs:
            raise ValueError(f"No summary steps found with YEARS <= {horizon}")
        wc_vals = [fwpr[idx] / (fopr[idx] + fwpr[idx] + eps) for idx in idxs]
        wc_early_max = max(wc_vals)
        out["WC_early_max"] = wc_early_max
        out["g_wc_early"] = wc_early_max - wc_eps

    if c6_cfg and bool(c6_cfg.get("enable", False)):
        wc_eps = float(c6_cfg.get("wc_eps", 0.01))
        delta_years_max = float(c6_cfg.get("delta_years_max", 1.0))
        t_bt: list[float] = []
        for well in ("PROD1", "PROD2", "PROD3", "PROD4"):
            qo = vec(f"WOPR:{well}")
            qw = vec(f"WWPR:{well}")
            wcj = [w / (o + w + eps) for o, w in zip(qo, qw)]
            hit = next((years[idx] for idx, val in enumerate(wcj) if val >= wc_eps), None)
            t_bt.append(float("inf") if hit is None else float(hit))
            out[f"t_bt_{well}_years"] = t_bt[-1]

        if all(math.isinf(value) for value in t_bt):
            spread = 0.0
        elif any(math.isinf(value) for value in t_bt):
            spread = float("inf")
        else:
            spread = max(t_bt) - min(t_bt)
        out["bt_spread_years"] = spread
        out["g_bt_spread"] = spread - delta_years_max
        out["horizon_years"] = max(years)

    return out


def load_summary_snapshot(*, output_dir: Path, eps: float) -> dict[str, float]:
    from resdata.summary import Summary  # type: ignore[import-not-found]

    summary = Summary(str(detect_smspec_path(output_dir)))

    def last_value(key: str) -> float:
        if not summary.has_key(key):
            raise KeyError(f"Missing summary key {key}")
        vector = summary.numpy_vector(key)
        if len(vector) == 0:
            raise ValueError(f"Summary key {key} is empty")
        return float(vector[-1])

    fopr = last_value("FOPR")
    fwpr = last_value("FWPR")
    fwir = last_value("FWIR")
    fopt = last_value("FOPT")
    fwpt = last_value("FWPT")
    fwit = last_value("FWIT")
    qliq = fopr + fwpr
    wc = fwpr / (qliq + eps)
    snapshot = {
        "YEARS": last_value("YEARS"),
        "FOPR": fopr,
        "FWPR": fwpr,
        "FWIR": fwir,
        "FOPT": fopt,
        "FWPT": fwpt,
        "FWIT": fwit,
        "QLIQ": qliq,
        "WC": wc,
    }

    for well in ("PROD1", "PROD2", "PROD3", "PROD4"):
        qo = last_value(f"WOPR:{well}")
        qw = last_value(f"WWPR:{well}")
        snapshot[f"WOPR_{well}"] = qo
        snapshot[f"WWPR_{well}"] = qw
        snapshot[f"WC_{well}"] = qw / (qo + qw + eps)

    return snapshot


def run_plot(
    *,
    out_dir: Path,
    source: str,
    x_mode: str,
    qliq: bool,
    wc: bool,
    wc_max: float | None,
    save_name: str,
    eps: float,
) -> Path:
    script = Path(__file__).resolve().parents[1] / "cbo_flow" / "make_plots.py"
    save_path = out_dir / save_name
    cmd = [
        sys.executable,
        str(script),
        "--output-dir",
        str(out_dir),
        "--field-source",
        source,
        "--x",
        x_mode,
        "--field-save",
        str(save_path),
        "--eps",
        str(eps),
    ]
    if qliq:
        cmd.append("--qliq")
    if wc:
        cmd.append("--wc")
    if wc_max is not None:
        cmd.extend(["--wc-max", str(wc_max)])
    subprocess.run(cmd, check=True)
    return save_path


def fmt_num(value: float) -> str:
    if math.isinf(value):
        return "Inf" if value > 0 else "-Inf"
    text = f"{value:.2f}"
    return text.rstrip("0").rstrip(".") if "." in text else text


def compute_constraint_status(result: dict) -> tuple[list[int], int]:
    c_ok: list[int] = []
    n_constraints = 0
    for _, key in CONSTRAINT_SPECS:
        value = result.get(key)
        if value is None:
            continue
        val = float(value)
        c_ok.append(1 if math.isfinite(val) and val <= 0.0 else 0)
        n_constraints += 1
    return c_ok, n_constraints


def run_egg_evaluation(
    cfg: dict,
    *,
    allow_schedule_truncation: bool = False,
    quiet: bool = False,
    cleanup_workdir: bool = False,
) -> dict:
    paths = get_required(cfg, "paths")
    flow_cfg = cfg.get("flow", {})
    controls = get_required(cfg, "controls")
    economics = get_required(cfg, "economics")
    constraints = get_required(cfg, "constraints")
    plot_cfg = cfg.get("plot", {})
    plot_prod_wc_cfg = cfg.get("plot_prod_wc", {})
    if not all(isinstance(block, dict) for block in [paths, flow_cfg, controls, economics, constraints, plot_cfg, plot_prod_wc_cfg]):
        raise ValueError("Config sections must be mappings")

    dataset_root = get_required_path(paths, "dataset_root")
    work_dir = get_required_path(paths, "work_dir")
    output_dir = str(get_required(paths, "output_dir"))
    save_effective_config(work_dir, cfg)
    schedule_source = dataset_root / "Eclipse" / "SCHEDULE_NEW.INC"
    full_horizon_tstep_blocks = len(parse_tstep_blocks(schedule_source.read_text())[1])

    n_stages = int(controls.get("n_stages", 1))
    vars_raw = get_required(controls, "vars")
    if not isinstance(vars_raw, list):
        raise ValueError("controls.vars must be a list")
    vars_flat = [float(value) for value in vars_raw]
    require_len("controls.vars", vars_flat, 8 * n_stages)
    stage_inj_rates = [vars_flat[idx * 8 : (idx + 1) * 8] for idx in range(n_stages)]

    bounds = controls.get("bounds", {})
    if not isinstance(bounds, dict):
        raise ValueError("controls.bounds must be a mapping")
    q_inj_min = get_optional_float(bounds, "Q_INJ_MIN")
    q_inj_max = get_optional_float(bounds, "Q_INJ_MAX")
    bhp_min = get_optional_float(bounds, "BHP_MIN")
    bhp_max = get_optional_float(bounds, "BHP_MAX")
    for stage_idx, stage_rates in enumerate(stage_inj_rates, start=1):
        for rate in stage_rates:
            if q_inj_min is not None and rate < q_inj_min:
                raise ValueError(f"Stage {stage_idx}: injection rate below Q_INJ_MIN={q_inj_min:g}")
            if q_inj_max is not None and rate > q_inj_max:
                raise ValueError(f"Stage {stage_idx}: injection rate above Q_INJ_MAX={q_inj_max:g}")

    prod_bhp_fixed = float(controls.get("prod_bhp_fixed", 395.0))
    stage_prod_bhp = [[prod_bhp_fixed] * 4 for _ in range(n_stages)]
    if bhp_min is not None and prod_bhp_fixed < bhp_min:
        raise ValueError(f"Producer BHP below BHP_MIN={bhp_min:g}")
    if bhp_max is not None and prod_bhp_fixed > bhp_max:
        raise ValueError(f"Producer BHP above BHP_MAX={bhp_max:g}")

    stage_tsteps = controls.get("stage_tsteps")
    if stage_tsteps is not None:
        if not isinstance(stage_tsteps, list):
            raise ValueError("controls.stage_tsteps must be a list")
        stage_tsteps = [int(value) for value in stage_tsteps]
    run_tstep_blocks = full_horizon_tstep_blocks if stage_tsteps is None else sum(stage_tsteps)
    if run_tstep_blocks <= 0:
        raise ValueError("The evaluation must include at least one TSTEP block")
    if run_tstep_blocks > full_horizon_tstep_blocks:
        raise ValueError("controls.stage_tsteps exceeds the full-horizon TSTEP budget")

    perm_realization = cfg.get("perm_realization")
    permeability_include = None
    if perm_realization is not None:
        realization = int(perm_realization)
        permeability_include = f"../Permeability_Realizations/PERM{realization}_ECL.INC"

    c1 = constraints.get("C1_PeakFieldWaterInjectionRate", {})
    c2 = constraints.get("C2_PeakFieldWaterProductionRate", {})
    c3 = constraints.get("C3_PeakFieldLiquidRate", {})
    c4 = constraints.get("C4_PeakFieldWaterCut", {})
    c5 = constraints.get("C5_EarlyWaterCutUpToYears", {})
    c6 = constraints.get("C6_BreakthroughTimeSpreadAcrossProducers", {})
    for block in [c1, c2, c3, c4, c5, c6]:
        if block is not None and not isinstance(block, dict):
            raise ValueError("Constraint blocks must be mappings")

    qwinj_max = float(c1["limit"]) if c1.get("enable", True) and c1.get("limit") is not None else None
    qliq_max = None
    if c3.get("enable", True):
        if c3.get("limit") is not None:
            qliq_max = float(c3["limit"])
        elif c3.get("limit_factor") is not None and qwinj_max is not None:
            qliq_max = float(c3["limit_factor"]) * qwinj_max
    qwprod_max = None
    if c2.get("enable", True):
        if c2.get("limit") is not None:
            qwprod_max = float(c2["limit"])
        elif c2.get("limit_factor") is not None and qwinj_max is not None:
            qwprod_max = float(c2["limit_factor"]) * qwinj_max
    wc_max = float(c4["limit"]) if c4.get("enable", True) and c4.get("limit") is not None else None
    eps = float(constraints.get("eps", 1.0e-12))

    prepare_workdir(
        dataset_root=dataset_root,
        work_dir=work_dir,
        stage_inj_rates=stage_inj_rates,
        stage_prod_bhp=stage_prod_bhp,
        stage_tsteps=stage_tsteps,
        permeability_include=permeability_include,
        allow_schedule_truncation=allow_schedule_truncation,
    )

    cmd = ["flow", "Eclipse/Egg_Model_ECL.DATA", f"--output-dir={output_dir}"]
    enable_ecl_output = get_optional_bool(flow_cfg, "enable_ecl_output")
    if enable_ecl_output is not None:
        cmd.append(f"--enable-ecl-output={'true' if enable_ecl_output else 'false'}")
    threads_per_process = flow_cfg.get("threads_per_process")
    if threads_per_process is not None:
        cmd.append(f"--threads-per-process={int(threads_per_process)}")
    cmd.extend(get_optional_str_list(flow_cfg, "extra_args"))
    run_env = os.environ.copy()
    run_env.update(get_optional_env(flow_cfg, "env"))
    run_kwargs: dict[str, object] = {"check": True, "cwd": work_dir, "env": run_env}
    if quiet:
        run_kwargs["stdout"] = subprocess.DEVNULL
        run_kwargs["stderr"] = subprocess.STDOUT
    subprocess.run(cmd, **run_kwargs)

    out_dir = work_dir / output_dir
    result = evaluate_outputs(
        output_dir=out_dir,
        eps=eps,
        oil_price_usd_per_sm3=get_required_float(economics, "oil_price_usd_per_sm3"),
        wprod_cost_usd_per_sm3=get_required_float(economics, "wprod_cost_usd_per_sm3"),
        winj_cost_usd_per_sm3=get_required_float(economics, "winj_cost_usd_per_sm3"),
        discount_rate_annual=float(economics.get("discount_rate_annual", 0.0) or 0.0),
        qliq_max=qliq_max,
        qwprod_max=qwprod_max,
        qwinj_max=qwinj_max,
        wc_max=wc_max,
    )
    result.update(
        compute_breakthrough_constraints(
            output_dir=out_dir,
            eps=eps,
            c5_cfg=c5 if c5.get("enable", False) else None,
            c6_cfg=c6 if c6.get("enable", False) else None,
        )
    )
    result["summary_snapshot"] = load_summary_snapshot(output_dir=out_dir, eps=eps)

    if bool(get_optional_bool(plot_cfg, "enable")):
        save_path = run_plot(
            out_dir=out_dir,
            source=get_optional_str(plot_cfg, "source") or "prt",
            x_mode=get_optional_str(plot_cfg, "x") or "days",
            qliq=bool(get_optional_bool(plot_cfg, "qliq") or False),
            wc=bool(get_optional_bool(plot_cfg, "wc") or False),
            wc_max=wc_max,
            save_name=get_optional_str(plot_cfg, "save") or "rates_prt.png",
            eps=eps,
        )
        result["PLOT"] = str(save_path)

    if bool(get_optional_bool(plot_prod_wc_cfg, "enable")):
        script = Path(__file__).resolve().parents[1] / "cbo_flow" / "make_plots.py"
        mode = get_optional_str(plot_prod_wc_cfg, "mode") or "combined"
        x_mode = get_optional_str(plot_prod_wc_cfg, "x") or "dates"
        save_dir = out_dir / (get_optional_str(plot_prod_wc_cfg, "save_dir") or ".")
        save_name = get_optional_str(plot_prod_wc_cfg, "save") or "WC_PROD.png"
        wc_lines_raw = plot_prod_wc_cfg.get("wc_lines", [])
        if wc_lines_raw is not None and not isinstance(wc_lines_raw, list):
            raise ValueError("plot_prod_wc.wc_lines must be a list")
        wc_lines = ",".join(str(float(value)) for value in (wc_lines_raw or []))
        if mode == "combined":
            save_path = save_dir / save_name
            cmd2 = [
                sys.executable,
                str(script),
                "--output-dir",
                str(out_dir),
                "--field-source",
                "none",
                "--prod-wc",
                "--prod-wc-save",
                str(save_path),
                "--wells",
                "PROD1,PROD2,PROD3,PROD4",
                "--x",
                x_mode,
                "--eps",
                str(eps),
                "--no-merge",
            ]
            if wc_lines:
                cmd2.extend(["--wc-lines", wc_lines])
            subprocess.run(cmd2, check=True)
            result["PLOT_PROD_WC"] = str(save_path)
        else:
            cmd2 = [
                sys.executable,
                str(script),
                "--output-dir",
                str(out_dir),
                "--field-source",
                "none",
                "--per-well-wc",
                "--per-well-save-dir",
                str(save_dir),
                "--per-well-prefix",
                "WC",
                "--wells",
                "PROD1,PROD2,PROD3,PROD4",
                "--x",
                x_mode,
                "--eps",
                str(eps),
            ]
            if wc_lines:
                cmd2.extend(["--wc-lines", wc_lines])
            subprocess.run(cmd2, check=True)
            result["PLOT_PROD_WC_DIR"] = str(save_dir)

    c_ok, n_constraints = compute_constraint_status(result)
    result["C_ok"] = c_ok
    result["N_CONSTRAINTS"] = n_constraints
    result["FULL_HORIZON_TSTEP_BLOCKS"] = full_horizon_tstep_blocks
    result["RUN_TSTEP_BLOCKS"] = run_tstep_blocks
    result["NORMALIZED_SIM_COST"] = run_tstep_blocks / full_horizon_tstep_blocks
    result["RUN_DIR"] = str(work_dir)
    result["OUTPUT_DIR"] = str(out_dir)
    if cleanup_workdir and work_dir.exists():
        shutil.rmtree(work_dir)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description="Run one Egg constrained black-box evaluation")
    parser.add_argument("--config", type=Path, default=Path("cbo_flow/egg_config.yaml"))
    args = parser.parse_args()

    cfg = load_cfg(args.config)
    result = run_egg_evaluation(cfg)

    for key in [
        "FOPT_T_sm3",
        "FWPT_T_sm3",
        "FWIT_T_sm3",
        "NPV_USD",
        "OBJ",
        "FOPR_peak",
        "FWPR_peak",
        "FWIR_peak",
        "Qliq_peak",
        "WC_peak",
    ]:
        print(f"{key} = {fmt_num(float(result[key]))};")

    t_bt_keys = [f"t_bt_PROD{i}_years" for i in range(1, 5)]
    if all(key in result for key in t_bt_keys):
        values = " ".join(fmt_num(float(result[key])) for key in t_bt_keys)
        print(f"t_bt_years = [{values}];")

    for name, key in CONSTRAINT_SPECS:
        value = result.get(key)
        if value is None:
            continue
        val = float(value)
        print(f"{name} = {fmt_num(val)};")
    if int(result["N_CONSTRAINTS"]):
        print(f"N_CONSTRAINTS = {int(result['N_CONSTRAINTS'])};")
        print(f"C_ok = [{' '.join(str(value) for value in result['C_ok'])}];")

    if "PLOT" in result:
        print(f"PLOT = '{result['PLOT']}';")
    if "PLOT_PROD_WC" in result:
        print(f"PLOT_PROD_WC = '{result['PLOT_PROD_WC']}';")
    if "PLOT_PROD_WC_DIR" in result:
        print(f"PLOT_PROD_WC_DIR = '{result['PLOT_PROD_WC_DIR']}';")

    print(f"RUN_DIR = '{result['RUN_DIR']}';")
    print(f"OUTPUT_DIR = '{result['OUTPUT_DIR']}';")


if __name__ == "__main__":
    main()
