from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
from typing import Iterable


@dataclass(frozen=True)
class ReportStep:
    day: float
    date: str | None
    prod: dict[str, str]
    inj: dict[str, str]
    cum: dict[str, str]


@dataclass(frozen=True)
class FieldSeries:
    days: list[float]
    dates: list[str | None]
    oil_rate: list[float]
    water_prod_rate: list[float]
    water_inj_rate: list[float]
    cum_oil: float
    cum_water_prod: float
    cum_water_inj: float


_REPORT_STEP_RE = re.compile(
    r"^Report step\s+\d+/\d+\s+at day\s+(?P<day>[0-9]+(?:\.[0-9]+)?)\b.*date\s*=\s*(?P<date>.+?)\s*$"
)
_WELLS_AT_RE = re.compile(r"^\s*WELLS\s+AT\s+(?P<day>[0-9]+(?:\.[0-9]+)?)\s+DAYS\b")
_WELLS_REPORT_LINE_RE = re.compile(r"^\s*REPORT\s+\d+\s+(?P<date>.+?)\s+\*")


def split_cells(line: str) -> list[str]:
    parts = line.rstrip("\n").split(":")
    if len(parts) < 3:
        return []
    return [cell.strip() for cell in parts[1:-1]]


def merge_headers(header_lines: list[str]) -> list[str]:
    rows = [split_cells(h) for h in header_lines]
    if not rows or any(not row for row in rows):
        raise ValueError("Failed to parse PRT table header")
    ncols = min(len(row) for row in rows)
    merged: list[str] = []
    for col_idx in range(ncols):
        parts = [rows[row_idx][col_idx] for row_idx in range(len(rows))]
        merged.append(" ".join(p for p in parts if p))
    return merged


def parse_table(lines: Iterable[str]) -> tuple[dict[str, dict[str, str]], list[str]]:
    iterator = iter(lines)
    header_lines = [next(iterator), next(iterator), next(iterator)]
    columns = merge_headers(header_lines)

    rows: dict[str, dict[str, str]] = {}
    remainder: list[str] = []
    for line in iterator:
        if line.startswith(" :--------") or line.startswith(":--------"):
            remainder.extend(iterator)
            break
        if not line.startswith(":"):
            remainder.append(line)
            continue
        cells = split_cells(line)
        if not cells:
            continue
        row_name = cells[0]
        row_map: dict[str, str] = {}
        for idx in range(min(len(columns), len(cells))):
            row_map[columns[idx]] = cells[idx]
        rows[row_name] = row_map
    return rows, remainder


def _find_value(row: dict[str, str], must_have: list[str]) -> float:
    tokens = [tok.upper() for tok in must_have]
    for key, value in row.items():
        upper = key.upper()
        if all(tok in upper for tok in tokens):
            return float(value.strip())
    raise KeyError(f"Missing PRT column containing {must_have!r}")


def parse_prt_report_steps(prt_path: str | Path) -> list[ReportStep]:
    prt_path = Path(prt_path)
    lines = prt_path.read_text(errors="replace").splitlines(keepends=True)

    steps: list[ReportStep] = []
    pending: dict[str, dict[str, str]] = {}
    current_day: float | None = None
    current_date: str | None = None

    def flush() -> None:
        nonlocal pending
        if current_day is None:
            return
        if not pending:
            return
        steps.append(
            ReportStep(
                day=current_day,
                date=current_date,
                prod=dict(pending.get("prod", {})),
                inj=dict(pending.get("inj", {})),
                cum=dict(pending.get("cum", {})),
            )
        )
        pending = {}

    i = 0
    while i < len(lines):
        line = lines[i]

        match = _REPORT_STEP_RE.match(line.strip("\n"))
        if match:
            flush()
            current_day = float(match.group("day"))
            current_date = match.group("date").strip() if match.group("date") else None
            i += 1
            continue

        match = _WELLS_AT_RE.match(line)
        if match:
            flush()
            current_day = float(match.group("day"))
            current_date = None
            if i + 1 < len(lines):
                match2 = _WELLS_REPORT_LINE_RE.match(lines[i + 1])
                if match2:
                    current_date = match2.group("date").strip()
                    i += 2
                    continue
            i += 1
            continue

        if "PRODUCTION REPORT" in line:
            i += 1
            while i < len(lines) and " :  WELL  :" not in lines[i]:
                i += 1
            rows, remainder = parse_table(lines[i:])
            pending["prod"] = rows.get("FIELD", {})
            i = len(lines) - len(remainder)
            continue

        if "INJECTION REPORT" in line:
            i += 1
            while i < len(lines) and " :  WELL  :" not in lines[i]:
                i += 1
            rows, remainder = parse_table(lines[i:])
            pending["inj"] = rows.get("FIELD", {})
            i = len(lines) - len(remainder)
            continue

        if "CUMULATIVE PRODUCTION/INJECTION TOTALS" in line:
            i += 1
            while i < len(lines) and " :  WELL  :" not in lines[i]:
                i += 1
            rows, remainder = parse_table(lines[i:])
            pending["cum"] = rows.get("FIELD", {})
            i = len(lines) - len(remainder)
            continue

        i += 1

    flush()
    return steps


def extract_field_series(prt_path: str | Path) -> FieldSeries:
    steps = parse_prt_report_steps(prt_path)
    if not steps:
        raise ValueError(f"No report steps parsed from {prt_path}")

    days = [step.day for step in steps]
    dates = [step.date for step in steps]
    oil_rate = [_find_value(step.prod, ["OIL", "RATE"]) for step in steps]
    water_prod_rate = [_find_value(step.prod, ["WATER", "RATE"]) for step in steps]
    water_inj_rate = [_find_value(step.inj, ["WATER", "RATE"]) for step in steps]

    last_cum = next((step.cum for step in reversed(steps) if step.cum), None)
    if last_cum is None:
        raise ValueError(f"No cumulative totals table found in {prt_path}")

    return FieldSeries(
        days=days,
        dates=dates,
        oil_rate=oil_rate,
        water_prod_rate=water_prod_rate,
        water_inj_rate=water_inj_rate,
        cum_oil=_find_value(last_cum, ["OIL", "PROD"]),
        cum_water_prod=_find_value(last_cum, ["WATER", "PROD"]),
        cum_water_inj=_find_value(last_cum, ["WATER", "INJ"]),
    )
