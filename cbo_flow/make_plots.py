#!/usr/bin/env python3
from __future__ import annotations

import argparse
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
import sys

import matplotlib.pyplot as plt


def detect_single(output_dir: Path, pattern: str) -> Path:
    matches = sorted(output_dir.glob(pattern))
    if len(matches) != 1:
        raise ValueError(f"Expected exactly 1 match for {pattern} in {output_dir}, found {len(matches)}")
    return matches[0]


def ensure_repo_on_path() -> None:
    repo_root = Path(__file__).resolve().parents[1]
    sys.path.insert(0, str(repo_root))


def parse_float_csv(text: str) -> list[float]:
    return [float(part.strip()) for part in text.split(",") if part.strip()]


def ensure_dir(path: Path) -> None:
    path.mkdir(parents=True, exist_ok=True)


def parse_prt_date(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    for fmt in (
        "%d %b %Y",
        "%d-%b-%Y",
        "%d %b %Y %H:%M:%S",
        "%d-%b-%Y %H:%M:%S",
        "%Y-%m-%d",
        "%Y-%m-%d %H:%M:%S",
    ):
        try:
            return datetime.strptime(raw.strip(), fmt)
        except ValueError:
            continue
    return None


def load_summary(output_dir: Path):
    from resdata.summary import Summary  # type: ignore[import-not-found]

    smspec = detect_single(output_dir, "*.SMSPEC")
    return Summary(str(smspec))


def get_vector(summary, key: str) -> list[float]:
    if not summary.has_key(key):
        raise KeyError(f"Missing summary key {key}")
    return [float(value) for value in summary.numpy_vector(key)]


@dataclass(frozen=True)
class Series:
    x_days: list[float]
    x_dates: list[datetime] | None
    fopr: list[float]
    fwpr: list[float]
    fwir: list[float]


def load_field_series_from_prt(output_dir: Path) -> Series:
    ensure_repo_on_path()
    from cbo_flow.prt import extract_field_series

    prt_path = detect_single(output_dir, "*.PRT")
    series = extract_field_series(prt_path)
    dates = [parse_prt_date(value) for value in series.dates]
    x_dates = dates if all(value is not None for value in dates) else None
    return Series(
        x_days=series.days,
        x_dates=x_dates,
        fopr=series.oil_rate,
        fwpr=series.water_prod_rate,
        fwir=series.water_inj_rate,
    )


def load_field_series_from_bin(output_dir: Path) -> Series:
    summary = load_summary(output_dir)
    years = get_vector(summary, "YEARS")
    x_days = [year * 365.25 for year in years]
    x_dates = list(summary.dates) if hasattr(summary, "dates") else None
    return Series(
        x_days=x_days,
        x_dates=x_dates,
        fopr=get_vector(summary, "FOPR"),
        fwpr=get_vector(summary, "FWPR"),
        fwir=get_vector(summary, "FWIR"),
    )


def _pick_x(series: Series, mode: str) -> tuple[list[float] | list[datetime], str]:
    if mode == "dates":
        if series.x_dates is None:
            raise ValueError("Date axis requested but dates are unavailable")
        return series.x_dates, "Date"
    return series.x_days, "Days"


def plot_field(
    *,
    output_dir: Path,
    source: str,
    x_mode: str,
    save_path: Path,
    qliq: bool,
    wc: bool,
    wc_max: float | None,
    eps: float,
) -> None:
    series = load_field_series_from_prt(output_dir) if source == "prt" else load_field_series_from_bin(output_dir)
    x, xlabel = _pick_x(series, x_mode)

    nrows = 2 if wc else 1
    fig, axes = plt.subplots(nrows, 1, figsize=(10, 4 + 2 * (nrows - 1)), sharex=True)
    if hasattr(axes, "plot"):
        axes = [axes]
    else:
        axes = list(axes)
    ax0 = axes[0]
    ax0.plot(x, series.fopr, label="FOPR")
    ax0.plot(x, series.fwpr, label="FWPR")
    ax0.plot(x, series.fwir, label="FWIR")
    if qliq:
        ax0.plot(x, [qo + qw for qo, qw in zip(series.fopr, series.fwpr)], label="QLIQ")
    ax0.set_ylabel("SM3/DAY")
    ax0.legend()
    ax0.grid(True, alpha=0.3)

    if wc:
        ax1 = axes[1]
        wc_vals = [qw / (qo + qw + eps) for qo, qw in zip(series.fopr, series.fwpr)]
        ax1.plot(x, wc_vals, label="WC")
        if wc_max is not None:
            ax1.axhline(wc_max, linestyle="--", color="red", label=f"WCmax={wc_max:g}")
        ax1.set_ylabel("Fraction")
        ax1.legend()
        ax1.grid(True, alpha=0.3)
        ax1.set_xlabel(xlabel)
    else:
        ax0.set_xlabel(xlabel)

    fig.tight_layout()
    ensure_dir(save_path.parent)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_prod_wc(
    *,
    output_dir: Path,
    wells: list[str],
    x_mode: str,
    save_path: Path,
    eps: float,
    wc_lines: list[float],
) -> None:
    summary = load_summary(output_dir)
    years = get_vector(summary, "YEARS")
    x = list(summary.dates) if x_mode == "dates" and hasattr(summary, "dates") else [year * 365.25 for year in years]
    xlabel = "Date" if x_mode == "dates" and hasattr(summary, "dates") else "Days"

    fig, ax = plt.subplots(figsize=(10, 5))
    for well in wells:
        wopr = get_vector(summary, f"WOPR:{well}")
        wwpr = get_vector(summary, f"WWPR:{well}")
        wc = [w / (o + w + eps) for o, w in zip(wopr, wwpr)]
        ax.plot(x, wc, label=well)
    for value in wc_lines:
        ax.axhline(value, linestyle="--", color="gray", linewidth=1)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("Water cut")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    ensure_dir(save_path.parent)
    fig.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def plot_prod_wc_per_well(
    *,
    output_dir: Path,
    wells: list[str],
    x_mode: str,
    save_dir: Path,
    prefix: str,
    eps: float,
    wc_lines: list[float],
) -> None:
    ensure_dir(save_dir)
    for well in wells:
        plot_prod_wc(
            output_dir=output_dir,
            wells=[well],
            x_mode=x_mode,
            save_path=save_dir / f"{prefix}_{well}.png",
            eps=eps,
            wc_lines=wc_lines,
        )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--field-source", choices=["prt", "bin", "none"], default="prt")
    parser.add_argument("--x", choices=["days", "dates"], default="days")
    parser.add_argument("--field-save", type=Path)
    parser.add_argument("--eps", type=float, default=1e-12)
    parser.add_argument("--qliq", action="store_true")
    parser.add_argument("--wc", action="store_true")
    parser.add_argument("--wc-max", type=float)
    parser.add_argument("--prod-wc", action="store_true")
    parser.add_argument("--prod-wc-save", type=Path)
    parser.add_argument("--per-well-wc", action="store_true")
    parser.add_argument("--per-well-save-dir", type=Path)
    parser.add_argument("--per-well-prefix", default="WC")
    parser.add_argument("--wells", default="PROD1,PROD2,PROD3,PROD4")
    parser.add_argument("--wc-lines", default="")
    parser.add_argument("--no-merge", action="store_true")
    args = parser.parse_args()

    wells = [well.strip() for well in args.wells.split(",") if well.strip()]
    wc_lines = parse_float_csv(args.wc_lines)

    if args.field_source != "none":
        if args.field_save is None:
            raise ValueError("--field-save is required when --field-source is not none")
        plot_field(
            output_dir=args.output_dir,
            source=args.field_source,
            x_mode=args.x,
            save_path=args.field_save,
            qliq=args.qliq,
            wc=args.wc,
            wc_max=args.wc_max,
            eps=args.eps,
        )

    if args.prod_wc:
        if args.prod_wc_save is None:
            raise ValueError("--prod-wc-save is required with --prod-wc")
        plot_prod_wc(
            output_dir=args.output_dir,
            wells=wells,
            x_mode=args.x,
            save_path=args.prod_wc_save,
            eps=args.eps,
            wc_lines=wc_lines,
        )

    if args.per_well_wc:
        if args.per_well_save_dir is None:
            raise ValueError("--per-well-save-dir is required with --per-well-wc")
        plot_prod_wc_per_well(
            output_dir=args.output_dir,
            wells=wells,
            x_mode=args.x,
            save_dir=args.per_well_save_dir,
            prefix=args.per_well_prefix,
            eps=args.eps,
            wc_lines=wc_lines,
        )


if __name__ == "__main__":
    main()
