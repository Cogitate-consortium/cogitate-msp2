#!/usr/bin/env python3
"""
One-sample tests of gPPI EVC ROI means vs 0.

Default input is the SPM/PPPI table
derivatives/spm_gppi/{analysis}/gppi_{analysis}_evc_roi_means_con_{filter}.csv
from average_gppi_in_evc.py. FFA_con is face minus object and LOC_con is
object minus face. The older FSL z-stat table is still accepted when passed
with --csv, or when that file is the one present under --out-dir.

Tests FFA, LOC, and the per-subject mean of the two seeds. Prints and writes
a text report.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from scipy import stats as sp
except ImportError:
    print("ERROR: scipy is required (module load cogitate_fmri)", file=sys.stderr)
    raise SystemExit(1)


CON_COLUMNS = ("FFA_con", "LOC_con")
ZSTAT_COLUMNS = ("FFA_zstat", "LOC_zstat")


def _columns(path: Path) -> tuple[str, str, str]:
    with path.open(newline="", encoding="utf-8") as fh:
        names = set(csv.DictReader(fh, delimiter=";").fieldnames or [])
    if {"sub_code", *CON_COLUMNS}.issubset(names):
        return "con", *CON_COLUMNS
    if {"sub_code", *ZSTAT_COLUMNS}.issubset(names):
        return "zstat", *ZSTAT_COLUMNS
    raise ValueError(
        f"expected columns sub_code;FFA_con;LOC_con or "
        f"sub_code;FFA_zstat;LOC_zstat in {path} (got {sorted(names)})"
    )


def _load_table(path: Path) -> tuple[str, str, str, list[str], np.ndarray, np.ndarray]:
    kind, ffa_col, loc_col = _columns(path)
    codes: list[str] = []
    ffa: list[float] = []
    loc: list[float] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        for row in reader:
            values = (float(row[ffa_col]), float(row[loc_col]))
            if not all(math.isfinite(value) for value in values):
                raise ValueError(f"nonfinite EVC mean for {row['sub_code']} in {path}")
            codes.append(str(row["sub_code"]))
            ffa.append(values[0])
            loc.append(values[1])
    if len(codes) < 2:
        raise ValueError(f"need at least 2 rows in {path} (got {len(codes)})")
    return kind, ffa_col, loc_col, codes, np.asarray(ffa, dtype=np.float64), np.asarray(loc, dtype=np.float64)


def _resolve_csv(analysis: str, filter_col: str, bids_root: str, out_dir: str, csv_arg: str) -> Path:
    if csv_arg:
        return Path(csv_arg)
    if not bids_root:
        raise ValueError("--bids-root or --csv is required")
    bids = Path(bids_root)
    new_csv = (bids / "derivatives" / "spm_gppi" / analysis
               / f"gppi_{analysis}_evc_roi_means_con_{filter_col}.csv")
    legacy_dir = Path(out_dir) if out_dir else bids / "derivatives" / "gppi"
    legacy_csv = legacy_dir / f"gppi_{analysis}_evc_roi_means_zstat_{filter_col}.csv"
    # The FSL wrapper passes derivatives/gppi and still expects that table.
    if (out_dir and legacy_csv.is_file()
            and Path(out_dir).resolve() == (bids / "derivatives" / "gppi").resolve()):
        return legacy_csv
    if new_csv.is_file():
        return new_csv
    if legacy_csv.is_file():
        return legacy_csv
    raise FileNotFoundError(new_csv)


def _describe(x: np.ndarray) -> dict[str, float | int]:
    n = int(x.size)
    mean = float(x.mean())
    sd = float(x.std(ddof=1))
    se = sd / math.sqrt(n)
    return {
        "n": n,
        "mean": mean,
        "sd": sd,
        "se": se,
        "median": float(np.median(x)),
        "min": float(x.min()),
        "max": float(x.max()),
        "n_pos": int(np.sum(x > 0)),
        "n_neg": int(np.sum(x < 0)),
        "n_zero": int(np.sum(x == 0)),
    }


def _stat_p(result) -> tuple[float, float]:
    """Accept SciPy Result objects and (stat, p) tuples."""
    if hasattr(result, "statistic"):
        return float(result.statistic), float(result.pvalue)
    return float(result[0]), float(result[1])


def _onesample(x: np.ndarray) -> dict[str, float | str]:
    n = int(x.size)
    df = n - 1
    desc = _describe(x)
    t, p = _stat_p(sp.ttest_1samp(x, 0.0))
    d = float(desc["mean"]) / float(desc["sd"]) if float(desc["sd"]) else float("nan")
    tcrit = float(sp.t.ppf(0.975, df))
    se = float(desc["se"])
    mean = float(desc["mean"])
    ci_lo = mean - tcrit * se
    ci_hi = mean + tcrit * se
    try:
        try:
            w, wp = _stat_p(sp.wilcoxon(x, alternative="two-sided", zero_method="wilcox"))
        except TypeError:
            w, wp = _stat_p(sp.wilcoxon(x, zero_method="wilcox"))
    except ValueError:
        w, wp = float("nan"), float("nan")
    sh, shp = _stat_p(sp.shapiro(x))
    out: dict[str, float | str] = {
        **desc,
        "df": df,
        "t": t,
        "p": p,
        "cohen_d": d,
        "ci95_lo": ci_lo,
        "ci95_hi": ci_hi,
        "wilcoxon_w": w,
        "wilcoxon_p": wp,
        "shapiro_w": sh,
        "shapiro_p": shp,
        "bf10": "",
        "bf01": "",
    }
    try:
        import pingouin as pg

        bf10 = float(pg.bayesfactor_ttest(t, nx=n, paired=False, r=0.707))
        out["bf10"] = bf10
        out["bf01"] = (1.0 / bf10) if bf10 else float("inf")
    except Exception:
        out["bf10"] = "NA (pingouin not available)"
        out["bf01"] = "NA"
    return out


def _fmt(v: float | str, digits: int = 6) -> str:
    if isinstance(v, str):
        return v
    if not math.isfinite(v):
        return "NA"
    return f"{v:.{digits}g}"


def _block(name: str, s: dict[str, float | str]) -> list[str]:
    lines = [
        f"## {name} vs 0",
        (
            f"n={s['n']}  mean={_fmt(s['mean'])}  sd={_fmt(s['sd'])}  "
            f"se={_fmt(s['se'])}  median={_fmt(s['median'])}"
        ),
        f"min={_fmt(s['min'])}  max={_fmt(s['max'])}  "
        f"n_pos={s['n_pos']}  n_neg={s['n_neg']}  n_zero={s['n_zero']}",
        (
            f"t({int(s['df'])})={_fmt(s['t'], 4)}  p={_fmt(s['p'])}  "
            f"Cohen_d={_fmt(s['cohen_d'], 4)}  "
            f"95%CI=[{_fmt(s['ci95_lo'], 4)}, {_fmt(s['ci95_hi'], 4)}]"
        ),
        f"Wilcoxon W={_fmt(s['wilcoxon_w'], 4)}  p={_fmt(s['wilcoxon_p'])}",
        f"Shapiro-Wilk W={_fmt(s['shapiro_w'], 4)}  p={_fmt(s['shapiro_p'])}",
        f"JZS BF10={s['bf10'] if isinstance(s['bf10'], str) else _fmt(s['bf10'])}  "
        f"BF01={s['bf01'] if isinstance(s['bf01'], str) else _fmt(s['bf01'])}  (r=0.707)",
        "",
    ]
    return lines


def main() -> int:
    p = argparse.ArgumentParser(
        description="One-sample tests of EVC ROI mean gPPI values vs 0"
    )
    p.add_argument("--analysis", required=True, help="AT-seen-go | AT-seen-no-go | dAT-seen")
    p.add_argument("--csv", default="", help="contrast or z-stat table")
    p.add_argument("--out-dir", default=os.environ.get("GPPI_EVC_OUT_DIR", ""))
    p.add_argument("--bids-root", default=os.environ.get("BIDS_ROOT", ""))
    p.add_argument(
        "--filter-col",
        default=os.environ.get("FILTER_COL", "SYNCHRONY_min_seen"),
    )
    args = p.parse_args()

    analysis = args.analysis.strip()
    filter_col = args.filter_col.strip() or "SYNCHRONY_min_seen"
    try:
        csv_path = _resolve_csv(analysis, filter_col, args.bids_root, args.out_dir, args.csv)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1
    except FileNotFoundError as exc:
        print(f"ERROR: EVC table not found: {exc}", file=sys.stderr)
        print("  run python3 gPPI_code/average_gppi_in_evc.py first", file=sys.stderr)
        return 1

    if not csv_path.is_file():
        print(f"ERROR: EVC table not found: {csv_path}", file=sys.stderr)
        print("  run python3 gPPI_code/average_gppi_in_evc.py first", file=sys.stderr)
        return 1

    out_dir = Path(args.out_dir) if args.out_dir else csv_path.parent
    try:
        kind, ffa_col, loc_col, codes, ffa, loc = _load_table(csv_path)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    n = len(codes)
    both = 0.5 * (ffa + loc)
    ffa_s = _onesample(ffa)
    loc_s = _onesample(loc)
    both_s = _onesample(both)

    stamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    if kind == "con":
        title = "# gPPI EVC ROI mean contrast tests (SPM/PPPI face-object maps inside subject EVC mask)"
        note = "# FFA_con=face minus object; LOC_con=object minus face"
    else:
        title = "# gPPI EVC ROI mean z-stat tests (2nd-level cope4 inside subject EVC mask)"
        note = "# FFA_zstat and LOC_zstat are preferred minus nonpreferred"
    lines = [
        title,
        note,
        f"# date={stamp}",
        f"# analysis={analysis}",
        f"# filter={filter_col}",
        f"# csv={csv_path}",
        f"# n={n}",
        f"# tests=one-sample t and Wilcoxon vs 0 on FFA, LOC, and (FFA+LOC)/2",
        "",
    ]
    lines.extend(_block(ffa_col, ffa_s))
    lines.extend(_block(loc_col, loc_s))
    lines.extend(_block(f"({ffa_col} + {loc_col}) / 2", both_s))

    report = "\n".join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / f"gppi_{analysis}_evc_roi_{kind}_stats_{filter_col}.txt"
    txt_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f">> wrote {txt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
