#!/usr/bin/env python3
"""
One-sample tests of 2nd-level gPPI EVC ROI mean z-stats vs 0.

Reads derivatives/gppi/gppi_{analysis}_evc_roi_means_zstat_{filter}.csv
(from 11 / run_average_gppi_in_evc.sh). Prints and writes a text report.
"""

from __future__ import annotations

import argparse
import csv
import math
import os
from datetime import datetime, timezone
from pathlib import Path

import numpy as np

try:
    from scipy import stats as sp
except ImportError:
    print("ERROR: scipy is required (module load cogitate_fmri)", file=sys.stderr)
    raise SystemExit(1)


def _load_zstat(path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    codes: list[str] = []
    ffa: list[float] = []
    loc: list[float] = []
    with path.open(newline="", encoding="utf-8") as fh:
        reader = csv.DictReader(fh, delimiter=";")
        needed = {"sub_code", "FFA_zstat", "LOC_zstat"}
        got = set(reader.fieldnames or [])
        if not needed.issubset(got):
            raise ValueError(f"expected columns sub_code;FFA_zstat;LOC_zstat in {path} (got {sorted(got)})")
        for row in reader:
            codes.append(str(row["sub_code"]))
            ffa.append(float(row["FFA_zstat"]))
            loc.append(float(row["LOC_zstat"]))
    if len(codes) < 2:
        raise ValueError(f"need at least 2 rows in {path} (got {len(codes)})")
    return codes, np.asarray(ffa, dtype=np.float64), np.asarray(loc, dtype=np.float64)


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
    """SciPy Result objects and old (stat, p) tuples."""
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
        description="One-sample tests of EVC ROI mean gPPI z-stats vs 0"
    )
    p.add_argument("--analysis", required=True, help="AT-seen-go | AT-seen-no-go | dAT-seen")
    p.add_argument("--csv", default="", help="zstat table (default: derivatives/gppi/...)")
    p.add_argument("--out-dir", default=os.environ.get("GPPI_EVC_OUT_DIR", ""))
    p.add_argument("--bids-root", default=os.environ.get("BIDS_ROOT", ""))
    p.add_argument(
        "--filter-col",
        default=os.environ.get("FILTER_COL", "SYNCHRONY_min_seen"),
    )
    args = p.parse_args()

    analysis = args.analysis.strip()
    filter_col = args.filter_col.strip() or "SYNCHRONY_min_seen"
    if args.csv:
        csv_path = Path(args.csv)
        out_dir = Path(args.out_dir) if args.out_dir else csv_path.parent
    else:
        if not args.bids_root:
            print("ERROR: --bids-root or --csv is required", file=sys.stderr)
            return 1
        out_dir = (
            Path(args.out_dir)
            if args.out_dir
            else Path(args.bids_root) / "derivatives" / "gppi"
        )
        csv_path = out_dir / f"gppi_{analysis}_evc_roi_means_zstat_{filter_col}.csv"

    if not csv_path.is_file():
        print(f"ERROR: zstat table not found: {csv_path}", file=sys.stderr)
        print("  run bash 11_average_gppi_in_evc.sh (or run_average_gppi_in_evc.sh) first", file=sys.stderr)
        return 1

    codes, ffa, loc = _load_zstat(csv_path)
    n = len(codes)
    ffa_s = _onesample(ffa)
    loc_s = _onesample(loc)

    diff = ffa - loc
    t_rel, p_rel = _stat_p(sp.ttest_rel(ffa, loc))
    dz = float(diff.mean() / diff.std(ddof=1)) if diff.std(ddof=1) else float("nan")
    r_p, p_pear = _stat_p(sp.pearsonr(ffa, loc))
    r_s, p_spear = _stat_p(sp.spearmanr(ffa, loc))

    stamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    lines = [
        "# gPPI EVC ROI mean z-stat tests (2nd-level cope4 inside subject EVC mask)",
        f"# date={stamp}",
        f"# analysis={analysis}",
        f"# filter={filter_col}",
        f"# csv={csv_path}",
        f"# n={n}",
        f"# tests=one-sample t and Wilcoxon vs 0; paired FFA vs LOC",
        "",
    ]
    lines.extend(_block("FFA_zstat", ffa_s))
    lines.extend(_block("LOC_zstat", loc_s))
    lines.extend(
        [
            "## FFA vs LOC (paired)",
            f"mean_diff={_fmt(float(diff.mean()))}  sd_diff={_fmt(float(diff.std(ddof=1)))}",
            (
                f"t({n - 1})={_fmt(t_rel, 4)}  "
                f"p={_fmt(p_rel)}  Cohen_dz={_fmt(dz, 4)}"
            ),
            f"Pearson r={_fmt(r_p, 4)}  p={_fmt(p_pear)}",
            f"Spearman rho={_fmt(r_s, 4)}  p={_fmt(p_spear)}",
            "",
        ]
    )

    report = "\n".join(lines)
    out_dir.mkdir(parents=True, exist_ok=True)
    txt_path = out_dir / f"gppi_{analysis}_evc_roi_zstat_stats_{filter_col}.txt"
    txt_path.write_text(report + "\n", encoding="utf-8")
    print(report)
    print(f">> wrote {txt_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
