#!/usr/bin/env python3
"""
ROI tables of cluster-corrected 3rd-level gPPI voxels (frequentist FEAT).

For each seed (FFA, LOC) and each one-sided group contrast:
  thresh_zstat1 = positive group mean (pref > nonpref)
  thresh_zstat2 = negative group mean (nonpref > pref)

Counts nonzero voxels inside each roi_definitions ROI (GRF: forming z ≥ 3.1,
cluster p < 0.05). Also writes GNW / IIT subset tables with a combined-union row.

Needs 10_run_PPI_3rd_level.sh (not 12/13). Override paths with $BIDS_ROOT / $MASKS_PATH.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import nibabel as nib
import numpy as np
import pandas as pd

CODE_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR.parents[1]))  # fMRI/ for demo_paths

from demo_paths import BIDS_ROOT as _DP_BIDS  # noqa: E402
from roi_definitions import GNW_roi_list, IIT_roi_list, roi_list  # noqa: E402

DEFAULT_BIDS_ROOT = Path(os.environ.get("BIDS_ROOT", str(_DP_BIDS)))
BIDS_ROOT = Path(os.environ.get("BIDS_ROOT", str(DEFAULT_BIDS_ROOT)))

ANALYSIS_NAME = "AT-seen-no-go"
FSLFEAT_GROUP = BIDS_ROOT / "derivatives" / "fslFeat" / "gPPI_AT-seen-no-go" / "group"
FFA_GFEAT_GLOB = "N*_ses-V2_task-Replay_analysis-3rdGLM_PPI_FFA-MNI152NLin2009cAsym_desc-cope4.gfeat"
LOC_GFEAT_GLOB = "N*_ses-V2_task-Replay_analysis-3rdGLM_PPI_LOC-MNI152NLin2009cAsym_desc-cope4.gfeat"
MASK_REL = "cope1.feat/mask.nii.gz"

# (map_name, preferred path, fallback cluster index map, tail label)
THRESH_MAPS = (
    (
        "thresh_zstat1",
        "cope1.feat/thresh_zstat1.nii.gz",
        "cope1.feat/cluster_mask_zstat1.nii.gz",
        "positive",
    ),
    (
        "thresh_zstat2",
        "cope1.feat/thresh_zstat2.nii.gz",
        "cope1.feat/cluster_mask_zstat2.nii.gz",
        "negative",
    ),
)

MASKS_PATH = Path(
    os.environ.get(
        "MASKS_PATH",
        str(BIDS_ROOT / "derivatives" / "masks" / "ICBM2009c_asym_nlin"),
    )
)
masks_path = MASKS_PATH
OUT_DIR = BIDS_ROOT / "derivatives" / "gppi" / ANALYSIS_NAME

FLOAT_FMT = "%.2f"
TABLE_COLS = ["roi", "n_sig", "n_voxels", "pct_sig"]
THEORY_ROIS = {
    "GNW": GNW_roi_list,
    "IIT": IIT_roi_list,
}


def find_mask(roi: str) -> Path | None:
    preferred = sorted(masks_path.glob(f"*bh_{roi}_space-*.nii.gz"))
    if preferred:
        return preferred[0]
    matches = []
    for p in masks_path.glob("*.nii.gz"):
        stem = p.name
        if f"_{roi}_" in stem or stem.startswith(f"{roi}_") or f"_{roi}." in stem:
            matches.append(p)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        bh = [m for m in matches if "_bh_" in m.name]
        return sorted(bh or matches)[0]
    return None


def load_volume(path: Path) -> np.ndarray:
    return np.asanyarray(nib.load(str(path)).get_fdata(), dtype=np.float64)


def resolve_gfeat(group_dir: Path, pattern: str, label: str) -> Path | None:
    matches = sorted(p for p in group_dir.glob(pattern) if p.is_dir())
    if not matches:
        print(f"[{label}] SKIP — no directory matching {group_dir / pattern}")
        return None
    if len(matches) > 1:
        raise FileExistsError(
            f"[{label}] ambiguous gfeat ({len(matches)} matches for {pattern}): "
            + ", ".join(str(m) for m in matches)
        )
    return matches[0]


def resolve_thresh(gfeat: Path, preferred: str, fallback: str) -> Path | None:
    for rel in (preferred, fallback):
        p = gfeat / rel
        if p.is_file():
            return p
    return None


def sig_mask(data: np.ndarray) -> np.ndarray:
    return np.isfinite(data) & (data != 0)


def roi_sig_stats(sig: np.ndarray, mask_data: np.ndarray) -> dict:
    roi = mask_data != 0
    n = int(np.sum(roi))
    if n == 0:
        return {"n_voxels": 0, "n_sig": 0, "pct_sig": np.nan}
    n_sig = int(np.sum(roi & sig))
    return {
        "n_voxels": n,
        "n_sig": n_sig,
        "pct_sig": round(100.0 * n_sig / n, 2),
    }


def combine_theory_mask(members: list[str], ref_shape: tuple[int, ...]) -> np.ndarray:
    combined = np.zeros(ref_shape, dtype=bool)
    n_loaded = 0
    for roi in members:
        mask_file = find_mask(roi)
        if mask_file is None:
            print(f"  ! mask not found for theory ROI: {roi}")
            continue
        mask_data = load_volume(mask_file)
        if mask_data.shape != ref_shape:
            raise ValueError(
                f"Shape mismatch for {roi}: expected {ref_shape}, got {mask_data.shape}"
            )
        combined |= mask_data != 0
        n_loaded += 1
    if n_loaded == 0:
        return np.zeros(ref_shape, dtype=np.float64)
    return combined.astype(np.float64)


def theory_combined_row(
    theory: str, members: list[str], sig: np.ndarray
) -> dict:
    combined_mask = combine_theory_mask(members, sig.shape)
    stats = roi_sig_stats(sig, combined_mask)
    return {
        "roi": theory,
        "n_sig": stats["n_sig"],
        "n_voxels": stats["n_voxels"],
        "pct_sig": stats["pct_sig"],
    }


def empty_roi_row(roi: str) -> dict:
    return {
        "roi": roi,
        "n_sig": 0,
        "n_voxels": 0,
        "pct_sig": np.nan,
        "mask_file": "",
    }


def save_theory_tables(seed: str, map_name: str, df: pd.DataFrame, sig: np.ndarray) -> None:
    print(f"\n  Combined theory ROI stats ({seed} / {map_name}):")
    for theory, members in THEORY_ROIS.items():
        sub = df[df["roi"].isin(members)].copy()
        order = {roi: i for i, roi in enumerate(members)}
        sub["_order"] = sub["roi"].map(order)
        sub = sub.sort_values("_order").drop(columns="_order")

        combined = theory_combined_row(theory, members, sig)
        theory_table = pd.concat(
            [sub[TABLE_COLS], pd.DataFrame([combined])[TABLE_COLS]],
            ignore_index=True,
        )

        if np.isfinite(combined["pct_sig"]):
            print(
                f"    {theory} (all ROIs combined): "
                f"n_sig={combined['n_sig']}/{combined['n_voxels']} "
                f"({combined['pct_sig']:.2f}%)"
            )
        else:
            print(f"    {theory} (all ROIs combined): no valid voxels")

        out_csv = OUT_DIR / f"{seed}_{map_name}_{theory}_roi_summary.csv"
        theory_table.to_csv(out_csv, index=False, float_format=FLOAT_FMT)
        print(f"  wrote {out_csv}")


def print_theory_ranges(seed: str, map_name: str, df: pd.DataFrame) -> None:
    print(f"\n  Theory ROI summaries across constituent ROIs ({seed} / {map_name}):")
    for theory, members in THEORY_ROIS.items():
        sub = df[df["roi"].isin(members)].copy()
        sub = sub[np.isfinite(sub["pct_sig"])]
        if sub.empty:
            print(f"    {theory}: no valid ROI rows")
            continue
        n_hit = int((sub["n_sig"] > 0).sum())
        print(
            f"    {theory} (n={len(sub)} ROIs): "
            f"{n_hit} with ≥1 significant voxel; "
            f"n_sig in [{int(sub['n_sig'].min())}, {int(sub['n_sig'].max())}]; "
            f"% sig in [{float(sub['pct_sig'].min()):.2f}, {float(sub['pct_sig'].max()):.2f}]"
        )


def summarize_map(
    seed: str,
    gfeat: Path,
    map_name: str,
    preferred: str,
    fallback: str,
    tail: str,
) -> None:
    thresh_path = resolve_thresh(gfeat, preferred, fallback)
    if thresh_path is None:
        print(
            f"[{seed}] SKIP — no {map_name} under {gfeat} "
            f"(tried {preferred}, {fallback})"
        )
        return

    print(f"\n=== {seed} / {map_name} ({tail}) ===")
    print(f"  map={thresh_path}")
    data = load_volume(thresh_path)
    sig = sig_mask(data)
    n_sig_vol = int(np.sum(sig))
    print(f"  significant voxels in volume={n_sig_vol}")

    mask_file = gfeat / MASK_REL
    if mask_file.is_file():
        feat_mask = load_volume(mask_file)
        if feat_mask.shape != data.shape:
            print(
                f"  WARN: analysis mask shape {feat_mask.shape} != {data.shape}; "
                "skipping analysis_mask row"
            )
            feat_mask = None
    else:
        feat_mask = None

    rows = []
    if feat_mask is not None:
        stats = roi_sig_stats(sig, feat_mask)
        print(
            f"  analysis mask: n_sig={stats['n_sig']}/{stats['n_voxels']} "
            f"({stats['pct_sig'] if np.isfinite(stats['pct_sig']) else 'NA'}%)"
        )
        rows.append(
            {
                "roi": "analysis_mask",
                "n_sig": stats["n_sig"],
                "n_voxels": stats["n_voxels"],
                "pct_sig": stats["pct_sig"],
                "mask_file": mask_file.name,
            }
        )

    for roi in roi_list:
        roi_mask_file = find_mask(roi)
        if roi_mask_file is None:
            print(f"  ! mask not found for ROI: {roi}")
            rows.append(empty_roi_row(roi))
            continue
        mask_data = load_volume(roi_mask_file)
        if mask_data.shape != data.shape:
            raise ValueError(
                f"Shape mismatch for {roi}: thresh {data.shape} vs mask {mask_data.shape} "
                f"({roi_mask_file})"
            )
        stats = roi_sig_stats(sig, mask_data)
        rows.append(
            {
                "roi": roi,
                "n_sig": stats["n_sig"],
                "n_voxels": stats["n_voxels"],
                "pct_sig": stats["pct_sig"],
                "mask_file": roi_mask_file.name,
            }
        )

    df = pd.DataFrame(rows)
    table = df[TABLE_COLS].copy()
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out_csv = OUT_DIR / f"{seed}_{map_name}_roi_summary.csv"
    table.to_csv(out_csv, index=False, float_format=FLOAT_FMT)
    print(f"  wrote {out_csv}")

    roi_df = df[df["roi"] != "analysis_mask"].copy()
    save_theory_tables(seed, map_name, roi_df, sig)
    print_theory_ranges(seed, map_name, roi_df)


def summarize_seed(seed: str, pattern: str) -> None:
    gfeat = resolve_gfeat(FSLFEAT_GROUP, pattern, seed)
    if gfeat is None:
        return
    print(f"\n[{seed}] gfeat={gfeat}")
    for map_name, preferred, fallback, tail in THRESH_MAPS:
        summarize_map(seed, gfeat, map_name, preferred, fallback, tail)


def main() -> None:
    if not masks_path.is_dir():
        raise FileNotFoundError(
            f"masks_path not found: {masks_path}\n"
            "  Set $MASKS_PATH or $BIDS_ROOT, or edit MASKS_PATH if your ROI pack "
            "is not under derivatives/masks/ICBM2009c_asym_nlin."
        )

    for seed, pattern in (("FFA", FFA_GFEAT_GLOB), ("LOC", LOC_GFEAT_GLOB)):
        summarize_seed(seed, pattern)


if __name__ == "__main__":
    main()
