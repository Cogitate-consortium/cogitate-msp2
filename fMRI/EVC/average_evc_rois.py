#!/usr/bin/env python3
"""
Mean overlap of subject MNI EVC ROIs from 06_make_evc_roi.sh.

Averages binary sub-XX/sub-XX_evc_300_V1V2.nii.gz maps for the CSV cohort
(default SYNCHRONY_min_seen). Writes a 0–1 overlap fraction and a count
volume under derivatives/evc_rois/group/ for fsleyes / FSLView.
"""

from __future__ import annotations

import argparse
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

from report_evc_roi_inclusion import load_subjects, roi_success

ROI_NAME = "evc_300_V1V2"


def _same_grid(img: nib.Nifti1Image, ref: nib.Nifti1Image) -> bool:
    if img.shape != ref.shape:
        return False
    return np.allclose(img.affine, ref.affine, atol=1e-4, rtol=0)


def main() -> int:
    p = argparse.ArgumentParser(
        description="Average 06 MNI EVC ROIs into one overlap volume"
    )
    p.add_argument("--subject-csv", default=os.environ.get("SUBJECT_CSV", ""))
    p.add_argument("--evc-rois-root", default=os.environ.get("EVC_ROIS_ROOT", ""))
    p.add_argument(
        "--subject-csv-columns",
        default=os.environ.get("SUBJECT_CSV_COLUMNS", "SYNCHRONY_min_seen"),
    )
    p.add_argument(
        "--subject-csv-column",
        default=os.environ.get("SUBJECT_CSV_COLUMN", ""),
    )
    p.add_argument(
        "--out-dir",
        default=os.environ.get("EVC_ROI_GROUP_DIR", ""),
        help="default: {evc_rois_root}/group",
    )
    args = p.parse_args()

    if not args.subject_csv:
        print("ERROR: --subject-csv / SUBJECT_CSV is required", file=sys.stderr)
        return 1
    if not args.evc_rois_root:
        print("ERROR: --evc-rois-root / EVC_ROIS_ROOT is required", file=sys.stderr)
        return 1

    evc_rois_root = Path(args.evc_rois_root)
    out_dir = Path(args.out_dir) if args.out_dir else evc_rois_root / "group"
    candidates, filter_desc = load_subjects(
        Path(args.subject_csv),
        args.subject_csv_columns,
        args.subject_csv_column.strip(),
    )

    used: list[tuple[str, Path]] = []
    missing: list[str] = []
    for code in candidates:
        ok, roi_path = roi_success(evc_rois_root, code)
        if ok:
            used.append((code, roi_path))
        else:
            missing.append(code)

    if not used:
        print(
            f"ERROR: no {ROI_NAME} masks under {evc_rois_root} "
            f"(run 06_make_evc_roi.sh first)",
            file=sys.stderr,
        )
        return 1

    ref_img = nib.load(str(used[0][1]))
    acc = np.zeros(ref_img.shape, dtype=np.float64)
    mismatch: list[str] = []
    for code, path in used:
        img = nib.load(str(path))
        if not _same_grid(img, ref_img):
            mismatch.append(
                f"sub-{code}: shape={img.shape} vs {ref_img.shape} ({path})"
            )
            continue
        data = np.asanyarray(img.get_fdata(dtype=np.float64))
        acc += (data > 0).astype(np.float64)

    if mismatch:
        print("ERROR: ROI grids do not match (do not mix old and new 06 warps):", file=sys.stderr)
        for line in mismatch:
            print(f"  {line}", file=sys.stderr)
        return 1

    n_used = len(used)
    count = acc.astype(np.float32)
    mean = (acc / float(n_used)).astype(np.float32)
    n_overlap_vox = int(np.count_nonzero(count))
    max_n = float(count.max()) if n_overlap_vox else 0.0
    max_frac = float(mean.max()) if n_overlap_vox else 0.0

    out_dir.mkdir(parents=True, exist_ok=True)
    mean_path = out_dir / f"{ROI_NAME}_mean.nii.gz"
    n_path = out_dir / f"{ROI_NAME}_n.nii.gz"
    txt_path = out_dir / f"{ROI_NAME}_average.txt"
    hdr = ref_img.header.copy()
    nib.save(nib.Nifti1Image(mean, ref_img.affine, hdr), str(mean_path))
    nib.save(nib.Nifti1Image(count, ref_img.affine, hdr), str(n_path))

    stamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    lines = [
        "# EVC group ROI overlap (06 MNI masks)",
        f"# date={stamp}",
        f"# filter={filter_desc}",
        f"# roi={evc_rois_root}/sub-XX/sub-XX_{ROI_NAME}.nii.gz",
        f"# n_csv={len(candidates)}",
        f"# n_averaged={n_used}",
        f"# n_missing={len(missing)}",
        f"# n_voxels_any_subject={n_overlap_vox}",
        f"# max_n_at_a_voxel={max_n:g}",
        f"# max_fraction={max_frac:.4f}",
        f"# mean_volume={mean_path}",
        f"# count_volume={n_path}",
        "",
        "# Averaged subjects",
    ]
    for code, path in used:
        lines.append(f"sub-{code}\t{path}")
    lines.extend(["", "# Missing MNI ROI (not averaged)"])
    if missing:
        for code in missing:
            lines.append(f"sub-{code}")
    else:
        lines.append("(none)")
    txt_path.write_text("\n".join(lines) + "\n", encoding="utf-8")

    print(f">> averaged n={n_used}/{len(candidates)} ({filter_desc})")
    print(f">> mean (0-1 overlap): {mean_path}")
    print(f">> count (0-{n_used}): {n_path}")
    print(f">> peak overlap: {max_n:g}/{n_used} voxels ({max_frac:.1%})")
    print(f">> list: {txt_path}")
    if missing:
        print(f">> missing ROI: {len(missing)} (see {txt_path})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
