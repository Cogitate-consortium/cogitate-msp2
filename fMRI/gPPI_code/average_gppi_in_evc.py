#!/usr/bin/env python3
"""Average SPM/PPPI gPPI contrasts inside each participant's EVC mask.

For every eligible participant with completed FFA and LOC fits, this reads the
original face-minus-object contrast and writes the mean of its finite voxels
inside derivatives/evc_rois/sub-*/sub-*_evc_300_V1V2.nii.gz.

Signs match the old FSL EVC table (ppi_pref_gt_nonpref):
  FFA_con = face minus object
  LOC_con = object minus face

Outputs, by default under derivatives/spm_gppi/<analysis>/:
  gppi_<analysis>_evc_roi_means_con_<filter>.csv
  gppi_<analysis>_evc_averaging_inclusion_report.txt
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from demo_paths import BIDS_ROOT, SUBJECT_CSV
from gPPI_code.pppi_checkpoint import read_report_fit, report_exclusion

ANALYSES = ("dAT-seen", "AT-seen-go", "AT-seen-no-go")
DEFAULT_FILTER_COL = "SYNCHRONY_min_seen"
EVC_MASK_SUFFIX = "_evc_300_V1V2.nii.gz"
SEEDS = ("FFA", "LOC")


@dataclass
class Row:
    sub_code: str
    ffa_mean: str = ""
    loc_mean: str = ""
    ffa_voxels: str = ""
    loc_voxels: str = ""
    status: str = "ok"
    reason: str = ""
    ffa_path: str = ""
    loc_path: str = ""
    evc_mask: str = ""


def load_subjects(path: Path, filter_col: str) -> list[str]:
    selected = []
    with path.open(encoding="utf-8-sig", newline="") as fh:
        delim = ";" if ";" in fh.readline() else ","
        fh.seek(0)
        reader = csv.DictReader(fh, delimiter=delim)
        if not reader.fieldnames or "sub_code" not in reader.fieldnames:
            raise ValueError(f"missing column sub_code in {path}")
        if filter_col not in reader.fieldnames:
            raise ValueError(f"missing column {filter_col} in {path}")
        for row in reader:
            if row[filter_col].strip().upper() != "TRUE":
                continue
            code = row["sub_code"].strip().removeprefix("sub-")
            if not code or code in selected:
                raise ValueError(f"Invalid or duplicate participant: {row['sub_code']!r}")
            selected.append(code)
    if not selected:
        raise ValueError(f"No eligible participants: {path}")
    return selected


def same_grid(a, b) -> bool:
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, rtol=0, atol=1e-4)


def load_volume(path: Path):
    image = nib.load(path)
    if image.ndim == 4 and image.shape[3] == 1:
        image = image.slicer[:, :, :, 0]
    if image.ndim != 3:
        raise ValueError(f"Expected a 3D image, got {image.shape}: {path}")
    return image


def original_contrast(work: Path, seed: str) -> Path:
    qc_path = work / seed / "qc.json"
    qc = json.loads(qc_path.read_text(encoding="utf-8"))
    if "face_object" not in qc:
        raise ValueError(f"{seed}: no face-object contrast in {qc_path}")
    path = Path(qc["face_object"]["file"])
    model = work / "glm" / f"PPI_{seed}_gPPI_300"
    if path.parent != model or not path.is_file():
        raise ValueError(f"{seed}: expected the original PPPI contrast in {model}, got {path}")
    return path


def masked_mean(contrast, mask) -> tuple[float, int]:
    values = np.asarray(contrast.dataobj, dtype=np.float64)
    inside = np.asarray(mask.dataobj) > 0
    selected = values[inside]
    finite = selected[np.isfinite(selected)]
    if finite.size == 0:
        raise ValueError("no finite contrast voxels inside the EVC mask")
    return float(finite.mean()), int(finite.size)


def process_subject(sub_code: str, *, analysis_root: Path, evc_root: Path) -> Row:
    row = Row(sub_code=sub_code)
    sub = f"sub-{sub_code}"
    mask_path = evc_root / sub / f"{sub}{EVC_MASK_SUFFIX}"
    row.evc_mask = str(mask_path)
    current_path = analysis_root / sub / "current.json"
    try:
        state, work, manifest = read_report_fit(analysis_root, sub)
        if manifest and not manifest.get("runs"):
            raise ValueError("No usable runs")
        if manifest and "seeds" in manifest and not manifest["seeds"]:
            raise ValueError("No usable seeds")
        exclusions = {seed: report_exclusion(manifest, state, seed) for seed in SEEDS}
        if not state and not any(exclusions.values()):
            raise ValueError(f"missing participant fit: {current_path}")
        if state and state.get("status") != "complete":
            raise ValueError(f"participant fit is {state.get('status', 'unknown')}: {current_path}")
        if not mask_path.is_file():
            raise ValueError(f"missing EVC mask: {mask_path}")
        images = state.get("images") or {}
        missing = [seed for seed in SEEDS
                   if exclusions[seed] or seed not in images or not Path(images[seed]).is_file()]
        if missing:
            detail = ", ".join(f"{seed}: {exclusions[seed] or 'missing contrast'}" for seed in missing)
            raise ValueError(f"need both seed contrasts ({detail})")
        mask = load_volume(mask_path)
        if not np.any(np.asarray(mask.dataobj) > 0):
            raise ValueError(f"empty EVC mask: {mask_path}")

        means = {}
        for seed in SEEDS:
            path = original_contrast(work, seed)
            if seed == "FFA":
                row.ffa_path = str(path)
            else:
                row.loc_path = str(path)
            contrast = load_volume(path)
            if not same_grid(contrast, mask):
                raise ValueError(f"{seed} contrast grid differs from EVC mask: {path}")
            mean, n_vox = masked_mean(contrast, mask)
            # Old LOC tables used object minus face.
            if seed == "LOC":
                mean = -mean
            means[seed] = (mean, n_vox)
        row.ffa_mean = f"{means['FFA'][0]:g}"
        row.loc_mean = f"{means['LOC'][0]:g}"
        row.ffa_voxels = str(means["FFA"][1])
        row.loc_voxels = str(means["LOC"][1])
    except (OSError, ValueError, KeyError, TypeError,
            nib.filebasedimages.ImageFileError) as exc:
        row.status = "excluded"
        row.reason = str(exc)
    return row


def write_csv(path: Path, rows: list[Row]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter=";")
        writer.writerow(["sub_code", "FFA_con", "LOC_con"])
        for row in rows:
            writer.writerow([row.sub_code, row.ffa_mean, row.loc_mean])


def write_report(path: Path, *, analysis: str, filter_col: str, subjects: list[str],
                 rows: list[Row], analysis_root: Path, evc_root: Path) -> None:
    included = [row for row in rows if row.status == "ok"]
    excluded = [row for row in rows if row.status != "ok"]
    stamp = datetime.now(timezone.utc).astimezone().isoformat(timespec="seconds")
    lines = [
        "# SPM/PPPI gPPI EVC ROI averaging — inclusion report",
        f"# date={stamp}",
        f"# analysis={analysis}",
        f"# filter={filter_col}",
        f"# n_subjects_csv={len(subjects)}",
        f"# analysis_root={analysis_root}",
        f"# evc_rois_root={evc_root}",
        "# FFA_con = mean face-minus-object contrast in finite EVC voxels",
        "# LOC_con = mean object-minus-face contrast in finite EVC voxels",
        f"# included={len(included)}/{len(subjects)}",
        f"# excluded={len(excluded)}/{len(subjects)}",
        "",
        "### Included",
    ]
    if not included:
        lines.append("(none)")
    else:
        for row in included:
            lines.append(
                f"sub-{row.sub_code}\tFFA_con={row.ffa_mean}\tLOC_con={row.loc_mean}\t"
                f"FFA_voxels={row.ffa_voxels}\tLOC_voxels={row.loc_voxels}"
            )
    lines.extend(["", "### Excluded"])
    if not excluded:
        lines.append("(none)")
    else:
        for row in sorted(excluded, key=lambda item: item.sub_code):
            extra = []
            if row.ffa_path:
                extra.append(f"ffa={row.ffa_path}")
            if row.loc_path:
                extra.append(f"loc={row.loc_path}")
            suffix = ("\t" + "\t".join(extra)) if extra else ""
            lines.append(f"sub-{row.sub_code}\t{row.reason}{suffix}")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Mean SPM/PPPI gPPI contrast inside subject EVC masks"
    )
    parser.add_argument("--analysis", required=True, choices=ANALYSES)
    parser.add_argument("--bids-root", default=os.environ.get("BIDS_ROOT", str(BIDS_ROOT)))
    parser.add_argument("--subject-csv", default=os.environ.get("SUBJECT_CSV", str(SUBJECT_CSV)))
    parser.add_argument("--filter-col", default=os.environ.get("FILTER_COL", DEFAULT_FILTER_COL))
    parser.add_argument("--evc-rois-root", default=os.environ.get("EVC_ROIS_ROOT", ""))
    parser.add_argument("--out-dir", default=os.environ.get("GPPI_EVC_OUT_DIR", ""))
    args = parser.parse_args()

    bids_root = Path(args.bids_root)
    subject_csv = Path(args.subject_csv)
    if not subject_csv.is_file():
        print(f"ERROR: subject CSV not found: {subject_csv}", file=sys.stderr)
        return 1

    analysis_root = bids_root / "derivatives" / "spm_gppi" / args.analysis
    evc_root = Path(args.evc_rois_root) if args.evc_rois_root else bids_root / "derivatives" / "evc_rois"
    out_dir = Path(args.out_dir) if args.out_dir else analysis_root

    try:
        subjects = load_subjects(subject_csv, args.filter_col)
    except ValueError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        return 1

    print(f">> {args.analysis}: {len(subjects)} participants (filter={args.filter_col})")
    rows = [process_subject(code, analysis_root=analysis_root, evc_root=evc_root)
            for code in subjects]
    included = [row for row in rows if row.status == "ok"]

    csv_path = out_dir / f"gppi_{args.analysis}_evc_roi_means_con_{args.filter_col}.csv"
    report_path = out_dir / f"gppi_{args.analysis}_evc_averaging_inclusion_report.txt"
    write_csv(csv_path, included)
    write_report(report_path, analysis=args.analysis, filter_col=args.filter_col,
                 subjects=subjects, rows=rows, analysis_root=analysis_root, evc_root=evc_root)
    print(f">> wrote {len(included)} rows to {csv_path} (excluded {len(rows) - len(included)})")
    print(f">> inclusion report: {report_path}")
    if not included:
        print("ERROR: no subjects included", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
