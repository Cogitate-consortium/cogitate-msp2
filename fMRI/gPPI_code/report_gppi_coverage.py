#!/usr/bin/env python3
"""Report each participant's PPPI mask coverage for the current gPPI fits.

Percent included is the share of the analysis/seed union that this
participant's fitted mask covers. The union is the set of voxels present in
at least one assessed mask. Group inference normally keeps the intersection.
"""
import argparse
import csv
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np

if __package__:
    from .average_gppi_in_evc import SEEDS, load_volume, same_grid
else:
    from average_gppi_in_evc import SEEDS, load_volume, same_grid


ANALYSES = ("dAT-seen", "AT-seen-go", "AT-seen-no-go")
INPUT_ERRORS = (OSError, EOFError, ValueError, TypeError, KeyError, IndexError,
                nib.filebasedimages.ImageFileError)
PARTICIPANT_FIELDS = (
    "analysis", "seed", "subject", "attempt", "status", "reason",
    "mask_voxels", "union_voxels", "percent_union",
    "intersection_voxels", "percent_intersection",
    "missing_union", "unique_loss", "n_others_missing",
)
SUMMARY_FIELDS = (
    "analysis", "seed", "assessed", "excluded", "errors",
    "union_voxels", "intersection_voxels", "percent_intersection",
    "min_percent_union", "median_percent_union", "max_unique_loss",
)
PERCENT_FIELDS = ("percent_union", "percent_intersection",
                  "min_percent_union", "median_percent_union")


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def resolve_work(directory, state):
    """Wish records an absolute attempt path; local copies keep only the name."""
    recorded = Path(state["work"])
    local = directory / recorded.name
    if local.is_dir():
        return local
    if recorded.is_dir():
        return recorded
    raise ValueError(f"Missing attempt directory {recorded.name}")


def model_mask(work, seed):
    model = work / "glm" / f"PPI_{seed}_gPPI_300"
    masks = [model / name for name in ("mask.nii", "mask.img", "mask.nii.gz")
             if (model / name).is_file()]
    if len(masks) != 1:
        raise ValueError(f"Expected exactly one PPPI mask in {model}, found {len(masks)}")
    image = load_volume(masks[0])
    data = np.asarray(image.dataobj)
    if not ((data == 0) | (data == 1)).all() or not (data > 0).any():
        raise ValueError(f"Empty or nonbinary PPPI mask: {masks[0]}")
    return image, data.astype(bool)


def collect(root, analysis):
    """Use only the attempt pointed to by current.json. Keep missing fits visible."""
    folder = root / analysis
    subjects = {p.name for p in folder.glob("sub-*") if p.is_dir()}
    subjects.update(p.stem for p in (folder / "preflight").glob("sub-*.json"))
    if not subjects:
        raise ValueError(f"No participants or preflight files in {folder}")
    rows, masks = [], {seed: [] for seed in SEEDS}
    for subject in sorted(subjects):
        directory = folder / subject
        current = directory / "current.json"
        try:
            state = read_json(current) if current.exists() else {}
            if state:
                work = resolve_work(directory, state)
                attempt = work.name
                manifest = read_json(work / "inputs.json") if (work / "inputs.json").is_file() else {}
            else:
                work, attempt = None, ""
                manifest = read_json(folder / "preflight" / f"{subject}.json")
        except INPUT_ERRORS as exc:
            rows.extend(dict(analysis=analysis, seed=seed, subject=subject, attempt="",
                             status="error", reason=str(exc)) for seed in SEEDS)
            continue
        for seed in SEEDS:
            row = dict(analysis=analysis, seed=seed, subject=subject, attempt=attempt)
            excluded = ((state.get("excluded") or {}).get(seed)
                        or (manifest.get("seed_errors") or {}).get(seed))
            if excluded or (manifest and not manifest.get("runs")):
                rows.append(dict(**row, status="excluded", reason=excluded or "No usable runs"))
                continue
            try:
                if state.get("status") != "complete" or seed not in (state.get("images") or {}):
                    raise ValueError(f"Fit not complete: {state.get('status', 'missing')}")
                image, mask = model_mask(work, seed)
                masks[seed].append((subject, image, mask, row))
            except INPUT_ERRORS as exc:
                rows.append(dict(**row, status="error", reason=str(exc)))
        print(f"{analysis} {subject}", flush=True)
    return rows, masks


def cover(analysis, seed, assessed, skipped):
    """Compare each assessed mask with the union and intersection of that seed."""
    if not assessed:
        return skipped, None
    reference = assessed[0][1]
    counts = np.zeros(reference.shape[:3], dtype=np.int32)
    loaded = []
    for subject, image, mask, row in assessed:
        if not same_grid(reference, image):
            skipped.append(dict(**row, status="error", reason=f"PPPI mask grid mismatch: {subject}"))
            continue
        counts += mask
        loaded.append((subject, mask, row))
    n = len(loaded)
    if not n:
        return skipped, None
    union = counts > 0
    intersection = counts == n
    union_n, inter_n = int(union.sum()), int(intersection.sum())
    reports = list(skipped)
    percents, unique_losses = [], []
    for subject, mask, row in loaded:
        voxels = int(mask.sum())
        unique = int((union & ~mask & (counts == n - 1)).sum()) if n > 1 else 0
        missing = union_n - voxels
        percent_union = 100.0 * voxels / union_n
        percent_inter = (100.0 * int((mask & intersection).sum()) / inter_n
                         if inter_n else float("nan"))
        percents.append(percent_union)
        unique_losses.append(unique)
        reports.append(dict(
            **row, status="assessed", reason="",
            mask_voxels=voxels, union_voxels=union_n, percent_union=percent_union,
            intersection_voxels=inter_n, percent_intersection=percent_inter,
            missing_union=missing, unique_loss=unique,
            n_others_missing=missing - unique,
        ))
    summary = dict(
        analysis=analysis, seed=seed, assessed=n,
        excluded=sum(r["status"] == "excluded" for r in skipped),
        errors=sum(r["status"] == "error" for r in reports),
        union_voxels=union_n, intersection_voxels=inter_n,
        percent_intersection=100.0 * inter_n / union_n,
        min_percent_union=min(percents), median_percent_union=float(np.median(percents)),
        max_unique_loss=max(unique_losses),
    )
    return reports, summary


def write_tsv(path, rows, fields):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields, delimiter="\t", extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            out = {key: row.get(key, "") for key in fields}
            for key in PERCENT_FIELDS:
                if isinstance(out.get(key), float) and np.isfinite(out[key]):
                    out[key] = f"{out[key]:.4f}"
            writer.writerow(out)


def print_seed(summary, rows):
    print(f"{summary['analysis']} {summary['seed']}: {summary['assessed']} assessed, "
          f"union {summary['union_voxels']}, intersection {summary['intersection_voxels']} "
          f"({summary['percent_intersection']:.2f}% of union)", flush=True)
    assessed = [r for r in rows if r["seed"] == summary["seed"] and r["status"] == "assessed"]
    assessed.sort(key=lambda r: (r["percent_union"], r["subject"]))
    for row in assessed:
        print(f"  {row['subject']}  {row['mask_voxels']} voxels  "
              f"{row['percent_union']:.2f}% of union  unique_loss={row['unique_loss']}",
              flush=True)
    for row in rows:
        if row["seed"] == summary["seed"] and row["status"] != "assessed":
            print(f"  {row['subject']}  {row['status']}: {row['reason']}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bids-root", type=Path, default=os.environ.get("BIDS_ROOT"),
                        required=not os.environ.get("BIDS_ROOT"))
    parser.add_argument("--analysis", choices=ANALYSES, help="default: all three analyses")
    parser.add_argument("--out-dir", type=Path)
    args = parser.parse_args(argv)
    root = args.bids_root / "derivatives" / "spm_gppi"
    out = args.out_dir or root / "coverage_qc" / (args.analysis or "all")
    participants, summaries = [], []
    for analysis in ([args.analysis] if args.analysis else ANALYSES):
        try:
            skipped, masks = collect(root, analysis)
        except (OSError, ValueError) as exc:
            participants.append(dict(analysis=analysis, seed="", subject="", status="error",
                                     reason=str(exc)))
            continue
        for seed in SEEDS:
            seed_skipped = [r for r in skipped if r["seed"] == seed]
            rows, summary = cover(analysis, seed, masks[seed], seed_skipped)
            participants.extend(rows)
            if summary:
                summaries.append(summary)
                print_seed(summary, rows)
            else:
                for row in rows:
                    print(f"{analysis} {seed} {row.get('subject', '')} "
                          f"{row['status']}: {row['reason']}", flush=True)
    errors = sum(r.get("status") == "error" for r in participants)
    out.mkdir(parents=True, exist_ok=True)
    write_tsv(out / "participants.tsv", participants, PARTICIPANT_FIELDS)
    write_tsv(out / "summary.tsv", summaries, SUMMARY_FIELDS)
    print(f"Reports: {out} ({errors} errors; see participants.tsv)")
    return int(bool(errors) or not summaries)


if __name__ == "__main__":
    sys.exit(main())
