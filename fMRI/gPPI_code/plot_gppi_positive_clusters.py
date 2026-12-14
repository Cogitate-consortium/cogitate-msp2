#!/usr/bin/env python3
"""Inflated-surface plots of cluster-corrected *positive* gPPI group maps.

Positive = 3rd-level thresh_zstat1 (pref > nonpref). Conditions with FFA
clusters: dAT-seen and AT-seen-no-go. Maps come from the 3rd-level .gfeat.

Usage:
  python3 gPPI_code/plot_gppi_positive_clusters.py
  SUBJECTS_DIR and BIDS_ROOT as for the rest of the pipeline.
"""

from __future__ import annotations

import argparse
import os
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import nibabel as nib
import numpy as np
from nilearn.image import resample_to_img

CODE_DIR = Path(__file__).resolve().parent
CODE_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_DIR))

from demo_paths import BIDS_ROOT as _DP_BIDS  # noqa: E402
from surface_plot import plot_brain  # noqa: E402

BIDS_ROOT = Path(os.environ.get("BIDS_ROOT", str(_DP_BIDS)))
REPO_DERIV = Path(os.environ.get("DEST", str(CODE_ROOT / "derivatives")))

CONDITIONS = ("dAT-seen", "AT-seen-no-go")
TASK_FOR = {"dAT-seen": "VG", "AT-seen-no-go": "Replay", "AT-seen-go": "Replay"}
DEFAULT_SEED = "FFA"

# VG purple / Replay orange (same pairing as decoding surface plots)
COLOR_DAT = "#8B2BE2"
COLOR_NOGO = "#D55E00"
COLOR_BOTH = "#029E73"
Z_CMAP = "Reds"

GFEAT_GLOB = (
    "N*_ses-V2_task-{task}_analysis-3rdGLM_PPI_{seed}-MNI152NLin2009cAsym_desc-cope4.gfeat"
)


def default_subjects_dir() -> Path:
    env = os.environ.get("SUBJECTS_DIR", "").strip()
    if env:
        return Path(env)
    return BIDS_ROOT / "derivatives" / "freesurfer"


def find_positive_thresh(condition: str, seed: str) -> Path:
    group = BIDS_ROOT / "derivatives" / "fslFeat" / f"gPPI_{condition}" / "group"
    pattern = GFEAT_GLOB.format(task=TASK_FOR[condition], seed=seed)
    matches = sorted(p for p in group.glob(pattern) if p.is_dir())
    if len(matches) == 1:
        nifti = matches[0] / "cope1.feat" / "thresh_zstat1.nii.gz"
        if nifti.is_file():
            return nifti
        raise FileNotFoundError(f"gfeat found but no thresh_zstat1: {nifti}")
    if len(matches) > 1:
        raise FileExistsError(
            f"ambiguous gfeat for {condition} {seed}: "
            + ", ".join(str(m) for m in matches)
        )
    raise FileNotFoundError(
        f"no positive thresh map for {condition} {seed}: "
        f"{group / pattern}/cope1.feat/thresh_zstat1.nii.gz"
    )


def map_has_clusters(path: Path) -> tuple[bool, float]:
    data = np.asanyarray(nib.load(str(path)).get_fdata(), dtype=np.float64)
    finite = data[np.isfinite(data) & (data != 0)]
    if finite.size == 0:
        return False, 0.0
    return True, float(np.max(finite))


def plot_hemi(
    nifti: Path,
    hemi: str,
    save_file: Path,
    *,
    cmap,
    vmin: float,
    vmax: float,
    overlay_threshold: float,
    colorbar: bool,
    colorbar_title: str,
    subjects_dir: Path,
    overlay_interpolation: str = "linear",
    overlay_agg: str = "mean",
) -> None:
    save_file.parent.mkdir(parents=True, exist_ok=True)
    plot_brain(
        subject="fsaverage",
        subjects_dir=str(subjects_dir),
        surface="inflated",
        hemi=hemi,
        sulc_map="curv",
        parc=None,
        views=["lateral", "medial"],
        cmap=cmap,
        cmap_start=0.15,
        cmap_end=1.0,
        vmin=vmin,
        vmax=vmax,
        overlays=[str(nifti)],
        overlay_threshold=overlay_threshold,
        overlay_interpolation=overlay_interpolation,
        overlay_agg=overlay_agg,
        outline_overlay=False,
        colorbar=colorbar,
        colorbar_title=colorbar_title,
        scanner2tkr=(0, 0, 0),
        figsize=(8, 6),
        save_file=str(save_file),
        dpi=300,
    )
    plt_close()


def plt_close() -> None:
    import matplotlib.pyplot as plt

    plt.close("all")


def write_combined_labels(dat_path: Path, nogo_path: Path, out_path: Path) -> Path:
    dat_img = nib.load(str(dat_path))
    nogo_img = resample_to_img(
        nib.load(str(nogo_path)), dat_img, interpolation="nearest"
    )
    dat = np.asanyarray(dat_img.get_fdata(), dtype=np.float64)
    nogo = np.asanyarray(nogo_img.get_fdata(), dtype=np.float64)
    labels = np.zeros(dat.shape, dtype=np.float32)
    dat_pos = np.isfinite(dat) & (dat != 0)
    nogo_pos = np.isfinite(nogo) & (nogo != 0)
    labels[dat_pos] = 1.0
    labels[nogo_pos] = 2.0
    labels[dat_pos & nogo_pos] = 3.0
    out_path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(labels, dat_img.affine, dat_img.header), str(out_path))
    n1 = int(np.sum((labels == 1)))
    n2 = int(np.sum((labels == 2)))
    n3 = int(np.sum((labels == 3)))
    print(f"  combined labels: dAT-only={n1} no-go-only={n2} overlap={n3}")
    return out_path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inflated plots of positive gPPI clusters (dAT-seen, AT-seen-no-go)"
    )
    p.add_argument("--seed", default=DEFAULT_SEED, help="gPPI seed (default FFA)")
    p.add_argument(
        "--out-dir",
        default="",
        help="figure directory (default: <repo>/derivatives/figures/gppi_positive_clusters)",
    )
    p.add_argument(
        "--subjects-dir",
        default="",
        help="FreeSurfer SUBJECTS_DIR with fsaverage (default: $SUBJECTS_DIR or BIDS freesurfer)",
    )
    p.add_argument(
        "--vmin",
        type=float,
        default=3.1,
        help="colorbar floor for z maps (default 3.1)",
    )
    p.add_argument(
        "--vmax",
        type=float,
        default=4.5,
        help="colorbar ceiling for z maps (default 4.5)",
    )
    return p.parse_args()


def main() -> int:
    args = parse_args()
    seed = args.seed
    subjects_dir = Path(args.subjects_dir) if args.subjects_dir else default_subjects_dir()
    os.environ["SUBJECTS_DIR"] = str(subjects_dir)
    out_dir = (
        Path(args.out_dir)
        if args.out_dir
        else REPO_DERIV / "figures" / "gppi_positive_clusters"
    )
    out_dir.mkdir(parents=True, exist_ok=True)

    fsaverage = subjects_dir / "fsaverage"
    if not fsaverage.is_dir():
        print(f"ERROR: fsaverage not found under {subjects_dir}", file=sys.stderr)
        return 1

    print(f"BIDS_ROOT={BIDS_ROOT}")
    print(f"SUBJECTS_DIR={subjects_dir}")
    print(f"out_dir={out_dir}")

    paths: dict[str, Path] = {}
    for cond in CONDITIONS:
        path = find_positive_thresh(cond, seed)
        has, zmax = map_has_clusters(path)
        print(f"  {cond} {seed}: {path}  clusters={has} zmax={zmax:.3g}")
        if not has:
            print(f"WARN: no positive voxels in {path}; still plotting empty overlay")
        paths[cond] = path

    print(f"  z color scale: {args.vmin} – {args.vmax}")
    for cond in CONDITIONS:
        for hemi in ("lh", "rh"):
            dest = out_dir / f"{cond}_{seed}_pos_{hemi}.png"
            print(f">> {dest.name}")
            plot_hemi(
                paths[cond],
                hemi,
                dest,
                cmap=Z_CMAP,
                vmin=args.vmin,
                vmax=args.vmax,
                overlay_threshold=0.0,
                colorbar=True,
                colorbar_title="z",
                subjects_dir=subjects_dir,
            )

    combined = write_combined_labels(
        paths["dAT-seen"],
        paths["AT-seen-no-go"],
        out_dir / f"{seed}_pos_dAT_and_AT-seen-no-go_labels.nii.gz",
    )
    combined_cmap = [COLOR_DAT, COLOR_NOGO, COLOR_BOTH]
    for hemi in ("lh", "rh"):
        dest = out_dir / f"{seed}_pos_dAT_and_AT-seen-no-go_{hemi}.png"
        print(f">> {dest.name}  (1=dAT-seen 2=AT-seen-no-go 3=overlap)")
        plot_hemi(
            combined,
            hemi,
            dest,
            cmap=combined_cmap,
            vmin=1.0,
            vmax=3.0,
            overlay_threshold=0.5,
            overlay_interpolation="nearest",
            overlay_agg="categorical",
            colorbar=True,
            colorbar_title="1 dAT  2 no-go  3 both",
            subjects_dir=subjects_dir,
        )

    print(f">> wrote figures under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
