#!/usr/bin/env python3
"""Inflated-surface plots of cluster-corrected *positive* gPPI group maps.

Positive = 3rd-level thresh_zstat1 (pref > nonpref). Conditions with FFA
clusters: dAT-seen and AT-seen-no-go. Maps come from the 3rd-level .gfeat.
Also writes a 1×3 strip and a 2×2 layout (AT-seen-no-go medials on top,
dAT-seen lh lateral bottom-right, colorbar bottom-left).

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

CODE_DIR = Path(__file__).resolve().parent
CODE_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_DIR))

from demo_paths import BIDS_ROOT as _DP_BIDS  # noqa: E402
from surface_plot import (  # noqa: E402
    VIEW_STRINGS,
    _as_cmap,
    _compose_2x2_corner_empty,
    _compose_panel_row,
    _render_mesh_panel_rgba,
    _savefig_rgb_grid,
    plot_brain,
)

BIDS_ROOT = Path(os.environ.get("BIDS_ROOT", str(_DP_BIDS)))

CONDITIONS = ("dAT-seen", "AT-seen-no-go")
TASK_FOR = {"dAT-seen": "VG", "AT-seen-no-go": "Replay", "AT-seen-go": "Replay"}
DEFAULT_SEED = "FFA"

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


def plot_map(
    nifti: Path,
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
    overlay_agg: str = "max",
) -> None:
    """One figure: lh|rh columns, lateral (top) / medial (bottom)."""
    save_file.parent.mkdir(parents=True, exist_ok=True)
    plot_brain(
        subject="fsaverage",
        subjects_dir=str(subjects_dir),
        surface="inflated",
        hemi="both",
        sulc_map="curv",
        parc=None,
        cmap=cmap,
        cmap_start=0.15,
        cmap_end=1.0,
        vmin=vmin,
        vmax=vmax,
        overlays=[str(nifti)],
        overlay_threshold=overlay_threshold,
        overlay_interpolation=overlay_interpolation,
        overlay_agg=overlay_agg,
        outline_overlay=True,
        colorbar=colorbar,
        colorbar_title=colorbar_title,
        scanner2tkr=(0, 0, 0),
        figsize=(10, 8),
        save_file=str(save_file),
        dpi=300,
    )
    plt_close()


def plt_close() -> None:
    import matplotlib.pyplot as plt

    plt.close("all")


def _mesh_kwargs(
    nifti: Path,
    *,
    cmap,
    vmin: float,
    vmax: float,
    subjects_dir: Path,
    overlay_agg: str = "max",
) -> dict:
    return dict(
        subject="fsaverage",
        subjects_dir=str(subjects_dir),
        surface="inflated",
        sulc_map="curv",
        parc=None,
        cmap=cmap,
        cmap_start=0.15,
        cmap_end=1.0,
        vmin=vmin,
        vmax=vmax,
        overlays=[str(nifti)],
        overlay_threshold=0.0,
        overlay_interpolation="linear",
        overlay_agg=overlay_agg,
        outline_overlay=True,
        colorbar=False,
        scanner2tkr=(0, 0, 0),
        return_mesh=True,
    )


def _nogo_medial_dat_lh_panels(
    nifti_nogo: Path,
    nifti_dat: Path,
    *,
    cmap,
    vmin: float,
    vmax: float,
    subjects_dir: Path,
    dpi: int = 300,
    outline_linewidth: float = 0.55,
) -> tuple[list, list, int]:
    """Render AT-seen-no-go lh/rh medial and dAT-seen lh lateral panels."""
    common_nogo = _mesh_kwargs(
        nifti_nogo, cmap=cmap, vmin=vmin, vmax=vmax, subjects_dir=subjects_dir
    )
    common_dat = _mesh_kwargs(
        nifti_dat, cmap=cmap, vmin=vmin, vmax=vmax, subjects_dir=subjects_dir
    )
    mesh_nogo_lh = plot_brain(hemi="lh", **common_nogo)
    mesh_nogo_rh = plot_brain(hemi="rh", **common_nogo)
    mesh_dat_lh = plot_brain(hemi="lh", **common_dat)

    panel_dpi = max(int(dpi), 300)
    panels = [
        _render_mesh_panel_rgba(
            mesh_nogo_lh["vertices"],
            mesh_nogo_lh["faces"],
            mesh_nogo_lh["face_colors"],
            VIEW_STRINGS["lh"]["medial"],
            dpi=panel_dpi,
            outline_edges=mesh_nogo_lh.get("outline_edges"),
            outline_linewidth=outline_linewidth,
        ),
        _render_mesh_panel_rgba(
            mesh_nogo_rh["vertices"],
            mesh_nogo_rh["faces"],
            mesh_nogo_rh["face_colors"],
            VIEW_STRINGS["rh"]["medial"],
            dpi=panel_dpi,
            outline_edges=mesh_nogo_rh.get("outline_edges"),
            outline_linewidth=outline_linewidth,
        ),
        _render_mesh_panel_rgba(
            mesh_dat_lh["vertices"],
            mesh_dat_lh["faces"],
            mesh_dat_lh["face_colors"],
            VIEW_STRINGS["lh"]["lateral"],
            dpi=panel_dpi,
            outline_edges=mesh_dat_lh.get("outline_edges"),
            outline_linewidth=outline_linewidth,
        ),
    ]
    specs = [
        {
            "cmap": _as_cmap(cmap, 0.15, 1.0),
            "vmin": vmin,
            "vmax": vmax,
            "face_colors": mesh_nogo_lh["face_colors"],
            "discrete_colorbar": False,
            "discrete_bounds": None,
            "discrete_ticks": None,
            "title": "z-value",
        }
    ]
    return panels, specs, panel_dpi


def plot_nogo_medial_dat_lh_lateral(
    nifti_nogo: Path,
    nifti_dat: Path,
    save_file: Path,
    *,
    cmap,
    vmin: float,
    vmax: float,
    subjects_dir: Path,
    dpi: int = 300,
) -> None:
    """L→R: AT-seen-no-go lh/rh medial, then dAT-seen lh lateral."""
    save_file.parent.mkdir(parents=True, exist_ok=True)
    panels, specs, panel_dpi = _nogo_medial_dat_lh_panels(
        nifti_nogo,
        nifti_dat,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        subjects_dir=subjects_dir,
        dpi=dpi,
    )
    grid = _compose_panel_row(panels, gap_x=50)
    _savefig_rgb_grid(
        grid,
        str(save_file),
        dpi=panel_dpi,
        colorbar=True,
        colorbar_specs=specs,
        colorbar_title_position="top",
        cb_frac=0.08,
    )
    plt_close()


def plot_nogo_medial_dat_lh_lateral_2x2(
    nifti_nogo: Path,
    nifti_dat: Path,
    save_file: Path,
    *,
    cmap,
    vmin: float,
    vmax: float,
    subjects_dir: Path,
    dpi: int = 300,
) -> None:
    """2×2: AT-seen-no-go medials on top; colorbar BL; dAT-seen lh lateral BR."""
    save_file.parent.mkdir(parents=True, exist_ok=True)
    panels, specs, panel_dpi = _nogo_medial_dat_lh_panels(
        nifti_nogo,
        nifti_dat,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        subjects_dir=subjects_dir,
        dpi=dpi,
        # 2×2 is ~2/3 the width of the 1×3 strip; thinner stroke keeps
        # on-screen outline weight matched when figures are viewed at similar size.
        outline_linewidth=0.35,
    )
    grid, layout = _compose_2x2_corner_empty(
        panels[0],
        panels[1],
        panels[2],
        gap_x=50,
        gap_y=50,
        label_h=90,
    )
    _savefig_rgb_grid(
        grid,
        str(save_file),
        dpi=panel_dpi,
        colorbar=True,
        colorbar_specs=specs,
        colorbar_title_position="top",
        cb_frac=0.0,
        colorbar_pixel_rect=layout["bl"],
        panel_labels=[
            {
                "letter": "a",
                "title": "AT-seen-no-go FFA",
                "rect": layout["a"],
            },
            {
                "letter": "b",
                "title": "dAT-seen FFA",
                "rect": layout["b"],
            },
        ],
    )
    plt_close()


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inflated plots of positive gPPI clusters (dAT-seen, AT-seen-no-go)"
    )
    p.add_argument("--seed", default=DEFAULT_SEED, help="gPPI seed (default FFA)")
    p.add_argument(
        "--out-dir",
        default="",
        help="figure directory (default: $BIDS_ROOT/derivatives/gppi/figures/gppi_positive_clusters)",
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
        default=4.0,
        help="colorbar ceiling for z maps (default 4.0)",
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
        else BIDS_ROOT / "derivatives" / "gppi" / "figures" / "gppi_positive_clusters"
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
    # Other figures kept in the script but disabled for now.
    plot_all_figures = False
    if plot_all_figures:
        for cond in CONDITIONS:
            dest = out_dir / f"{cond}_{seed}_pos.png"
            print(f">> {dest.name}")
            plot_map(
                paths[cond],
                dest,
                cmap=Z_CMAP,
                vmin=args.vmin,
                vmax=args.vmax,
                overlay_threshold=0.0,
                colorbar=True,
                colorbar_title="z",
                subjects_dir=subjects_dir,
            )

        dest = out_dir / f"{seed}_pos_nogo-medial_dAT-lh-lateral.png"
        print(
            f">> {dest.name}  "
            "(L→R: AT-seen-no-go lh/rh medial, dAT-seen lh lateral)"
        )
        plot_nogo_medial_dat_lh_lateral(
            paths["AT-seen-no-go"],
            paths["dAT-seen"],
            dest,
            cmap=Z_CMAP,
            vmin=args.vmin,
            vmax=args.vmax,
            subjects_dir=subjects_dir,
        )

    dest = out_dir / f"{seed}_pos_nogo-medial_dAT-lh-lateral_2x2.png"
    print(
        f">> {dest.name}  "
        "(2×2: AT-seen-no-go medials top; colorbar BL; dAT-seen lh lateral BR)"
    )
    plot_nogo_medial_dat_lh_lateral_2x2(
        paths["AT-seen-no-go"],
        paths["dAT-seen"],
        dest,
        cmap=Z_CMAP,
        vmin=args.vmin,
        vmax=args.vmax,
        subjects_dir=subjects_dir,
    )

    print(f">> wrote figures under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
