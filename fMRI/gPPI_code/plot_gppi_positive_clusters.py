#!/usr/bin/env python3
"""Inflated-surface plots of cluster-corrected *positive* gPPI group maps.

Positive = 3rd-level thresh_zstat1 (pref > nonpref). Conditions with FFA
clusters: dAT-seen and AT-seen-no-go. Maps come from the 3rd-level .gfeat.
Writes a 2×2 layout (AT-seen-no-go medials on top, dAT-seen lh lateral
bottom-right) and a separate ``_destrieux`` copy with cyan parcel borders
from ``fsaverage/label/{lh,rh}.aparc.a2009s.annot`` and Destrieux Table 1 IDs.
The text legend compares each FEAT cluster with the CANlab MNI2009c Destrieux
volume and the fsaverage pial projection. For offline runs, copy CANlab's
``destrieux_fmriprep20_atlas_regions.{hdr,img}`` together and point
--destrieux-atlas or DESTRIEUX_ATLAS to the .img file.
Whole-cluster FEAT peaks are reported separately from maxima restricted to
Destrieux cortex. For offline cerebellar localization, set --cerebellar-atlas
or CEREBELLAR_ATLAS to the MNI152NLin2009cAsym SUIT file specified below.

Usage:
  python3 gPPI_code/plot_gppi_positive_clusters.py
  SUBJECTS_DIR and BIDS_ROOT as for the rest of the pipeline.
"""

from __future__ import annotations

import argparse
import csv
import os
import re
import sys
from collections import OrderedDict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import nibabel as nib
import numpy as np
import pooch
from nibabel.processing import resample_from_to
from nilearn.surface import vol_to_surf

CODE_DIR = Path(__file__).resolve().parent
CODE_ROOT = CODE_DIR.parent
sys.path.insert(0, str(CODE_ROOT))
sys.path.insert(0, str(CODE_DIR))
sys.path.insert(0, str(CODE_DIR / "FSL_implementation" / "dAT-seen"))

from demo_paths import BIDS_ROOT as _DP_BIDS  # noqa: E402
from roi_definitions import (  # noqa: E402
    GNW_roi_list,
    IIT_excluded_roi_list,
    IIT_extended_roi_list,
    IIT_roi_list,
)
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

# Destrieux et al. 2010 Table 1: keep this order for cortical parcel IDs 1–74.
ROI_LONG_NAMES = {
    "G_and_S_frontomargin": "Fronto-marginal gyrus (of Wernicke) and sulcus",
    "G_and_S_occipital_inf": "Inferior occipital gyrus (O3) and sulcus",
    "G_and_S_paracentral": "Paracentral lobule and sulcus",
    "G_and_S_subcentral": "Subcentral gyrus (central operculum) and sulci",
    "G_and_S_transv_frontopol": "Transverse frontopolar gyri and sulci",
    "G_and_S_cingul-Ant": (
        "Anterior part of the cingulate gyrus and sulcus (ACC)"
    ),
    "G_and_S_cingul-Mid-Ant": (
        "Middle-anterior part of the cingulate gyrus and sulcus (aMCC)"
    ),
    "G_and_S_cingul-Mid-Post": (
        "Middle-posterior part of the cingulate gyrus and sulcus (pMCC)"
    ),
    "G_cingul-Post-dorsal": (
        "Posterior-dorsal part of the cingulate gyrus (dPCC)"
    ),
    "G_cingul-Post-ventral": (
        "Posterior-ventral part of the cingulate gyrus (vPCC, isthmus of the "
        "cingulate gyrus)"
    ),
    "G_cuneus": "Cuneus (O6)",
    "G_front_inf-Opercular": "Opercular part of the inferior frontal gyrus",
    "G_front_inf-Orbital": "Orbital part of the inferior frontal gyrus",
    "G_front_inf-Triangul": "Triangular part of the inferior frontal gyrus",
    "G_front_middle": "Middle frontal gyrus (F2)",
    "G_front_sup": "Superior frontal gyrus (F1)",
    "G_Ins_lg_and_S_cent_ins": (
        "Long insular gyrus and central sulcus of the insula"
    ),
    "G_insular_short": "Short insular gyri",
    "G_occipital_middle": "Middle occipital gyrus (O2, lateral occipital gyrus)",
    "G_occipital_sup": "Superior occipital gyrus (O1)",
    "G_oc-temp_lat-fusifor": (
        "Lateral occipito-temporal gyrus (fusiform gyrus, O4-T4)"
    ),
    "G_oc-temp_med-Lingual": (
        "Lingual gyrus, lingual part of the medial occipito-temporal gyrus (O5)"
    ),
    "G_oc-temp_med-Parahip": (
        "Parahippocampal gyrus, parahippocampal part of the medial "
        "occipito-temporal gyrus (T5)"
    ),
    "G_orbital": "Orbital gyri",
    "G_pariet_inf-Angular": "Angular gyrus",
    "G_pariet_inf-Supramar": "Supramarginal gyrus",
    "G_parietal_sup": "Superior parietal lobule (lateral part of P1)",
    "G_postcentral": "Postcentral gyrus",
    "G_precentral": "Precentral gyrus",
    "G_precuneus": "Precuneus (medial part of P1)",
    "G_rectus": "Straight gyrus (gyrus rectus)",
    "G_subcallosal": "Subcallosal area, subcallosal gyrus",
    "G_temp_sup-G_T_transv": (
        "Anterior transverse temporal gyrus (of Heschl)"
    ),
    "G_temp_sup-Lateral": "Lateral aspect of the superior temporal gyrus",
    "G_temp_sup-Plan_polar": "Planum polare of the superior temporal gyrus",
    "G_temp_sup-Plan_tempo": (
        "Planum temporale or temporal plane of the superior temporal gyrus"
    ),
    "G_temporal_inf": "Inferior temporal gyrus (T3)",
    "G_temporal_middle": "Middle temporal gyrus (T2)",
    "Lat_Fis-ant-Horizont": (
        "Horizontal ramus of the anterior segment of the lateral sulcus "
        "(or fissure)"
    ),
    "Lat_Fis-ant-Vertical": (
        "Vertical ramus of the anterior segment of the lateral sulcus "
        "(or fissure)"
    ),
    "Lat_Fis-post": (
        "Posterior ramus (or segment) of the lateral sulcus (or fissure)"
    ),
    "Pole_occipital": "Occipital pole",
    "Pole_temporal": "Temporal pole",
    "S_calcarine": "Calcarine sulcus",
    "S_central": "Central sulcus (Rolando's fissure)",
    "S_cingul-Marginalis": "Marginal branch (or part) of the cingulate sulcus",
    "S_circular_insula_ant": (
        "Anterior segment of the circular sulcus of the insula"
    ),
    "S_circular_insula_inf": (
        "Inferior segment of the circular sulcus of the insula"
    ),
    "S_circular_insula_sup": (
        "Superior segment of the circular sulcus of the insula"
    ),
    "S_collat_transv_ant": "Anterior transverse collateral sulcus",
    "S_collat_transv_post": "Posterior transverse collateral sulcus",
    "S_front_inf": "Inferior frontal sulcus",
    "S_front_middle": "Middle frontal sulcus",
    "S_front_sup": "Superior frontal sulcus",
    "S_interm_prim-Jensen": "Sulcus intermedius primus (of Jensen)",
    "S_intrapariet_and_P_trans": (
        "Intraparietal sulcus (interparietal sulcus) and transverse parietal "
        "sulci"
    ),
    "S_oc_middle_and_Lunatus": "Middle occipital sulcus and lunatus sulcus",
    "S_oc_sup_and_transversal": (
        "Superior occipital sulcus and transverse occipital sulcus"
    ),
    "S_occipital_ant": (
        "Anterior occipital sulcus and preoccipital notch "
        "(temporo-occipital incisure)"
    ),
    "S_oc-temp_lat": "Lateral occipito-temporal sulcus",
    "S_oc-temp_med_and_Lingual": (
        "Medial occipito-temporal sulcus (collateral sulcus) and lingual sulcus"
    ),
    "S_orbital_lateral": "Lateral orbital sulcus",
    "S_orbital_med-olfact": "Medial orbital sulcus (olfactory sulcus)",
    "S_orbital-H_Shaped": "Orbital sulci (H-shaped sulci)",
    "S_parieto_occipital": "Parieto-occipital sulcus (or fissure)",
    "S_pericallosal": "Pericallosal sulcus (sulcus of the corpus callosum)",
    "S_postcentral": "Postcentral sulcus",
    "S_precentral-inf-part": "Inferior part of the precentral sulcus",
    "S_precentral-sup-part": "Superior part of the precentral sulcus",
    "S_suborbital": (
        "Suborbital sulcus (sulcus rostrales, supraorbital sulcus)"
    ),
    "S_subparietal": "Subparietal sulcus",
    "S_temporal_inf": "Inferior temporal sulcus",
    "S_temporal_sup": "Superior temporal sulcus (parallel sulcus)",
    "S_temporal_transverse": "Transverse temporal sulcus",
}
DESTRIEUX_ROIS = tuple(ROI_LONG_NAMES)
THEORY_ROIS = frozenset(GNW_roi_list).union(
    IIT_roi_list, IIT_extended_roi_list, IIT_excluded_roi_list
)
DESTRIEUX_URL = (
    "https://raw.githubusercontent.com/canlab/Neuroimaging_Pattern_Masks/"
    "master/Atlases_and_parcellations/2009_destrieux/"
)
# Pin CANlab's 3D label image, not the 150-channel probability NIfTI.
DESTRIEUX_HASHES = {
    ".hdr": "8c5d610cea1f0d475194153fe32f1cdefdc2053d318a5cef32cad28dba4e103d",
    ".img": "7d225c81743b2114ae834cd42cbf5f18390b753ae482686c87e288856dce1ce5",
}

# Diedrichsen et al. (2009), lobules only, distributed in the FEAT template.
# The original atl-Anatom_space-MNI_dseg.nii uses a different MNI template.
CEREBELLAR_URL = (
    "https://raw.githubusercontent.com/anniegbryant/subcortex_visualization/"
    "v1.3.0/atlas_info/MNI152NLin2009cAsym/SUIT_cerebellar_lobule/"
    "SUIT_cerebellar_lobule.nii.gz"
)
CEREBELLAR_SHA256 = "d11c877ba64921f1d5ed92183783a2acbeee47004f7ec6b906aaa14418de170c"
# Short names from Diedrichsen_2009/atl-Anatom.tsv, indexed by SUIT ID.
CEREBELLAR_LABELS = (
    None,
    ("Left_I_IV", "left lobules I–IV"),
    ("Right_I_IV", "right lobules I–IV"),
    ("Left_V", "left lobule V"),
    ("Right_V", "right lobule V"),
    ("Left_VI", "left lobule VI"),
    ("Vermis_VI", "vermis VI"),
    ("Right_VI", "right lobule VI"),
    ("Left_CrusI", "left Crus I"),
    ("Vermis_CrusI", "vermis Crus I"),
    ("Right_CrusI", "right Crus I"),
    ("Left_CrusII", "left Crus II"),
    ("Vermis_CrusII", "vermis Crus II"),
    ("Right_CrusII", "right Crus II"),
    ("Left_VIIb", "left lobule VIIb"),
    ("Vermis_VIIb", "vermis VIIb"),
    ("Right_VIIb", "right lobule VIIb"),
    ("Left_VIIIa", "left lobule VIIIa"),
    ("Vermis_VIIIa", "vermis VIIIa"),
    ("Right_VIIIa", "right lobule VIIIa"),
    ("Left_VIIIb", "left lobule VIIIb"),
    ("Vermis_VIIIb", "vermis VIIIb"),
    ("Right_VIIIb", "right lobule VIIIb"),
    ("Left_IX", "left lobule IX"),
    ("Vermis_IX", "vermis IX"),
    ("Right_IX", "right lobule IX"),
    ("Left_X", "left lobule X"),
    ("Vermis_X", "vermis X"),
    ("Right_X", "right lobule X"),
)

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


_FEAT_FILE_RE = re.compile(r"^set feat_files\((\d+)\)")
_FMRI_MULTIPLE_RE = re.compile(r"^set fmri\(multiple\)\s+(\d+)")
_FMRI_NPTS_RE = re.compile(r"^set fmri\(npts\)\s+(\d+)")
_FMRI_LEVEL_RE = re.compile(r"^set fmri\(level\)\s+(\d+)")


def _gfeat_dir(nifti: Path) -> Path | None:
    for parent in (nifti.parent, *nifti.parents):
        if parent.name.endswith(".gfeat") and parent.is_dir():
            return parent
    return None


def _n_from_gfeat_design(gfeat: Path) -> int | None:
    """Count 3rd-level inputs in the gfeat design.fsf (not cope1.feat)."""
    fsf = gfeat / "design.fsf"
    if not fsf.is_file():
        return None
    feat_ids: list[int] = []
    multiple: int | None = None
    npts: int | None = None
    level: int | None = None
    for line in fsf.read_text(encoding="utf-8", errors="replace").splitlines():
        stripped = line.strip()
        match = _FEAT_FILE_RE.match(stripped)
        if match:
            feat_ids.append(int(match.group(1)))
            continue
        match = _FMRI_MULTIPLE_RE.match(stripped)
        if match:
            multiple = int(match.group(1))
            continue
        match = _FMRI_NPTS_RE.match(stripped)
        if match:
            npts = int(match.group(1))
            continue
        match = _FMRI_LEVEL_RE.match(stripped)
        if match:
            level = int(match.group(1))
    if feat_ids:
        return len(set(feat_ids))
    if level == 2 and multiple is not None:
        return multiple
    if level == 2 and npts is not None:
        return npts
    return None


def _n_from_design_mat(gfeat: Path) -> int | None:
    mat = gfeat / "design.mat"
    if not mat.is_file():
        return None
    for line in mat.read_text(encoding="utf-8", errors="replace").splitlines():
        if line.startswith("/NumPoints"):
            try:
                return int(line.split()[-1])
            except ValueError:
                return None
    return None


def group_n_from_thresh(nifti: Path) -> int | None:
    """Subject count that entered the 3rd-level gfeat for this thresh map."""
    gfeat = _gfeat_dir(nifti)
    if gfeat is None:
        return None
    n = _n_from_gfeat_design(gfeat)
    if n is not None and n > 1:
        return n
    n = _n_from_design_mat(gfeat)
    if n is not None and n > 1:
        return n
    match = re.match(r"N(\d+)_", gfeat.name)
    if match:
        n = int(match.group(1))
        if n > 1:
            return n
    return None


def format_group_n(n_nogo: int | None, n_dat: int | None) -> str:
    parts = []
    if n_nogo is not None:
        parts.append(f"AT-seen-no-go n = {n_nogo}")
    if n_dat is not None:
        parts.append(f"dAT-seen n = {n_dat}")
    return ", ".join(parts) if parts else "n unknown"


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


def _nogo_medial_dat_lh_meshes(
    nifti_nogo: Path,
    nifti_dat: Path,
    *,
    cmap,
    vmin: float,
    vmax: float,
    subjects_dir: Path,
) -> tuple[list, list]:
    """Project the volumes once for both the plain and outlined figures."""
    common_nogo = _mesh_kwargs(
        nifti_nogo, cmap=cmap, vmin=vmin, vmax=vmax, subjects_dir=subjects_dir
    )
    common_dat = _mesh_kwargs(
        nifti_dat, cmap=cmap, vmin=vmin, vmax=vmax, subjects_dir=subjects_dir
    )
    mesh_nogo_lh = plot_brain(hemi="lh", **common_nogo)
    mesh_nogo_rh = plot_brain(hemi="rh", **common_nogo)
    mesh_dat_lh = plot_brain(hemi="lh", **common_dat)

    meshes = [
        (mesh_nogo_lh, "lh", "medial"),
        (mesh_nogo_rh, "rh", "medial"),
        (mesh_dat_lh, "lh", "lateral"),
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
    return meshes, specs


def _render_panels(meshes, dpi, outline_linewidth=0.55, parcel_labels=None):
    return [
        _render_mesh_panel_rgba(
            mesh["vertices"],
            mesh["faces"],
            mesh["face_colors"],
            VIEW_STRINGS[hemi][view],
            dpi=dpi,
            outline_edges=mesh.get("outline_edges"),
            outline_linewidth=outline_linewidth,
            parcel_labels=None if parcel_labels is None else parcel_labels[hemi],
        )
        for mesh, hemi, view in meshes
    ]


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
    meshes, specs = _nogo_medial_dat_lh_meshes(
        nifti_nogo,
        nifti_dat,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        subjects_dir=subjects_dir,
    )
    panel_dpi = max(int(dpi), 300)
    panels = _render_panels(meshes, panel_dpi)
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


def _destrieux_vertex_ids(annot: Path) -> np.ndarray:
    """Map annotation names to Table 1 IDs; FreeSurfer inserts Medial_wall at 42."""
    labels, _, names = nib.freesurfer.read_annot(str(annot))
    numbers = {roi: i for i, roi in enumerate(DESTRIEUX_ROIS, start=1)}
    # Some annotation versions abbreviate "_and_" as "&".
    lookup = np.zeros(len(names) + 1, dtype=np.uint8)
    for index, name in enumerate(names):
        roi = name.decode().replace("&", "_and_")
        if roi in numbers:
            lookup[index] = numbers[roi]
        elif roi.lower() not in ("unknown", "medial_wall", "???"):
            print(f"WARN: unrecognized Destrieux label {roi} in {annot}", file=sys.stderr)
    # NiBabel uses -1 for unlabeled vertices; the last lookup entry stays zero.
    return lookup[labels]


def _surface_labels(subjects_dir: Path) -> dict[str, np.ndarray] | None:
    labels = {}
    for hemi in ("lh", "rh"):
        annot = subjects_dir / "fsaverage" / "label" / f"{hemi}.aparc.a2009s.annot"
        if not annot.is_file():
            print(f"WARN: surface parcels unavailable; missing {annot}", file=sys.stderr)
            return None
        labels[hemi] = _destrieux_vertex_ids(annot)
    return labels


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
    seed: str = DEFAULT_SEED,
    destrieux_atlas: Path | None = None,
    cerebellar_atlas: Path | None = None,
) -> None:
    """2×2: AT-seen-no-go medials on top; colorbar BL; dAT-seen lh lateral BR."""
    save_file.parent.mkdir(parents=True, exist_ok=True)
    meshes, specs = _nogo_medial_dat_lh_meshes(
        nifti_nogo,
        nifti_dat,
        cmap=cmap,
        vmin=vmin,
        vmax=vmax,
        subjects_dir=subjects_dir,
    )
    panel_dpi = max(int(dpi), 300)
    _save_2x2(meshes, specs, panel_dpi, save_file, seed)
    parcel_labels = _surface_labels(subjects_dir)
    write_2x2_legend(
        save_file,
        seed=seed,
        vmin=vmin,
        vmax=vmax,
        nifti_nogo=nifti_nogo,
        nifti_dat=nifti_dat,
        subjects_dir=subjects_dir,
        parcel_labels=parcel_labels,
        destrieux_atlas=destrieux_atlas,
        cerebellar_atlas=cerebellar_atlas,
    )
    if parcel_labels is None:
        return
    outlined = save_file.with_name(f"{save_file.stem}_destrieux{save_file.suffix}")
    print(f">> {outlined.name}  (cyan: Destrieux, IDs 1–74; black: clusters)")
    _save_2x2(meshes, specs, panel_dpi, outlined, seed, parcel_labels)


def _save_2x2(meshes, specs, panel_dpi, save_file, seed, parcel_labels=None):
    panels = _render_panels(
        meshes, panel_dpi, outline_linewidth=0.35, parcel_labels=parcel_labels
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
                "title": f"AT-seen-no-go {seed}",
                "rect": layout["a"],
            },
            {
                "letter": "b",
                "title": f"dAT-seen {seed}",
                "rect": layout["b"],
            },
        ],
    )
    plt_close()


def _masks_dir() -> Path:
    return Path(
        os.environ.get(
            "MASKS_PATH",
            str(BIDS_ROOT / "derivatives" / "masks" / "ICBM2009c_asym_nlin"),
        )
    )


def _find_mask(roi: str, masks_dir: Path) -> Path | None:
    preferred = sorted(masks_dir.glob(f"*bh_{roi}_space-*.nii.gz"))
    if preferred:
        return preferred[0]
    matches = []
    for p in masks_dir.glob("*.nii.gz"):
        stem = p.name
        if f"_{roi}_" in stem or stem.startswith(f"{roi}_") or f"_{roi}." in stem:
            matches.append(p)
    if len(matches) == 1:
        return matches[0]
    if len(matches) > 1:
        bh = [m for m in matches if "_bh_" in m.name]
        return sorted(bh or matches)[0]
    return None


def _roi_membership_heading(roi: str) -> str:
    bits = []
    if roi in GNW_roi_list:
        bits.append("GNW")
    if roi in IIT_roi_list:
        bits.append("IIT")
    elif roi in IIT_extended_roi_list:
        bits.append("IIT-extended (not in IIT core ROI list)")
    if roi in IIT_excluded_roi_list:
        bits.append("IIT-excluded")
    return (
        "; ".join(bits)
        if bits
        else "Destrieux (not in GNW / IIT / IIT-extended)"
    )


def _roi_summary_csv_candidates(condition: str, seed: str) -> list[Path]:
    native = f"{seed}_thresh_zstat1_roi_summary.csv"
    fetched = f"{condition}_{seed}_thresh_pref_gt_nonpref_roi_summary.csv"
    roots = [
        BIDS_ROOT / "derivatives" / "gppi" / condition,
        CODE_ROOT / "derivatives" / condition,
        CODE_ROOT / "derivatives" / "gppi" / condition,
    ]
    out: list[Path] = []
    for root in roots:
        out.append(root / native)
        out.append(root / "14_freq_tables" / fetched)
        out.append(root / fetched)
    return out


def _hits_from_roi_csv(path: Path) -> tuple[list[tuple[str, int]], int | None]:
    hits: list[tuple[str, int]] = []
    n_mask: int | None = None
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            roi = (row.get("roi") or "").strip()
            try:
                n_sig = int(float(row.get("n_sig") or 0))
            except ValueError:
                continue
            if roi == "analysis_mask":
                n_mask = n_sig
                continue
            if n_sig > 0 and roi in DESTRIEUX_ROIS:
                hits.append((roi, n_sig))
    return hits, n_mask


def _study_mask_union(image) -> np.ndarray | None:
    """Boolean union of available Destrieux study masks on the FEAT grid."""
    masks_dir = _masks_dir()
    if not masks_dir.is_dir():
        return None
    covered = np.zeros(image.shape, dtype=bool)
    n_checked = 0
    for roi in DESTRIEUX_ROIS:
        mask_path = _find_mask(roi, masks_dir)
        if mask_path is None:
            continue
        mask_img = nib.load(str(mask_path))
        if mask_img.shape != image.shape or not np.allclose(
            mask_img.affine, image.affine
        ):
            print(f"WARN: skipping misaligned study mask {mask_path}", file=sys.stderr)
            continue
        covered |= mask_img.get_fdata() != 0
        n_checked += 1
    return covered if n_checked else None


def _hits_from_nifti(nifti: Path) -> tuple[list[tuple[str, int]], int | None]:
    if not nifti.is_file():
        return [], None
    image = nib.load(str(nifti))
    data = image.get_fdata()
    sig = np.isfinite(data) & (data != 0)
    n_mask = int(np.sum(sig))
    masks_dir = _masks_dir()
    if not masks_dir.is_dir():
        return [], None
    hits: list[tuple[str, int]] = []
    n_checked = 0
    for roi in DESTRIEUX_ROIS:
        mask_path = _find_mask(roi, masks_dir)
        if mask_path is None:
            continue
        mask_img = nib.load(str(mask_path))
        if mask_img.shape != sig.shape or not np.allclose(mask_img.affine, image.affine):
            print(f"WARN: skipping misaligned study mask {mask_path}", file=sys.stderr)
            continue
        mask = mask_img.get_fdata() != 0
        n_checked += 1
        n_sig = int(np.sum(mask & sig))
        if n_sig > 0:
            hits.append((roi, n_sig))
    if n_checked == 0:
        return [], None
    return hits, n_mask


def cluster_roi_hits(
    condition: str, seed: str, nifti: Path
) -> tuple[list[tuple[str, int]], int | None]:
    if _masks_dir().is_dir() and nifti.is_file():
        hits, n_mask = _hits_from_nifti(nifti)
        if hits or n_mask is not None:
            return hits, n_mask
    for path in _roi_summary_csv_candidates(condition, seed):
        if path.is_file():
            return _hits_from_roi_csv(path)
    return [], None


def outside_study_mask_parcels(
    nifti: Path, atlas
) -> dict[int, int] | None:
    """CANlab labels outside the study mask union; 0 denotes unlabeled voxels."""
    if atlas is None or not nifti.is_file():
        return None
    image = nib.load(str(nifti))
    data = image.get_fdata()
    sig = np.isfinite(data) & (data != 0)
    if not np.any(sig):
        return {}
    covered = _study_mask_union(image)
    if covered is None:
        # A step-14 summary alone cannot identify which voxels are outside.
        return None
    leftover = sig & ~covered
    if not np.any(leftover):
        return {}
    volume = np.asarray(
        resample_from_to(atlas, (image.shape, image.affine), order=0).dataobj,
        dtype=np.uint8,
    )
    ids, counts = np.unique(volume[leftover], return_counts=True)
    return dict(zip(ids.tolist(), counts.tolist()))


def _parcel_label(
    short: str, long_name: str, atlas: str, rid: int, *, include_short: bool = True
) -> str:
    prefix = f"{short}, " if include_short else ""
    return f"{long_name} [{prefix}{atlas} ID {rid}]"


def _destrieux_label(rid: int, *, include_short: bool = True) -> str:
    roi = DESTRIEUX_ROIS[rid - 1]
    return _parcel_label(roi, ROI_LONG_NAMES[roi], "Destrieux", rid, include_short=include_short)


def _join_roi_names(names: list[str]) -> str:
    if not names:
        return ""
    if len(names) == 1:
        return names[0]
    if len(names) == 2:
        return f"{names[0]} and {names[1]}"
    return "; ".join(names[:-1]) + f"; and {names[-1]}"


def _format_outside_study_masks(outside: dict[int, int], listed: set[str]) -> str:
    # The atlas and study masks can assign different boundaries to the same ROI.
    # Keep those voxels in the accounting without listing the parcel twice.
    excluded = THEORY_ROIS | listed
    additional = {
        rid: count for rid, count in outside.items()
        if rid and DESTRIEUX_ROIS[rid - 1] not in excluded
    }
    unlabeled = outside.get(0, 0)
    known = sum(outside.values()) - sum(additional.values()) - unlabeled
    parts = []
    if additional:
        parts.append(_format_cluster_roi_list(additional))
    if known:
        parts.append(f"theory or previously listed parcels: {known}")
    if unlabeled:
        parts.append(f"unlabeled: {unlabeled}")
    if not parts:
        return ""
    return "\nOutside the study ROI masks (CANlab voxel counts): " + "; ".join(parts) + "."


def format_cluster_roi_sentence(
    hits: list[tuple[str, int]],
    n_mask: int | None,
    outside: dict[int, int] | None = None,
) -> str:
    if not hits:
        if n_mask is None:
            return (
                "ROI membership could not be determined (missing Destrieux "
                "masks and step-14 ROI table)."
            )
        if n_mask == 0:
            return "No cluster voxels in the map."
        return "No overlap with the available study ROI masks." + _format_outside_study_masks(
            outside or {}, set()
        )

    grouped: OrderedDict[str, list[str]] = OrderedDict()
    for roi, _n in hits:
        grouped.setdefault(_roi_membership_heading(roi), []).append(
            _destrieux_label(DESTRIEUX_ROIS.index(roi) + 1)
        )

    parts = [
        f"{heading}: {_join_roi_names(rois)}"
        for heading, rois in grouped.items()
    ]
    sentence = "Clusters overlap " + ".\n".join(parts) + "."
    if outside is not None:
        sentence += _format_outside_study_masks(outside, {roi for roi, _ in hits})
    elif n_mask is not None and n_mask > sum(n for _, n in hits):
        sentence += "\nParcel labels outside the study ROI masks are unavailable."
    return sentence


def _voxel_volume_mm3(img) -> float:
    zooms = img.header.get_zooms()[:3]
    return float(abs(zooms[0] * zooms[1] * zooms[2]))


def _fmt_cluster_p(p: float) -> str:
    if p < 0.001:
        return "p < 0.001"
    return f"p = {p:.3f}"


def _col_idx(cols: list[str], exact: str) -> int | None:
    want = exact.strip().lower()
    for i, c in enumerate(cols):
        if c.strip().lower() == want:
            return i
    return None


def _zmax_xyz_cols(cols: list[str]) -> tuple[int | None, int | None, int | None, bool]:
    names = [c.strip().lower() for c in cols]
    xyz: list[int | None] = [None, None, None]
    in_mm = False
    for i, name in enumerate(names):
        if not name.startswith("z-max "):
            continue
        if "(mm)" in name:
            in_mm = True
        if " x " in f" {name} " or name.startswith("z-max x"):
            xyz[0] = i
        elif name.startswith("z-max y"):
            xyz[1] = i
        elif name.startswith("z-max z"):
            xyz[2] = i
    return xyz[0], xyz[1], xyz[2], in_mm


def _parse_feat_cluster_table(path: Path) -> list[dict]:
    lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        return []
    delim = "\t" if "\t" in lines[0] else None
    if delim is None:
        return []
    cols = [c.strip() for c in lines[0].split("\t")]
    i_idx = _col_idx(cols, "Cluster Index")
    i_k = _col_idx(cols, "Voxels")
    i_p = _col_idx(cols, "P")
    i_z = _col_idx(cols, "Z-MAX")
    i_x, i_y, i_zcoord, in_mm = _zmax_xyz_cols(cols)
    if None in (i_k, i_z, i_x, i_y, i_zcoord):
        return []
    out: list[dict] = []
    for line in lines[1:]:
        row = [c.strip() for c in line.split("\t")]
        if len(row) <= max(i_k, i_z, i_x, i_y, i_zcoord):
            continue
        try:
            k = int(float(row[i_k]))
            zmax = float(row[i_z])
            xyz = (
                float(row[i_x]),
                float(row[i_y]),
                float(row[i_zcoord]),
            )
        except ValueError:
            continue
        rec: dict = {
            "index": int(float(row[i_idx])) if i_idx is not None else len(out) + 1,
            "n_voxels": k,
            "zmax": zmax,
            "xyz": xyz,
            "xyz_is_mm": in_mm,
            "p": None,
        }
        if i_p is not None and i_p < len(row) and row[i_p] != "":
            try:
                rec["p"] = float(row[i_p])
            except ValueError:
                pass
        out.append(rec)
    return out


def _cluster_index_volume(nifti: Path, image) -> np.ndarray | None:
    """Keep FEAT's cluster IDs; never pool disconnected clusters into one."""
    mask_path = nifti.parent / "cluster_mask_zstat1.nii.gz"
    if not mask_path.is_file():
        return None
    mask = nib.load(str(mask_path))
    if mask.shape != image.shape or not np.allclose(mask.affine, image.affine):
        raise ValueError(f"Cluster mask is not on the threshold map grid: {mask_path}")
    return np.rint(mask.get_fdata()).astype(np.int32)


def _clusters_from_mask(labels: np.ndarray, z: np.ndarray) -> list[dict]:
    out: list[dict] = []
    for cid in np.unique(labels[labels > 0]):
        sel = labels == cid
        k = int(np.sum(sel))
        if k == 0:
            continue
        z_sel = np.where(sel, z, -np.inf)
        flat = int(np.argmax(z_sel))
        ijk = tuple(int(v) for v in np.unravel_index(flat, z.shape))
        out.append(
            {
                "index": cid,
                "n_voxels": k,
                "zmax": float(z[ijk]),
                "xyz": (float(ijk[0]), float(ijk[1]), float(ijk[2])),
                "xyz_is_mm": False,
                "p": None,
            }
        )
    out.sort(key=lambda r: (-r["n_voxels"], r["index"]))
    return out


def _load_destrieux_volume(path: Path | None) -> nib.Nifti1Image | None:
    """Use the CANlab fMRIPrep20 hard labels already in MNI152NLin2009cAsym."""
    if path is None:
        path = pooch.os_cache("cogitate") / "destrieux" / "destrieux_fmriprep20_atlas_regions.img"
        try:
            for ext, digest in DESTRIEUX_HASHES.items():
                name = path.with_suffix(ext).name
                pooch.retrieve(
                    url=DESTRIEUX_URL + name,
                    known_hash="sha256:" + digest,
                    path=path.parent,
                    fname=name,
                )
        except (OSError, ValueError) as exc:
            print(
                f"WARN: CANlab volume unavailable: {exc}. "
                "Supply --destrieux-atlas for offline use.",
                file=sys.stderr,
            )
            return None
    else:
        if path.suffix != ".img":
            raise ValueError("--destrieux-atlas requires the CANlab .img and adjacent .hdr")
        for ext, digest in DESTRIEUX_HASHES.items():
            part = path.with_suffix(ext)
            if pooch.file_hash(str(part)) != digest:
                raise ValueError(f"Expected unmodified CANlab fMRIPrep20 atlas: {part}")
    image = nib.load(str(path))
    # CANlab destrieux_labels.csv: rows 1–74 left, 75–148 right, in Table 1
    # order without Medial_wall. Zero is background in both representations.
    ids = np.asarray(image.dataobj, dtype=np.uint8)
    ids[ids > 74] -= 74
    return nib.Nifti1Image(ids, image.affine)


def _load_cerebellar_volume(path: Path | None) -> nib.Nifti1Image | None:
    if path is None:
        try:
            path = pooch.retrieve(
                url=CEREBELLAR_URL,
                known_hash="sha256:" + CEREBELLAR_SHA256,
                path=pooch.os_cache("cogitate") / "cerebellum",
                fname="SUIT_cerebellar_lobule.nii.gz",
            )
        except (OSError, ValueError) as exc:
            print(
                f"WARN: SUIT cerebellar labels unavailable: {exc}. "
                "Supply --cerebellar-atlas for offline use.",
                file=sys.stderr,
            )
            return None
    elif pooch.file_hash(str(path)) != CEREBELLAR_SHA256:
        raise ValueError(f"Expected the MNI152NLin2009cAsym SUIT atlas from {CEREBELLAR_URL}")
    return nib.load(str(path))


def _cerebellar_id(atlas, mni) -> int | None:
    """Sample the reported whole-cluster peak, without searching nearby voxels."""
    ijk = np.rint(nib.affines.apply_affine(np.linalg.inv(atlas.affine), mni)).astype(int)
    if np.any(ijk < 0) or np.any(ijk >= atlas.shape):
        return None
    # The scaled uint8 image represents integer labels approximately (e.g. 1.976 ≈ 2).
    return round(float(atlas.dataobj[tuple(ijk)])) or None


def _label_counts(ids: np.ndarray) -> dict[int, int]:
    counts = np.bincount(ids)
    return {int(i): int(counts[i]) for i in np.flatnonzero(counts) if i != 0}


def _surface_counts(cluster, subjects_dir: Path, parcel_labels: dict) -> dict[int, int]:
    """Project each cluster separately: interpolating integer cluster IDs mixes them."""
    hits = []
    for hemi in ("lh", "rh"):
        pial = subjects_dir / "fsaverage" / "surf" / f"{hemi}.pial"
        # Match plot_brain's pial sampling and > 0 threshold, before face coloring.
        values = vol_to_surf(cluster, str(pial), interpolation="linear")
        ids = parcel_labels[hemi]
        if ids.shape != values.shape:
            raise ValueError(f"Annotation and pial vertex counts differ for {pial}")
        hits.append(ids[np.isfinite(values) & (values > 0)])
    return _label_counts(np.concatenate(hits))


def feat_clusters(
    nifti: Path, atlas, subjects_dir: Path, parcel_labels, cerebellum=None
) -> list[dict]:
    """Keep FEAT inference intact; restrict only the additional descriptive peak."""
    if not nifti.is_file():
        return []
    z_img = nib.load(str(nifti))
    z = np.asanyarray(z_img.get_fdata(), dtype=np.float64)
    vol = _voxel_volume_mm3(z_img)
    affine = z_img.affine
    sig = np.isfinite(z) & (z > 0)
    if not np.any(sig):
        return []
    labels = _cluster_index_volume(nifti, z_img)
    if labels is None:
        print(
            "WARN: parcel comparison unavailable; missing cluster_mask_zstat1.nii.gz "
            f"in {nifti.parent}",
            file=sys.stderr,
        )
    elif not np.array_equal(labels > 0, sig):
        raise ValueError(f"FEAT cluster mask and thresholded voxels disagree: {nifti}")
    # Group FEAT writes the standard-space table; the index mask has no p-values.
    for name in ("cluster_zstat1_std.txt", "cluster_zstat1.txt"):
        table = nifti.parent / name
        if table.is_file():
            raw = _parse_feat_cluster_table(table)
            if raw:
                break
    else:
        if labels is None:
            raise ValueError(f"Missing both the FEAT cluster table and index mask for {nifti}")
        raw = _clusters_from_mask(labels, z)
    sizes = {rec["index"]: rec["n_voxels"] for rec in raw}
    if labels is not None and _label_counts(labels[sig]) != sizes:
        raise ValueError(f"FEAT table and mask cluster IDs or sizes disagree: {nifti}")
    if any(rec["p"] is None for rec in raw):
        print(f"WARN: missing cluster-corrected p-values in {nifti.parent}", file=sys.stderr)
    volume = None
    if atlas is not None:
        # Same anatomical template; change only the sampling grid, never blend IDs.
        aligned = resample_from_to(atlas, (z.shape, affine), order=0)
        volume = np.asarray(aligned.dataobj, dtype=np.uint8)
    out: list[dict] = []
    for rec in raw:
        x, y, zz = rec["xyz"]
        if rec["xyz_is_mm"]:
            mni = (x, y, zz)
            ijk = tuple(
                int(round(v))
                for v in nib.affines.apply_affine(np.linalg.inv(affine), mni)
            )
        else:
            ijk = (int(round(x)), int(round(y)), int(round(zz)))
            mni = tuple(float(v) for v in nib.affines.apply_affine(affine, ijk))
        peak = None
        if volume is not None and all(0 <= v < n for v, n in zip(ijk, z.shape)):
            peak = int(volume[ijk])
        cortical_peak = None
        voxels = vertices = None
        if labels is not None:
            selected = labels == rec["index"]
            if volume is not None:
                voxels = _label_counts(volume[selected])
                if voxels:
                    eligible = selected & (volume > 0) & sig
                    flat = np.argmax(np.where(eligible, z, -np.inf))
                    pos = np.unravel_index(flat, z.shape)
                    cortical_peak = (
                        float(z[pos]),
                        nib.affines.apply_affine(affine, pos),
                        int(volume[pos]),
                    )
            if parcel_labels is not None:
                cluster = nib.Nifti1Image(np.where(selected, z, 0.0), affine)
                vertices = _surface_counts(cluster, subjects_dir, parcel_labels)
        out.append(
            {
                "index": rec["index"],
                "n_voxels": rec["n_voxels"],
                "mm3": rec["n_voxels"] * vol,
                "p": rec["p"],
                "zmax": rec["zmax"],
                "mni": mni,
                "peak_id": peak,
                "cerebellar_id": (
                    _cerebellar_id(cerebellum, mni) if cerebellum is not None else None
                ),
                "cortical_peak": cortical_peak,
                "voxels": voxels,
                "vertices": vertices,
            }
        )
    return out


def _peak_location(zmax, mni) -> str:
    coords = ", ".join(f"{v:.2f}".rstrip("0").rstrip(".") for v in mni)
    return f"z = {zmax:.2f} at MNI ({coords})"


def _whole_cluster_peak(c: dict, *, include_short: bool = True) -> str:
    peak = _peak_location(c["zmax"], c["mni"])
    rid = c["cerebellar_id"]
    if rid:
        label = _parcel_label(*CEREBELLAR_LABELS[rid], "SUIT", rid, include_short=include_short)
        return f"{peak} in the cerebellum ({label})"
    if c["peak_id"] is None:
        return f"{peak}; volumetric peak label unavailable"
    if c["peak_id"]:
        return f"{peak} in {_destrieux_label(c['peak_id'], include_short=include_short)}"
    return f"{peak}; peak outside the Destrieux cortical parcels"


def _format_one_cluster(c: dict) -> str:
    text = (
        f"k = {c['n_voxels']} voxels ({c['mm3']:.0f} mm³)"
    )
    if c["p"] is not None:
        text += f"; {_fmt_cluster_p(c['p'])}"
    return f"{text}; whole-cluster peak {_whole_cluster_peak(c)}"


def _format_cortical_peaks(clusters: list[dict]) -> str:
    if not clusters:
        return "no clusters."
    lines = []
    for cluster in clusters:
        if cluster["voxels"] is None:
            detail = "unavailable (missing atlas or cluster mask)"
        elif cluster["cortical_peak"] is None:
            detail = "no voxels in Destrieux parcels"
        else:
            zmax, mni, rid = cluster["cortical_peak"]
            detail = f"{_peak_location(zmax, mni)} in {_destrieux_label(rid)}"
        lines.append(f"Cluster {cluster['index']}: {detail}.")
    return "\n".join(lines)


def format_cluster_stats_clause(clusters: list[dict]) -> str:
    n = len(clusters)
    if n == 0:
        return "no clusters."
    noun = "1 cluster" if n == 1 else f"{n} clusters"
    bits = [_format_one_cluster(c) for c in clusters]
    if n == 1:
        return f"{noun}: {bits[0]}."
    numbered = []
    for c, bit in zip(clusters, bits):
        numbered.append(f"Cluster {c['index']}: {bit}.")
    return f"{noun}.\n" + "\n".join(numbered)


def _format_cluster_roi_list(hits: dict[int, int] | None) -> str:
    if hits is None:
        return "unavailable"
    if not hits:
        return "no labeled overlap"
    return "; ".join(f"{_destrieux_label(i)}: {hits[i]}" for i in sorted(hits))


def _compare_parcels(voxels, vertices) -> str:
    if voxels is None or vertices is None:
        return "comparison unavailable"
    if not voxels and not vertices:
        return "no labeled overlap by either method"
    if voxels.keys() == vertices.keys():
        return "same parcel IDs"
    differences = []
    for method, ids in (
        ("volume", voxels.keys() - vertices.keys()),
        ("surface", vertices.keys() - voxels.keys()),
    ):
        if ids:
            names = [_destrieux_label(i) for i in sorted(ids)]
            differences.append(f"{method} only: {_join_roi_names(names)}")
    return "; ".join(differences)


def format_cluster_destrieux_clause(panel: str, clusters: list[dict]) -> str:
    if not clusters:
        return f"({panel}) No clusters."
    lines = []
    for c in clusters:
        voxels, vertices = c["voxels"], c["vertices"]
        lines.extend([
            f"({panel}) Cluster {c['index']} — {_compare_parcels(voxels, vertices)}.",
            f"  Volume (voxels): {_format_cluster_roi_list(voxels)}.",
            f"  Surface (vertices): {_format_cluster_roi_list(vertices)}.",
        ])
    return "\n".join(lines)


def _ready_roi_sentences(voxels: dict[int, int]) -> list[str]:
    """Classify this cluster's volumetric parcels, not the panel-wide mask hits."""
    groups: dict[str, list[str]] = {}
    other = []
    for rid in sorted(voxels):
        roi = DESTRIEUX_ROIS[rid - 1]
        name = _destrieux_label(rid, include_short=False)
        if roi in THEORY_ROIS:
            groups.setdefault(_roi_membership_heading(roi), []).append(name)
        else:
            other.append(name)

    lines = []
    if groups:
        listed = [f"{_join_roi_names(names)} ({heading})" for heading, names in groups.items()]
        lines.append("The cluster overlapped the following theory-listed ROIs: " + "; ".join(listed) + ".")
    else:
        lines.append("The cluster did not overlap any Destrieux ROI on the theory lists.")
    if other:
        lines.append(f"ROIs not on any theory list included {_join_roi_names(other)}.")
    else:
        lines.append("All overlapping Destrieux ROIs were on a theory list.")
    return lines


def _ready_panel(panel: str, condition: str, seed: str, clusters: list[dict]) -> str:
    lines = [f"({panel}) {condition} {seed}."]
    if not clusters:
        lines.append("No significant clusters were found.")
    elif len(clusters) == 1:
        lines.append("One significant cluster was found.")
    else:
        lines.append(f"{len(clusters)} significant clusters were found.")

    for c in clusters:
        p = _fmt_cluster_p(c["p"]) if c["p"] is not None else "p unavailable"
        lines.append(
            f"Cluster {c['index']} (cluster-corrected {p}) had a whole-cluster peak of "
            f"{_whole_cluster_peak(c, include_short=False)}."
        )
        if c["voxels"] is None:
            lines.append("The Destrieux peak and ROI overlap could not be determined.")
        elif not c["voxels"]:
            lines.append("The cluster did not overlap any Destrieux cortical parcel.")
        else:
            zmax, mni, rid = c["cortical_peak"]
            lines.append(
                f"Within Destrieux cortical parcels, the peak was {_peak_location(zmax, mni)} "
                f"in {_destrieux_label(rid, include_short=False)}."
            )
            lines.extend(_ready_roi_sentences(c["voxels"]))
    return "\n".join(lines)


def write_2x2_legend(
    save_file: Path,
    *,
    seed: str,
    vmin: float,
    vmax: float,
    nifti_nogo: Path,
    nifti_dat: Path,
    subjects_dir: Path,
    parcel_labels: dict[str, np.ndarray] | None,
    destrieux_atlas: Path | None = None,
    cerebellar_atlas: Path | None = None,
) -> None:
    """Write a figure legend next to the 2×2 PNG/PDF/SVG."""
    nogo_hits, nogo_n = cluster_roi_hits("AT-seen-no-go", seed, nifti_nogo)
    dat_hits, dat_n = cluster_roi_hits("dAT-seen", seed, nifti_dat)
    atlas = _load_destrieux_volume(destrieux_atlas)
    nogo_outside = outside_study_mask_parcels(nifti_nogo, atlas)
    dat_outside = outside_study_mask_parcels(nifti_dat, atlas)
    cerebellum = _load_cerebellar_volume(cerebellar_atlas)
    nogo = feat_clusters(nifti_nogo, atlas, subjects_dir, parcel_labels, cerebellum)
    dat = feat_clusters(nifti_dat, atlas, subjects_dir, parcel_labels, cerebellum)
    suit_note = (
        "Cerebellar labels: SUIT (Diedrichsen et al., 2009; MNI152NLin2009cAsym)."
        if cerebellum is not None else "SUIT cerebellar labels unavailable."
    )
    n_clause = format_group_n(
        group_n_from_thresh(nifti_nogo),
        group_n_from_thresh(nifti_dat),
    )
    dest = save_file.with_suffix(".txt")
    text = (
        "Cluster-corrected fMRI generalized psychophysiological interaction "
        f"(gPPI; {n_clause}) connectivity from the {seed} seed.\n"
        "Black outlines mark cluster boundaries "
        "(cluster-forming z >= 3.1, cluster p < 0.05).\n"
        "\n"
        "Study ROI masks and theory membership.\n"
        f"(a) AT-seen-no-go {seed}.\n"
        f"{format_cluster_roi_sentence(nogo_hits, nogo_n, nogo_outside)}\n"
        f"(b) dAT-seen {seed}.\n"
        f"{format_cluster_roi_sentence(dat_hits, dat_n, dat_outside)}\n"
        "\n"
        "Whole-cluster FEAT statistics (GRF FWE).\n"
        f"(a) {format_cluster_stats_clause(nogo)}\n"
        f"(b) {format_cluster_stats_clause(dat)}\n"
        f"{suit_note}\n"
        "\n"
        "Destrieux cortical peaks (highest z within each cluster's labeled cortical "
        "voxels; cluster sizes and corrected p-values above refer to the full clusters).\n"
        f"(a) {_format_cortical_peaks(nogo)}\n"
        f"(b) {_format_cortical_peaks(dat)}\n"
        "\n"
        "Destrieux parcels by FEAT cluster (long name [short name, Table 1 ID]; hemispheres pooled).\n"
        "Volume: CANlab MNI152NLin2009cAsym, nearest-neighbor on the FEAT grid.\n"
        "Surface: fsaverage aparc.a2009s, positive vertices after linear projection "
        "onto both pial surfaces.\n"
        "Agreement compares parcel IDs, not counts.\n"
        f"{format_cluster_destrieux_clause('a', nogo)}\n"
        f"{format_cluster_destrieux_clause('b', dat)}\n"
        "\n"
        "Ready text:\n"
        f"{_ready_panel('a', 'AT-seen-no-go', seed, nogo)}\n"
        "\n"
        f"{_ready_panel('b', 'dAT-seen', seed, dat)}\n"
    )
    dest.write_text(text, encoding="utf-8")
    print(f">> {dest.name}  {n_clause}")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(
        description="Inflated plots of positive gPPI clusters (dAT-seen, AT-seen-no-go)"
    )
    p.add_argument("--seed", default=DEFAULT_SEED, help="gPPI seed (default FFA)")
    p.add_argument(
        "--cerebellar-atlas",
        type=Path,
        default=os.environ.get("CEREBELLAR_ATLAS") or None,
        help="Local SUIT_cerebellar_lobule.nii.gz in MNI152NLin2009cAsym "
             "(default: $CEREBELLAR_ATLAS or download once and cache)",
    )
    p.add_argument(
        "--destrieux-atlas",
        type=Path,
        default=os.environ.get("DESTRIEUX_ATLAS") or None,
        help="Local CANlab destrieux_fmriprep20_atlas_regions.img with adjacent "
             ".hdr (default: $DESTRIEUX_ATLAS or download once and cache)",
    )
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
        seed=seed,
        destrieux_atlas=args.destrieux_atlas,
        cerebellar_atlas=args.cerebellar_atlas,
    )

    print(f">> wrote figures under {out_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
