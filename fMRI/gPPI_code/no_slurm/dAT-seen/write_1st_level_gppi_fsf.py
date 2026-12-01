#!/usr/bin/env python3
"""Write dAT-seen 1st-level FSL gPPI FSF templates (FFA and LOC seeds).

One model per seed (same structure as AT-seen-go, VG trial names):
  probedSeenFace, probedSeenObject, seed_ts, ppi_probedSeenFace (EV1 x EV3),
  ppi_probedSeenObject (EV2 x EV3), plus 12 nuisance EVs (unseen face/object,
  FA none, unprobed face/object/none, L/R). probedCorrectrejectNone is left
  unmodelled (implicit baseline), matching AT.

Contrasts: seed, ppi_probedSeenFace, ppi_probedSeenObject, ppi_pref_gt_nonpref (cope 4).
FFA: +ppi_probedSeenFace -ppi_probedSeenObject; LOC: +ppi_probedSeenObject -ppi_probedSeenFace.

Templates keep the beegfs BIDS prefix; 03_make_fsf_files.sh rewrites $BIDS_ROOT.

Wish feat_model requires every fmri(interactionsN.M) key (explicit zeros
for unused partners); omitting them yields "Can't find key fmri(interactions4.2)".
"""

from __future__ import annotations

from pathlib import Path

TEMPLATE_BIDS = "/mnt/beegfs/XNAT/COGITATE/fMRI/phase_2/processed/bids"
SPACE = "MNI152NLin2009cAsym"
N_CONS = 4
N_TASK_EVS = 5  # probedSeenFace, probedSeenObject, seed, ppi_probedSeenFace, ppi_probedSeenObject

NUISANCE = (
    ("unseen_object_left", "probedUnseenObjectLeft_EV.txt"),
    ("unseen_object_right", "probedUnseenObjectRight_EV.txt"),
    ("unseen_face_left", "probedUnseenFaceLeft_EV.txt"),
    ("unseen_face_right", "probedUnseenFaceRight_EV.txt"),
    ("fa_none_left", "probedFalsealarmNoneLeft_EV.txt"),
    ("fa_none_right", "probedFalsealarmNoneRight_EV.txt"),
    ("unprobed_face_left", "unprobedFaceLeft_EV.txt"),
    ("unprobed_face_right", "unprobedFaceRight_EV.txt"),
    ("unprobed_object_left", "unprobedObjectLeft_EV.txt"),
    ("unprobed_object_right", "unprobedObjectRight_EV.txt"),
    ("unprobed_none_left", "unprobedNoneLeft_EV.txt"),
    ("unprobed_none_right", "unprobedNoneRight_EV.txt"),
)
N_EVS = N_TASK_EVS + len(NUISANCE)


def ev_path(stem: str) -> str:
    return (
        f"{TEMPLATE_BIDS}/derivatives/regressoreventfiles/sub-PXX/ses-V2/"
        f"sub-PXX_ses-V2_task-VG_run-X_{stem}"
    )


def ts_path(seed: str) -> str:
    return (
        f"{TEMPLATE_BIDS}/derivatives/gppi_timecourse/sub-PXX/"
        f"sub-PXX_ses-V2_task-VG_run-X_timecourse_{seed}.txt"
    )


def ortho_block(ev: int) -> str:
    lines = []
    for j in range(N_EVS + 1):
        lines.append(f"# Orthogonalise EV {ev} wrt EV {j}")
        lines.append(f"set fmri(ortho{ev}.{j}) 0")
    return "\n".join(lines)


def interaction_block(idx: int, partners: dict[int, int]) -> str:
    """Explicit interaction flags for every other EV.

    partners maps EV index -> interactionsd (1 = demean psych, 2 = physio).
    Unused partners are 0. feat_model reads keys in order and aborts on gaps.
    """
    lines = []
    for j in range(1, N_EVS + 1):
        if j == idx:
            continue
        on = 1 if j in partners else 0
        demean = partners.get(j, 0)
        lines.append(f"# Interactions (EV {idx} with EV {j})")
        lines.append(f"set fmri(interactions{idx}.{j}) {on}")
        lines.append(f"# Demean before using in interactions (EV {idx} with EV {j})")
        lines.append(f"set fmri(interactionsd{idx}.{j}) {demean}")
    return "\n".join(lines)


def psych_ev(idx: int, title: str, custom: str) -> str:
    return f"""# EV {idx} title
set fmri(evtitle{idx}) "{title}"

# Basic waveform shape (EV {idx})
# 0 : Square
# 1 : Sinusoid
# 2 : Custom (1 entry per volume)
# 3 : Custom (3 column format)
# 4 : Interaction
# 10 : Empty (all zeros)
set fmri(shape{idx}) 3

# Convolution (EV {idx})
# 0 : None
# 1 : Gaussian
# 2 : Gamma
# 3 : Double-Gamma HRF
# 4 : Gamma basis functions
# 5 : Sine basis functions
# 6 : FIR basis functions
# 8 : Alternate Double-Gamma
set fmri(convolve{idx}) 3

# Convolve phase (EV {idx})
set fmri(convolve_phase{idx}) 0

# Apply temporal filtering (EV {idx})
set fmri(tempfilt_yn{idx}) 1

# Add temporal derivative (EV {idx})
set fmri(deriv_yn{idx}) 0

# Custom EV file (EV {idx})
set fmri(custom{idx}) "{custom}"

{ortho_block(idx)}
"""


def seed_ev(idx: int, title: str, custom: str) -> str:
    return f"""# EV {idx} title
set fmri(evtitle{idx}) "{title}"

# Basic waveform shape (EV {idx})
# 0 : Square
# 1 : Sinusoid
# 2 : Custom (1 entry per volume)
# 3 : Custom (3 column format)
# 4 : Interaction
# 10 : Empty (all zeros)
set fmri(shape{idx}) 2

# Convolution (EV {idx})
# 0 : None
# 3 : Double-Gamma HRF
set fmri(convolve{idx}) 0

# Convolve phase (EV {idx})
set fmri(convolve_phase{idx}) 0

# Apply temporal filtering (EV {idx}) — match data high-pass (128 s)
set fmri(tempfilt_yn{idx}) 1

# Add temporal derivative (EV {idx})
set fmri(deriv_yn{idx}) 0

# Custom EV file (EV {idx})
set fmri(custom{idx}) "{custom}"

{ortho_block(idx)}
"""


def ppi_ev(idx: int, title: str, psych_ev_idx: int, seed_ev_idx: int) -> str:
    # 1 = demean psych; 2 = physio. Explicit zeros for every other EV (Wish feat_model).
    partners = {psych_ev_idx: 1, seed_ev_idx: 2}
    inter = interaction_block(idx, partners)
    return f"""# EV {idx} title
set fmri(evtitle{idx}) "{title}"

# Basic waveform shape (EV {idx})
# 0 : Square
# 1 : Sinusoid
# 2 : Custom (1 entry per volume)
# 3 : Custom (3 column format)
# 4 : Interaction
# 10 : Empty (all zeros)
set fmri(shape{idx}) 4

# Convolution (EV {idx})
set fmri(convolve{idx}) 0

# Convolve phase (EV {idx})
set fmri(convolve_phase{idx}) 0

# Apply temporal filtering (EV {idx}) — product of already-filtered EVs
set fmri(tempfilt_yn{idx}) 0

# Add temporal derivative (EV {idx})
set fmri(deriv_yn{idx}) 0

{inter}

{ortho_block(idx)}
"""


def contrast_block(con: int, name: str, weights: list[float], kind: str) -> str:
    prefix = "con_real" if kind == "real" else "con_orig"
    pic = "conpic_real" if kind == "real" else "conpic_orig"
    title = "conname_real" if kind == "real" else "conname_orig"
    label = "contrast_real" if kind == "real" else "contrast_orig"
    lines = [
        f"# Display images for {label} {con}",
        f"set fmri({pic}.{con}) 1",
        f"# Title for {label} {con}",
        f'set fmri({title}.{con}) "{name}"',
    ]
    for i, w in enumerate(weights, start=1):
        val = int(w) if float(w) == int(w) else w
        lines.append(f"# Real {label} vector {con} element {i}")
        lines.append(f"set fmri({prefix}{con}.{i}) {val}")
    return "\n".join(lines) + "\n"


def conmask_block() -> str:
    lines = [
        "# Contrast masking - use >0 instead of thresholding?",
        "set fmri(conmask_zerothresh_yn) 0",
        "",
    ]
    for i in range(1, N_CONS + 1):
        for j in range(1, N_CONS + 1):
            if i == j:
                continue
            lines.append(f"# Mask real contrast/F-test {i} with real contrast/F-test {j}?")
            lines.append(f"set fmri(conmask{i}_{j}) 0")
            lines.append("")
    lines.append("# Do contrast masking at all?")
    lines.append("set fmri(conmask1_1) 0")
    return "\n".join(lines)


def header(analysis: str) -> str:
    out = (
        f"{TEMPLATE_BIDS}/derivatives/fslFeat/gPPI_dAT-seen/sub-PXX/"
        f"sub-PXX_ses-V2_task-VG_run-X_analysis-1stGLM_{analysis}-{SPACE}.feat"
    )
    bold = (
        f"{TEMPLATE_BIDS}/derivatives/fmriprep/sub-PXX/ses-V2/func/"
        f"sub-PXX_ses-V2_task-VG_run-X_space-{SPACE}_desc-preproc_bold.nii.gz"
    )
    conf = (
        f"{TEMPLATE_BIDS}/derivatives/regressoreventfiles/sub-PXX/ses-V2/"
        f"confound_event_files/sub-PXX_ses-V2_task-VG_run-X_confounds.txt"
    )
    return f"""
# FEAT version number
set fmri(version) 6.00

# Are we in MELODIC?
set fmri(inmelodic) 0

# Analysis level
# 1 : First-level analysis
# 2 : Higher-level analysis
set fmri(level) 1

# Which stages to run
# 0 : No first-level analysis (registration and/or group stats only)
# 7 : Full first-level analysis
# 1 : Pre-processing
# 2 : Statistics
set fmri(analysis) 7

# Use relative filenames
set fmri(relative_yn) 0

# Balloon help
set fmri(help_yn) 1

# Run Featwatcher
set fmri(featwatcher_yn) 0

# Cleanup first-level standard-space images
set fmri(sscleanup_yn) 0

# Output directory
set fmri(outputdir) "{out}"

# TR(s)
set fmri(tr) 1.500000

# Total volumes
set fmri(npts) XXX_NTPS

# Delete volumes (dummy scans still in fMRIPrep BOLD). Seed 1-column EVs
# must have npts-ndelete rows (02 fslroi before fslmeants).
set fmri(ndelete) 3

# Perfusion tag/control order
set fmri(tagfirst) 1

# Number of first-level analyses
set fmri(multiple) 1

# Higher-level input type
# 1 : Inputs are lower-level FEAT directories
# 2 : Inputs are cope images from FEAT directories
set fmri(inputtype) 2

# Carry out pre-stats processing?
set fmri(filtering_yn) 1

# Brain/background threshold, %
set fmri(brain_thresh) 10

# Critical z for design efficiency calculation
set fmri(critical_z) 5.3

# Noise level
set fmri(noise) 0.66

# Noise AR(1)
set fmri(noisear) 0.34

# Motion correction
# 0 : None
# 1 : MCFLIRT
set fmri(mc) 0

# Spin-history (currently obsolete)
set fmri(sh_yn) 0

# B0 fieldmap unwarping?
set fmri(regunwarp_yn) 0

# GDC Test
set fmri(gdc) ""

# EPI dwell time (ms)
set fmri(dwell) 0.0

# EPI TE (ms)
set fmri(te) 0.0

# % Signal loss threshold
set fmri(signallossthresh) 10

# Unwarp direction
set fmri(unwarp_dir) y-

# Slice timing correction
# 0 : None
set fmri(st) 0

# Slice timings file
set fmri(st_file) ""

# BET brain extraction
set fmri(bet_yn) 1

# Spatial smoothing FWHM (mm)
set fmri(smooth) 5

# Intensity normalization
set fmri(norm_yn) 0

# Perfusion subtraction
set fmri(perfsub_yn) 0

# Highpass temporal filtering
set fmri(temphp_yn) 1

# Lowpass temporal filtering
set fmri(templp_yn) 0

# MELODIC ICA data exploration
set fmri(melodic_yn) 0

# Carry out main stats?
set fmri(stats_yn) 1

# Carry out prewhitening?
set fmri(prewhiten_yn) 1

# Add motion parameters to model
# 0 : No
# 1 : Yes
set fmri(motionevs) 0
set fmri(motionevsbeta) ""
set fmri(scriptevsbeta) ""

# Robust outlier detection in FLAME?
set fmri(robust_yn) 0

# Higher-level modelling
# 3 : Fixed effects
set fmri(mixed_yn) 3

# Higher-level permutations
set fmri(randomisePermutations) 5000

# Number of EVs
set fmri(evs_orig) {N_EVS}
set fmri(evs_real) {N_EVS}
set fmri(evs_vox) 0

# Number of contrasts
set fmri(ncon_orig) {N_CONS}
set fmri(ncon_real) {N_CONS}

# Number of F-tests
set fmri(nftests_orig) 0
set fmri(nftests_real) 0

# Add constant column to design matrix? (obsolete)
set fmri(constcol) 0

# Carry out post-stats steps?
set fmri(poststats_yn) 1

# Pre-threshold masking?
set fmri(threshmask) ""

# Thresholding
# 0 : None
# 1 : Uncorrected
# 2 : Voxel
# 3 : Cluster
set fmri(thresh) 2

# P threshold
set fmri(prob_thresh) 0.05

# Z threshold
set fmri(z_thresh) 3.1

# Z min/max for colour rendering
set fmri(zdisplay) 0
set fmri(zmin) 2
set fmri(zmax) 8

# Colour rendering type
set fmri(rendertype) 1

# Background image for higher-level stats overlays
set fmri(bgimage) 1

# Create time series plots
set fmri(tsplot_yn) 1

# Registration to initial structural
set fmri(reginitial_highres_yn) 0
set fmri(reginitial_highres_search) 90
set fmri(reginitial_highres_dof) 3

# Registration to main structural
set fmri(reghighres_yn) 0
set fmri(reghighres_search) 90
set fmri(reghighres_dof) BBR

# Registration to standard image?
set fmri(regstandard_yn) 0

# Use alternate reference images?
set fmri(alternateReference_yn) 0

# Standard image
set fmri(regstandard) "/hpc/shared/EasyBuild/apps/FSL/6.0.2-foss-2019a-Python-3.7.2/fsl/data/standard/MNI152_T1_2mm_brain"

# Search space for registration to standard space
set fmri(regstandard_search) 90
set fmri(regstandard_dof) 6
set fmri(regstandard_nonlinear_yn) 0
set fmri(regstandard_nonlinear_warpres) 10

# High pass filter cutoff
set fmri(paradigm_hp) 128

# Total voxels
set fmri(totalVoxels) 253139736

# Number of lower-level copes feeding into higher-level analysis
set fmri(ncopeinputs) 0

# 4D AVW data or FEAT directory (1)
set feat_files(1) "{bold}"

# Add confound EVs text file
set fmri(confoundevs) 1

# Confound EVs text file for analysis 1
set confoundev_files(1) "{conf}"
"""


def footer() -> str:
    return f"""
{conmask_block()}

##########################################################
# Now options that don't appear in the GUI

# Alternative (to BETting) mask image
set fmri(alternative_mask) ""

# Initial structural space registration initialisation transform
set fmri(init_initial_highres) ""

# Structural space registration initialisation transform
set fmri(init_highres) ""

# Standard space registration initialisation transform
set fmri(init_standard) ""

# For full FEAT analysis: overwrite existing .feat output dir?
set fmri(overwrite_yn) 0
"""


def build(analysis: str) -> str:
    seed = "FFA" if analysis == "PPI_FFA" else "LOC"
    seed_title = f"{seed}_ts"
    z = [0] * len(NUISANCE)
    # cope4: preferred minus non-preferred
    if analysis == "PPI_FFA":
        diff = [0, 0, 0, 1, -1] + z
    else:
        diff = [0, 0, 0, -1, 1] + z
    contrasts = [
        ("seed", [0, 0, 1, 0, 0] + z),
        ("ppi_probedSeenFace", [0, 0, 0, 1, 0] + z),
        ("ppi_probedSeenObject", [0, 0, 0, 0, 1] + z),
        ("ppi_pref_gt_nonpref", diff),
    ]

    parts = [header(analysis).strip(), ""]
    parts.append(psych_ev(1, "probedSeenFace", ev_path("probedSeenFace.txt")))
    parts.append(psych_ev(2, "probedSeenObject", ev_path("probedSeenObject.txt")))
    parts.append(seed_ev(3, seed_title, ts_path(seed)))
    parts.append(ppi_ev(4, "ppi_probedSeenFace", psych_ev_idx=1, seed_ev_idx=3))
    parts.append(ppi_ev(5, "ppi_probedSeenObject", psych_ev_idx=2, seed_ev_idx=3))
    for i, (title, fname) in enumerate(NUISANCE, start=6):
        parts.append(psych_ev(i, title, ev_path(fname)))

    parts.append("# Contrast & F-tests mode")
    parts.append("# real : control real EVs")
    parts.append("# orig : control original EVs")
    parts.append("set fmri(con_mode_old) real")
    parts.append("set fmri(con_mode) real")
    parts.append("")
    for k, (name, w) in enumerate(contrasts, start=1):
        parts.append(contrast_block(k, name, w, "real"))
    for k, (name, w) in enumerate(contrasts, start=1):
        parts.append(contrast_block(k, name, w, "orig"))
    parts.append(footer())
    return "\n".join(parts).rstrip() + "\n"


def main() -> None:
    out_dir = Path(__file__).resolve().parent / "fsf_templates"
    for analysis in ("PPI_FFA", "PPI_LOC"):
        name = (
            f"sub-PXX_ses-V2_task-VG_run-X_analysis-1stGLM_{analysis}-{SPACE}.fsf"
        )
        path = out_dir / name
        path.write_text(build(analysis), encoding="utf-8")
        print(f"wrote {path}")


if __name__ == "__main__":
    main()
