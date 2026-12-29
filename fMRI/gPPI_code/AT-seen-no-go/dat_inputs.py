"""Build one run-matched, side-pooled AT-seen-no-go design per eligible participant."""
import csv
import os
from pathlib import Path
import re
import sys

import nibabel as nib
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1]))
from demo_paths import BIDS_ROOT, SESSION, SUBJECT_CSV

ANALYSIS = "AT-seen-no-go"
BOLD_TASK = "Replay"
N_RUNS = 4
SUBJECT_FLAG = "SYNCHRONY_min_seen"
FACE, OBJECT = "CorrectrejectFace", "CorrectrejectObject"
DERIV = BIDS_ROOT.resolve() / "derivatives"
OUTPUT = DERIV / "spm_gppi" / ANALYSIS
EVENT_ROOT = Path(os.environ.get("REGRESSOR_EVENT_ROOT", DERIV / "regressoreventfiles")).resolve()
SPACE = "MNI152NLin2009cAsym"
TR, DISCARD = 1.5, 3
# Same nine Replay families as AT-seen-go. Correct rejections are required per run.
TASKS = (
    "HitFace", "HitObject",
    FACE, OBJECT,
    "MissFace", "MissObject",
    "FalsealarmFace", "FalsealarmObject", "FalsealarmNone",
)
SEEDS = {"FFA": "face_FFA", "LOC": "object_LOC"}
MIN_TRIALS = 4


def subjects(path=SUBJECT_CSV):
    selected = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        delim = ";" if ";" in f.readline() else ","
        f.seek(0)
        for row in csv.DictReader(f, delimiter=delim):
            if row[SUBJECT_FLAG].strip().upper() != "TRUE":
                continue
            sub = "sub-" + row["sub_code"].strip().removeprefix("sub-")
            if not re.fullmatch(r"sub-[A-Za-z0-9]+", sub) or sub in selected:
                raise ValueError(f"Invalid or duplicate participant: {sub}")
            selected.append(sub)
    if not selected:
        raise ValueError(f"No eligible participants: {path}")
    return selected


def pooled_events(directory, prefix, task, seconds):
    # These three-column EVs are already relative to the first retained scan.
    trials = []
    for side in ("Left", "Right"):
        path = directory / f"{prefix}_{task}{side}_EV.txt"
        rows = np.loadtxt(path, ndmin=2)
        if rows.shape[1] != 3 or not np.isfinite(rows).all():
            raise ValueError(f"Malformed EV: {path}")
        for onset, duration, weight in rows:
            if weight == 0:
                continue  # includes the writer's 0 0 0 absent-condition placeholder
            if weight != 1 or duration <= 0 or not 0 <= onset < seconds:
                raise ValueError(f"Invalid event or scan timing: {path}")
            trials.append((float(onset), float(duration)))
    trials.sort()
    return {"onset": [t[0] for t in trials], "duration": [t[1] for t in trials]}


def same_grid(a, b):
    return a.shape[:3] == b.shape[:3] and np.allclose(a.affine, b.affine, atol=1e-4)


def load_seed(path):
    """Read one spatial mask; MSP1's save_mri keeps a singleton time axis."""
    mask = nib.load(path)
    if mask.ndim == 4 and mask.shape[3] == 1:
        return mask.slicer[:, :, :, 0]
    if mask.ndim != 3:
        raise ValueError(f"Expected a 3D or single-volume 4D seed, got {mask.shape}: {path}")
    return mask


def file_stamp(path):
    stat = path.stat()
    return [stat.st_size, stat.st_mtime_ns]


def participant(sub):
    """Return the complete QC record, including ineligible runs and seeds."""
    ev_dir = EVENT_ROOT / sub / SESSION
    func = DERIV / "fmriprep" / sub / SESSION / "func"
    result = dict(subject=sub, analysis=ANALYSIS, bold_task=BOLD_TASK,
                  face=FACE, object=OBJECT, runs=[], excluded={}, seeds={},
                  seed_errors={}, counts={})
    reference = None
    for number in range(1, N_RUNS + 1):
        prefix = f"{sub}_{SESSION}_task-{BOLD_TASK}_run-{number}"
        bold = func / f"{prefix}_space-{SPACE}_desc-preproc_bold.nii.gz"
        conf = ev_dir / "confound_event_files" / f"{prefix}_confounds.txt"
        try:
            image = nib.load(bold)
            if image.ndim != 4 or not np.isclose(image.header.get_zooms()[3], TR):
                raise ValueError(f"Expected 4-D BOLD, TR {TR}: {bold}")
            if reference is not None and not same_grid(reference, image):
                raise ValueError(f"BOLD grid mismatch: {bold}")
            scans = image.shape[3] - DISCARD
            events = {t: pooled_events(ev_dir, prefix, t, TR * scans) for t in TASKS}
            counts = {t: len(e["onset"]) for t, e in events.items()}
            result["counts"][str(number)] = counts
            if any(counts[t] < MIN_TRIALS for t in (FACE, OBJECT)):
                raise ValueError("Need at least 4 correct-rejection face and object trials")
            # glm/01_create_confound_regressor_ev_file.py already removed the dummies.
            matrix = np.loadtxt(conf, ndmin=2)
            if matrix.shape != (scans, 26) or not np.isfinite(matrix).all():
                raise ValueError(f"Expected {scans} x 26 finite confounds: {conf}")
            reference = image
            result["runs"].append(dict(
                number=number, bold=str(bold), confounds=str(conf), scans=scans,
                events=events, bold_stamp=file_stamp(bold), confound_stamp=file_stamp(conf),
            ))
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            result["excluded"][str(number)] = str(exc)

    for seed, label in SEEDS.items():
        path = DERIV / "gppi_seeds" / sub / f"{sub}_rel_irrel_bh_{label}_n_voxels_300_space-{SPACE}.nii.gz"
        try:
            mask = load_seed(path)
            if reference is not None and not same_grid(reference, mask):
                raise ValueError(f"Seed grid mismatch: {path}")
            values = np.asarray(mask.dataobj)
            if not np.isfinite(values).all() or not (values > 0).any():
                raise ValueError(f"Empty or nonfinite mask: {path}")
            result["seeds"][seed] = dict(path=str(path), voxels=int((values > 0).sum()),
                                         stamp=file_stamp(path))
        except (OSError, ValueError, nib.filebasedimages.ImageFileError) as exc:
            result["seed_errors"][seed] = str(exc)
    return result
