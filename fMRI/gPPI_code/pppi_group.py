"""Shared group permutation settings and seed-specific Exp2 gPPI coverage."""
import csv
from dataclasses import dataclass
import json
import os
from pathlib import Path

import nibabel as nib
import numpy as np


def group_jobs():
    """Requested permutation workers, independent of participant concurrency."""
    raw = os.environ.get("GPPI_GROUP_NJOBS", "1")
    if not raw.isascii() or not raw.isdecimal() or int(raw) < 1:
        raise ValueError(f"GPPI_GROUP_NJOBS must be a positive integer, got {raw!r}")
    return int(raw)


def permutation_settings():
    """Resolve limits on the execution node, not the SLURM submission host."""
    import joblib
    import nilearn

    requested = group_jobs()
    available = joblib.cpu_count()
    if "SLURM_CPUS_PER_TASK" in os.environ:
        available = min(available, int(os.environ["SLURM_CPUS_PER_TASK"]))
    if available < 1:
        raise ValueError("Group inference requires at least one allocated CPU")
    # Nilearn divides permutations into random streams according to n_jobs.
    return dict(requested_jobs=requested, n_jobs=min(requested, available),
                n_perm=5000, nilearn_version=nilearn.__version__, joblib_version=joblib.__version__)


@dataclass
class GroupData:
    images: list
    mask: nib.Nifti1Image
    counts: nib.Nifti1Image
    summary: dict
    sources: list

    def save(self, dest):
        dest.mkdir(parents=True)
        nib.save(self.mask, dest / "group_mask.nii.gz")
        nib.save(self.counts, dest / "coverage_count.nii.gz")
        (dest / "coverage_summary.json").write_text(
            json.dumps(self.summary, indent=2) + "\n", encoding="utf-8")
        with (dest / "included.tsv").open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f, delimiter="\t")
            writer.writerow(["participant", "contrast", "pppi_mask", "pppi_contrast"])
            writer.writerows(self.sources)


def _model_files(path, seed):
    # SPM8 can write Analyze pairs or NIfTI. Only look in this seed's fitted
    # PPPI directory, never the parent task GLM or the VOI directory.
    model = path.parent.parent / "glm" / f"PPI_{seed}_gPPI_300"
    qc = json.loads((path.parent / "qc.json").read_text(encoding="utf-8"))
    raw = Path(qc["face_object"]["file"])
    if raw.parent != model or not raw.is_file():
        raise ValueError(f"Expected the original PPPI contrast in {model}, got {raw}")
    masks = [model / name for name in ("mask.nii", "mask.img", "mask.nii.gz")
             if (model / name).is_file()]
    if len(masks) != 1:
        raise ValueError(f"Expected exactly one PPPI mask in {model}, found {len(masks)}")
    return raw, masks[0]


def _volume(path, reference):
    img = nib.load(path)
    if img.ndim != 3 or (reference is not None and (
            img.shape != reference.shape or
            not np.allclose(img.affine, reference.affine, rtol=0, atol=1e-4))):
        raise ValueError(f"Unexpected PPPI image grid: {path}")
    return img


def prepare_group(inputs, seed, *, dry_run=False):
    """Validate original estimates before relying on zero-filled participant exports."""
    if len(inputs) < 2:
        raise ValueError(f"{seed}: need at least two participants")
    if (len({sub for sub, _ in inputs}) != len(inputs) or
            len({path.resolve() for _, path in inputs}) != len(inputs)):
        raise ValueError(f"{seed}: duplicate subject or image")

    images, sources = [], []
    reference = None
    for sub, path in inputs:
        if path.name != "face_minus_object_con.nii.gz" or path.parent.name != seed:
            raise ValueError(f"Wrong seed or contrast: {path}")
        raw, mask_path = _model_files(path, seed)
        exported = _volume(path, reference)
        if reference is None:
            reference = exported
            counts = np.zeros(reference.shape, dtype=np.int32)
        mask = np.asarray(_volume(mask_path, reference).dataobj)
        if not ((mask == 0) | (mask == 1)).all() or not mask.any():
            raise ValueError(f"Empty or nonbinary PPPI mask: {mask_path}")
        inside = mask.astype(bool)
        # Historical exports replaced NaNs by zeros. A genuine zero is valid,
        # but a nonfinite estimate inside a fitted model must not be imputed.
        original = _volume(raw, reference).get_fdata(dtype=np.float32)[inside]
        if not np.isfinite(original).all() or not original.any():
            raise ValueError(f"Empty or nonfinite contrast inside PPPI mask: {raw}")
        values = exported.get_fdata(dtype=np.float32, caching="unchanged")
        if not np.array_equal(values[inside], original):
            raise ValueError(f"Export does not match PPPI contrast: {path}")
        counts += inside
        sources.append((sub, path, mask_path, raw))
        if not dry_run:
            images.append(nib.Nifti1Image(values, reference.affine))

    common = counts == len(inputs)
    retained = int(common.sum())
    if not retained:
        raise ValueError(f"{seed}: empty intersection of participant PPPI masks")
    union = int(np.count_nonzero(counts))
    summary = dict(seed=seed, participants=len(inputs), intersection_voxels=retained,
                   union_voxels=union, percent_union_lost=100 * (union - retained) / union)
    print(f"{seed}: {retained}/{union} voxels covered by all {len(inputs)} participants "
          f"({summary['percent_union_lost']:.2f}% of union excluded)", flush=True)
    return GroupData(images, nib.Nifti1Image(common.astype(np.uint8), reference.affine),
                     nib.Nifti1Image(counts, reference.affine), summary, sources)
