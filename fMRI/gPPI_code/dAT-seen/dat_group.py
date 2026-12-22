"""Export verified PPPI estimates and run one two-sided test per seed."""
import csv
import json
from pathlib import Path

import nibabel as nib
import numpy as np

from dat_inputs import same_grid

PRIMARY = "face_minus_object"
COMPARISON = "object_minus_face_exp2"


class SeedExcluded(Exception):
    """Scientific exclusion recorded by MATLAB, not a toolbox failure."""


def estimate(path, reference=None):
    image = nib.load(path)
    if image.ndim != 3 or (reference is not None and not same_grid(reference, image)):
        raise ValueError(f"Unexpected contrast grid: {path}")
    values = image.get_fdata(dtype=np.float32)
    # SPM may mark out-of-mask voxels as NaN. Never admit an empty map.
    if np.isinf(values).any() or not np.any(np.isfinite(values) & (values != 0)):
        raise ValueError(f"Empty or invalid contrast: {path}")
    return nib.Nifti1Image(np.nan_to_num(values), image.affine)


def save_signed(image, dest, seed, suffix):
    nib.save(image, dest / f"{PRIMARY}_{suffix}.nii.gz")
    if seed == "LOC":
        negative = nib.Nifti1Image(-image.get_fdata(dtype=np.float32), image.affine)
        nib.save(negative, dest / f"{COMPARISON}_{suffix}.nii.gz")


def export_seed(work, seed, manifest):
    dest = work / seed
    qc = json.loads((dest / "qc.json").read_text(encoding="utf-8"))
    if np.atleast_1d(qc["runs"]).tolist() != [r["number"] for r in manifest["runs"]]:
        raise ValueError(f"{seed}: wrong session order")
    ref = nib.load(manifest["seeds"][seed]["path"])
    for label, reason in qc.get("skipped", {}).items():
        print(f"{seed}: skipped {label}: {reason}", flush=True)
    for label in ("face", "object", "face_object"):
        if label not in qc:
            continue
        image = estimate(qc[label]["file"], ref)
        if label == "face_object":
            save_signed(image, dest, seed, "con")
        else:
            nib.save(image, dest / f"{label}_con.nii.gz")
    if "exclusion" in qc:
        raise SeedExcluded(qc["exclusion"])
    if "face_object" not in qc:
        raise ValueError(f"{seed}: no validated difference; see {dest / 'qc.json'}")
    return dest / f"{PRIMARY}_con.nii.gz"


def group_test(inputs, dest, seed, n_jobs=1, n_perm=5000):
    """inputs is a sequence of (subject, primary estimate), not a directory glob."""
    import pandas as pd
    from nilearn.glm.second_level import non_parametric_inference

    if len(inputs) < 2:
        raise ValueError(f"{seed}: need at least two participants")
    if (len(set(s for s, _ in inputs)) != len(inputs) or
            len(set(Path(p).resolve() for _, p in inputs)) != len(inputs)):
        raise ValueError(f"{seed}: duplicate subject or image")
    images = []
    for _, path in inputs:
        if path.name != f"{PRIMARY}_con.nii.gz" or path.parent.name != seed:
            raise ValueError(f"Wrong seed or contrast: {path}")
        images.append(estimate(path, images[0] if images else None))

    dest.mkdir(parents=True)
    with (dest / "included.tsv").open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, delimiter="\t")
        writer.writerow(["participant", "contrast"])
        writer.writerows(inputs)
    result = non_parametric_inference(
        images, design_matrix=pd.DataFrame({"intercept": np.ones(len(images))}),
        n_perm=n_perm, two_sided_test=True, threshold=0.001,
        n_jobs=n_jobs, random_state=0,
    )
    t, logp = result["t"], result["logp_max_size"]
    corrected = np.where(logp.get_fdata() > -np.log10(0.05), t.get_fdata(), 0)
    save_signed(t, dest, seed, "t")
    save_signed(nib.Nifti1Image(corrected.astype(np.float32), t.affine),
                dest, seed, "t_cluster_fwe05")
    # Two-sided corrected p-values are invariant under the LOC sign change.
    nib.save(logp, dest / "logp_max_size.nii.gz")
