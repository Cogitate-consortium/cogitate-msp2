#!/usr/bin/env python3
"""Audit current participant PPPI fits and simulate per-category run minimums.

The simulations reweight the fitted session betas and their covariance. They
do not refit SPM, change inclusion, or use group significance to choose a cutoff.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
import os
from pathlib import Path
import sys

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.io import loadmat
from scipy.io.matlab import MatReadError
from scipy.sparse import issparse

if __package__:
    from .average_gppi_in_evc import EVC_MASK_SUFFIX, SEEDS, load_volume, same_grid
else:
    from average_gppi_in_evc import EVC_MASK_SUFFIX, SEEDS, load_volume, same_grid


TARGETS = {
    "dAT-seen": ("probedSeenFace", "probedSeenObject", 8),
    "AT-seen-go": ("HitFace", "HitObject", 4),
    "AT-seen-no-go": ("CorrectrejectFace", "CorrectrejectObject", 4),
}
INPUT_ERRORS = (OSError, EOFError, MatReadError, ValueError, TypeError, KeyError, IndexError,
                NotImplementedError, nib.filebasedimages.ImageFileError)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def trial_counts(manifest, analysis, subject):
    face, obj, n_runs = TARGETS[analysis]
    if manifest["subject"] != subject or manifest.get("analysis", analysis) != analysis:
        raise ValueError("Participant or analysis mismatch in inputs")
    sessions = {r["number"]: r for r in manifest["runs"]}
    if (len(sessions) != len(manifest["runs"]) or list(sessions) != sorted(sessions)
            or not set(sessions) <= set(range(1, n_runs + 1))):
        raise ValueError("Invalid or duplicate run number")
    rows = []
    for number in range(1, n_runs + 1):
        counts = manifest.get("counts", {}).get(str(number), {}).copy()
        if number in sessions:
            for condition, events in sessions[number]["events"].items():
                n = len(events["onset"])
                if counts.setdefault(condition, n) != n:
                    raise ValueError(f"Run {number}: inconsistent counts for {condition}")
            if min(counts[face], counts[obj]) < 1:
                raise ValueError(f"Run {number}: missing target events")
        rows.append(dict(run=number, retained=number in sessions,
                         run_exclusion=manifest.get("excluded", {}).get(str(number), ""),
                         face_trials=counts.get(face), object_trials=counts.get(obj),
                         min_trials=min(counts[face], counts[obj]) if face in counts and obj in counts else None,
                         **counts))
    return rows


def dense(x):
    return x.toarray() if issparse(x) else np.asarray(x)


def read_design(model, qc, runs, analysis):
    """Select only the two PPI columns per session, in manifest (not run ID) order."""
    spm = loadmat(model / "SPM.mat", variable_names=["SPM"], simplify_cells=True)["SPM"]
    design = spm["xX"]
    names = list(design["name"])
    if names != qc["columns"] or np.atleast_1d(qc["runs"]).tolist() != runs:
        raise ValueError("QC and SPM session order or columns disagree")
    targets = [f"Sn({i}) PPI_{label}" for i in range(1, len(runs) + 1)
               for label in TARGETS[analysis][:2]]
    if any(names.count(name) != 1 or name in qc["nonestimable"] for name in targets):
        raise ValueError("Missing, ambiguous or non-estimable target PPI coefficient")
    indices = [names.index(name) for name in targets]
    weights = np.zeros(len(names))
    weights[indices] = np.tile([1., -1.], len(runs)) / len(runs)
    if not np.allclose(weights, qc["face_object"]["weights"], rtol=1e-6, atol=1e-9):
        raise ValueError("Expected equal session weights for face minus object")

    cov = dense(design["Bcov"])[np.ix_(indices, indices)]
    # Squared column norm times squared pseudoinverse row norm is the
    # uncentered VIF in SPM's filtered, whitened design (including constants).
    x = dense(design["xKXs"]["X"])[:, indices]
    inverse = dense(design["pKX"])[indices, :]
    vif = (x * x).sum(axis=0) * (inverse * inverse).sum(axis=1)
    if not np.isfinite(vif).all() or np.any(vif < 0.999) or not np.isfinite(cov).all():
        raise ValueError("Invalid design covariance or VIF")
    files = [model / Path(spm["Vbeta"][i]["fname"]).name for i in indices]
    return cov, vif.reshape(-1, 2), files


def measure(maps, cov, vif, selected, evc, sign):
    """Equal session contrast; preserve cross-session and face/object covariance."""
    w = selected.astype(float) / selected.sum()
    c = np.repeat(w, 2) * np.tile([1., -1.], len(w))
    vf = float(c @ cov @ c)
    if not np.isfinite(vf) or vf <= 0:
        raise ValueError("Invalid contrast variance factor")
    values = maps[selected].mean(axis=0)
    return dict(variance_factor=vf, max_vif=float(vif[selected].max()),
                p99_abs=float(np.percentile(np.abs(values), 99)),
                evc_mean=sign * float(values[evc].mean()) if evc.any() else np.nan)


def inspect_seed(work, seed, analysis, counts, evc_path, max_min):
    """Read one seed at a time. Check the baseline against the actual SPM outputs."""
    qc = read_json(work / seed / "qc.json")
    model = work / "glm" / f"PPI_{seed}_gPPI_300"
    runs = [r for r in counts if r["retained"]]
    cov, vif, files = read_design(model, qc, [r["run"] for r in runs], analysis)
    masks = [model / f"mask.{ext}" for ext in ("nii", "nii.gz", "img")
             if (model / f"mask.{ext}").is_file()]
    if len(masks) != 1:
        raise ValueError(f"Expected one PPPI mask in {model}")
    ref = load_volume(masks[0])
    mask = np.asarray(ref.dataobj)
    if not np.isin(mask, [0, 1]).all() or not mask.any():
        raise ValueError("Empty or nonbinary PPPI mask")
    inside = mask.astype(bool)

    def voxels(path):
        image = load_volume(path)
        if not same_grid(ref, image):
            raise ValueError(f"Grid mismatch: {path}")
        data = np.asarray(image.dataobj)[inside].astype(float)
        if not np.isfinite(data).all():
            raise ValueError(f"Nonfinite values in PPPI mask: {path}")
        return data

    evc = np.zeros(inside.sum(), dtype=bool)
    evc_note = ""
    try:
        evc = voxels(evc_path) > 0
        if not evc.any():
            evc_note = "No EVC overlap"
    except INPUT_ERRORS as exc:
        evc_note = str(exc)  # The whole-brain audit does not require an EVC ROI.
    sign = -1 if seed == "LOC" else 1
    maps = np.empty((len(runs), inside.sum()))
    for i, row in enumerate(runs):
        face, obj = (voxels(p) for p in files[2*i:2*i+2])
        maps[i] = face - obj
        row.update(face_vif=vif[i, 0], object_vif=vif[i, 1],
                   face_vf=cov[2*i, 2*i], object_vf=cov[2*i+1, 2*i+1],
                   face_p99_abs=np.percentile(abs(face), 99),
                   object_p99_abs=np.percentile(abs(obj), 99))
    for i, row in enumerate(runs):
        row.update(measure(maps, cov, vif, np.arange(len(runs)) == i, evc, sign))

    original = voxels(model / Path(qc["face_object"]["file"]).name)
    error = np.max(abs(maps.mean(axis=0) - original))
    if error > 1e-5 * max(1., np.max(abs(original))):
        raise ValueError(f"Session betas do not reproduce saved contrast (max error {error:g})")
    scenarios = []
    minimum = np.array([r["min_trials"] for r in runs])
    for k in range(1, max_min + 1):
        keep = minimum >= k
        retained = [r for r, use in zip(runs, keep) if use]
        result = dict(minimum=k, n_runs=len(retained),
                      runs=",".join(str(r["run"]) for r in retained),
                      face_total=sum(r["face_trials"] for r in retained),
                      object_total=sum(r["object_trials"] for r in retained),
                      evc_voxels=int(evc.sum()), evc_note=evc_note)
        if retained:
            result.update(measure(maps, cov, vif, keep, evc, sign))
            worst = max(retained, key=lambda r: r["max_vif"])
            result.update(min_trials=int(minimum[keep].min()), worst_vif_run=worst["run"],
                          worst_vif_condition="face" if worst["face_vif"] >= worst["object_vif"] else "object")
        scenarios.append(result)
    if not np.isclose(scenarios[0]["variance_factor"], qc["face_object"]["variance_factor"],
                      rtol=1e-5, atol=0):
        raise ValueError("Session covariance does not reproduce QC variance factor")
    return scenarios


def inspect_participant(folder, subject, analysis, evc_root, max_min):
    """Inspect one current participant fit. Safe to call from a worker process."""
    directory = folder / subject
    current = directory / "current.json"
    key = dict(analysis=analysis, subject=subject)
    runs, scenarios, skipped = [], [], []
    try:
        state = read_json(current) if current.exists() else {}
        if state:
            work = directory / Path(state["work"]).name
            key["attempt"] = work.name
            manifest = read_json(work / "inputs.json")
        else:
            manifest = read_json(folder / "preflight" / f"{subject}.json")
        counts = trial_counts(manifest, analysis, subject)
    except INPUT_ERRORS as exc:
        skipped.extend(dict(**key, seed=s, status="error", reason=str(exc)) for s in SEEDS)
        return runs, scenarios, skipped
    for seed in SEEDS:
        info = dict(**key, seed=seed)
        rows = [dict(**info, **r) for r in counts]
        excluded = state.get("excluded", {}).get(seed) or manifest.get("seed_errors", {}).get(seed)
        if not manifest["runs"] or excluded:
            skipped.append(dict(**info, status="excluded", reason=excluded or "No usable runs"))
            runs.extend(rows)
            continue
        try:
            if state.get("status") != "complete" or seed not in state["images"]:
                raise ValueError(f"Fit not complete: {state.get('status', 'missing')}")
            evc = evc_root / subject / f"{subject}{EVC_MASK_SUFFIX}"
            results = inspect_seed(work, seed, analysis, rows, evc, max_min)
            scenarios.extend(dict(**info, **r) for r in results)
        except INPUT_ERRORS as exc:
            skipped.append(dict(**info, status="error", reason=str(exc)))
            # Do not let a partially read or inconsistent fit set the reference.
            rows = [dict(**info, **r) for r in counts]
        runs.extend(rows)
    return runs, scenarios, skipped


def collect_jobs(root, analysis):
    folder = root / analysis
    subjects = {p.name for p in folder.glob("sub-*") if p.is_dir()}
    subjects.update(p.stem for p in (folder / "preflight").glob("sub-*.json"))
    if not subjects:
        raise ValueError(f"No participants or preflight files in {folder}")
    return [(folder, subject, analysis) for subject in sorted(subjects)]


def run_jobs(jobs, evc_root, max_min, n_jobs):
    """Inspect participants with up to n_jobs processes. Output order stays sorted."""
    n_jobs = min(n_jobs, len(jobs)) if jobs else 1
    results = [None] * len(jobs)
    if n_jobs == 1:
        for i, (folder, subject, analysis) in enumerate(jobs):
            results[i] = inspect_participant(folder, subject, analysis, evc_root, max_min)
            print(f"{analysis} {subject}", flush=True)
        return results
    with ProcessPoolExecutor(max_workers=n_jobs) as pool:
        pending = {pool.submit(inspect_participant, folder, subject, analysis, evc_root, max_min): i
                   for i, (folder, subject, analysis) in enumerate(jobs)}
        for future in as_completed(pending):
            i = pending[future]
            results[i] = future.result()
            print(f"{jobs[i][2]} {jobs[i][1]}", flush=True)
    return results


def collect(root, analysis, evc_root, max_min, n_jobs=1):
    """Use only the attempt pointed to by current.json. Keep missing fits visible."""
    jobs = collect_jobs(root, analysis)
    runs, scenarios, skipped = [], [], []
    for r, s, errors in run_jobs(jobs, evc_root, max_min, n_jobs):
        runs.extend(r)
        scenarios.extend(s)
        skipped.extend(errors)
    return runs, scenarios, skipped


def screen(frame, baseline, vif_limit, fold):
    """Freeze within-analysis/seed references at k=1, separately for runs and fits."""
    frame["abs_evc"] = frame.evc_mean.abs()
    for metric, factor in (("variance_factor", fold**2), ("p99_abs", fold), ("abs_evc", fold)):
        median = frame[metric].where(baseline).groupby([frame.analysis, frame.seed]).transform("median")
        frame[f"{metric}_median"] = median
        high = (median > 0) & (frame[metric] >= median * factor)
        frame[f"high_{metric}"] = high.astype("boolean").where(frame[metric].notna() & (median > 0))
    frame["high_vif"] = (frame.max_vif >= vif_limit).astype("boolean").where(frame.max_vif.notna())
    # The ROI outcome is descriptive only, never a reason to flag the design.
    frame["flagged"] = frame.high_vif | frame.high_variance_factor | frame.high_p99_abs.fillna(False)


def summarize(runs, scenarios, skipped, vif_limit, fold):
    sweep, rates = [], []
    screen(scenarios, scenarios.minimum == 1, vif_limit, fold)
    screen(runs, runs.retained, vif_limit, fold)
    subjects = scenarios[scenarios.minimum == 1].copy()
    subjects["status"] = "assessed"
    for (analysis, seed), group in scenarios.groupby(["analysis", "seed"]):
        key = dict(analysis=analysis, seed=seed)
        valid = group[group.n_runs > 0]
        base = valid[valid.minimum == 1]
        sample = runs[(runs.analysis == analysis) & (runs.seed == seed)
                      & runs.subject.isin(base.subject) & runs.retained]
        for count, subset in sample.groupby("min_trials"):
            rates.append(dict(**key, min_trials=count, runs=len(subset),
                              subjects=subset.subject.nunique(), flagged=subset.flagged.sum(),
                              fraction_flagged=subset.flagged.mean(), high_vif=subset.high_vif.sum(),
                              high_variance_factor=subset.high_variance_factor.sum(),
                              high_p99_abs=subset.high_p99_abs.sum(),
                              median_vf=subset.variance_factor.median(),
                              median_p99_abs=subset.p99_abs.median()))

        initial = set(base.loc[base.flagged, "subject"])
        for k in sorted(group.minimum.unique()):
            kept = valid[valid.minimum == k]
            remaining = set(kept.subject)
            flagged = set(kept.loc[kept.flagged, "subject"])
            sweep.append(dict(**key, minimum=k, assessed=len(base), retained=len(kept),
                              lost=len(base)-len(kept), runs_kept=kept.n_runs.sum(),
                              runs_lost=base.n_runs.sum()-kept.n_runs.sum(),
                              flagged=len(flagged), cleared=len((initial & remaining) - flagged),
                              flagged_lost=len(initial - remaining), newly_flagged=len(flagged - initial),
                              high_vif=kept.high_vif.sum(), high_variance_factor=kept.high_variance_factor.sum(),
                              high_p99_abs=kept.high_p99_abs.sum(),
                              n_evc=kept.evc_mean.count(), high_abs_evc=kept.high_abs_evc.sum(),
                              under_five_total=(kept[["face_total", "object_total"]].min(axis=1) < 5).sum(),
                              max_vf=kept.variance_factor.max(), max_p99_abs=kept.p99_abs.max(),
                              max_abs_evc=kept.evc_mean.abs().max()))
    subjects = pd.concat([subjects, pd.DataFrame(skipped)], ignore_index=True)
    return subjects, pd.DataFrame(sweep), pd.DataFrame(rates)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bids-root", type=Path, default=os.environ.get("BIDS_ROOT"),
                        required=not os.environ.get("BIDS_ROOT"))
    parser.add_argument("--analysis", choices=TARGETS, help="default: all three analyses")
    parser.add_argument("--out-dir", type=Path)
    parser.add_argument("--max-min-trials", type=int, default=10)
    parser.add_argument("--vif-limit", type=float, default=100.)
    parser.add_argument("--fold", type=float, default=10., help="Map magnitude and design SE screen")
    parser.add_argument("--n-jobs", type=int, default=10, help="Parallel participant workers")
    args = parser.parse_args(argv)
    if args.max_min_trials < 1 or args.n_jobs < 1 or not all(
            np.isfinite(x) and x > 1 for x in (args.vif_limit, args.fold)):
        parser.error("Trial maximum and workers must be positive; VIF limit and fold must exceed 1")
    deriv = args.bids_root / "derivatives"
    root = deriv / "spm_gppi"
    out = args.out_dir or root / "stability_qc" / (args.analysis or "all")
    runs, scenarios, skipped = [], [], []
    jobs = []
    for analysis in ([args.analysis] if args.analysis else TARGETS):
        try:
            jobs.extend(collect_jobs(root, analysis))
        except (OSError, ValueError) as exc:
            skipped.append(dict(analysis=analysis, subject="", seed="", status="error", reason=str(exc)))
    print(f"Inspecting {len(jobs)} participants with {min(args.n_jobs, max(len(jobs), 1))} workers",
          flush=True)
    for r, s, errors in run_jobs(jobs, deriv / "evc_rois", args.max_min_trials, args.n_jobs):
        runs.extend(r)
        scenarios.extend(s)
        skipped.extend(errors)
    out.mkdir(parents=True, exist_ok=True)
    runs, scenarios = pd.DataFrame(runs), pd.DataFrame(scenarios)
    if not scenarios.empty:
        subjects, sweep, rates = summarize(runs, scenarios, skipped, args.vif_limit, args.fold)
        print(sweep.to_string(index=False))
    else:
        subjects, sweep, rates = pd.DataFrame(skipped), pd.DataFrame(), pd.DataFrame()
    for name, frame in (("subjects", subjects), ("runs", runs), ("sensitivity", scenarios),
                        ("thresholds", sweep), ("by_trial_count", rates)):
        frame.to_csv(out / f"{name}.tsv", sep="\t", index=False, float_format="%.10g")
    (out / "settings.json").write_text(json.dumps(vars(args), default=str, indent=2) + "\n",
                                       encoding="utf-8")
    errors = sum(row["status"] == "error" for row in skipped)
    print(f"Reports: {out} ({errors} errors; see subjects.tsv)")
    return int(bool(errors) or scenarios.empty)


if __name__ == "__main__":
    sys.exit(main())
