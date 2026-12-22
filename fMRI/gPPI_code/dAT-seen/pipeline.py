"""Shared dAT preflight, participant workers and group dispatch for both schedulers."""
import argparse
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import nibabel as nib

from dat_inputs import HERE, OUTPUT, SEEDS, load_seed, participant, subjects
from dat_group import SeedExcluded, export_seed, group_test
from dat_scratch import check_owner, cleanup, scan_directory, volumes
from gPPI_code.pppi_group import group_jobs, permutation_settings, prepare_group


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                     encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(f.name, path)


@contextmanager
def locked(directory):
    import fcntl  # both execution environments are Linux
    directory.mkdir(parents=True, exist_ok=True)
    with (directory / "worker.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def tools():
    spm8 = Path(os.environ.get("SPM8_DIR", "~/matlab/spm8")).expanduser().resolve()
    return {
        "MATLAB_BIN": os.environ.get("MATLAB_BIN", "matlab"),
        "SPM12_DIR": str(Path(os.environ.get("SPM12_DIR", "/wishData/apps/spm/spm12")).resolve()),
        "SPM8_DIR": str(spm8),
        "PPPI_DIR": str(Path(os.environ.get("PPPI_DIR", spm8 / "toolbox/PPPI")).resolve()),
    }


def signature(record, *, pilot=False):
    # Invalidate successful attempts when data, configuration or workers change.
    digest = hashlib.sha256(json.dumps([record, tools()], sort_keys=True).encode())
    for name in ("dat_inputs.py", "dat_group.py", "dat_scratch.py", "pipeline.py", "dat_glm.m",
                 "dat_pppi.m", "dat_check_fit.m", "dat_stage.m"):
        if pilot and name in ("dat_group.py", "pipeline.py"):
            # These two files changed only group handling and checkpoint lookup.
            # Reproduce the Wish pilot hash without relaxing input or fit checks.
            revision = "cc920421e6529dfb7ca60b579e744ec639afbd89"
            try:
                source = subprocess.check_output(
                    ["git", "show", f"{revision}:./{name}"], cwd=HERE, stderr=subprocess.DEVNULL)
            except (OSError, subprocess.CalledProcessError):
                return None  # No verifiable pilot history in a shallow clone/archive.
            digest.update(source)
        else:
            digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


def matlab(work, stage):
    env = dict(os.environ, **tools(), DAT_WORK=str(work), DAT_STAGE=stage, DAT_CODE=str(HERE))
    # Avoid inheriting the Wish spm/12 module's MATLABPATH during SPM8 jobs.
    for key in ("DISPLAY", "MATLABPATH"):
        env.pop(key, None)
    command = ("try, restoredefaultpath; addpath(getenv('DAT_CODE')); dat_stage; "
               "catch err, disp(getReport(err,'extended')); exit(1); end; exit(0);")
    with (work / f"{stage}.log").open("wb") as log:
        subprocess.run([env["MATLAB_BIN"], "-nodesktop", "-nodisplay", "-nosplash",
                        "-singleCompThread", "-r", command],
                       env=env, cwd=work, stdout=log, stderr=subprocess.STDOUT, check=True)


def usable(record):
    return bool(record["runs"] and record["seeds"])


def completed(record):
    path = OUTPUT / record["subject"] / "current.json"
    if path.is_file():
        state = json.loads(path.read_text(encoding="utf-8"))
        if (state["status"] == "complete" and state.get("signature")
                and (state["signature"] == signature(record) or state["signature"] == signature(record, pilot=True))
                and (set(state["images"]) | set(state["excluded"])) == set(record["seeds"])
                and all(Path(p).is_file() for p in state["images"].values())):
            return state
    return None


def glm_signature(record):
    # PPPI-only edits must not invalidate a successfully estimated task model.
    config = tools()
    digest = hashlib.sha256(json.dumps(
        [record["runs"], config["MATLAB_BIN"], config["SPM12_DIR"]], sort_keys=True
    ).encode())
    for name in ("dat_glm.m", "dat_stage.m"):
        digest.update((HERE / name).read_bytes())
    return digest.hexdigest()


def resume_paths(directory, record):
    """Validate before changing the failed attempt. Never silently start over."""
    current = directory / "current.json"
    state = json.loads(current.read_text(encoding="utf-8"))
    work = Path(state["work"])
    if (state["status"] != "failed" or work.parent != directory
            or not work.name.startswith("attempt-") or work.is_symlink()):
        raise RuntimeError("Expected a failed attempt in this participant directory")
    manifest = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
    scans = Path(manifest.pop("scan_root", str(work)))
    if manifest != record:
        raise RuntimeError("Participant inputs changed; use --force for a fresh fit")
    if "glm_signature" in state:
        if state["glm_signature"] != glm_signature(record) or state.get("glm_ready") is not True:
            raise RuntimeError("Task GLM changed or did not finish; use --force")
    else:
        # Older pilots have no stage checkpoint. A PPPI request is only written
        # after MATLAB's GLM checks and the task/condition checks have passed.
        log = (work / "glm.log").read_text(encoding="utf-8", errors="replace")
        config = tools()
        if (scans != work or any(state["tools"][k] != config[k] for k in ("SPM12_DIR", "MATLAB_BIN"))
                or "Done 'Model estimation'" not in " ".join(log.split())
                or not any((work / seed / "requested.mat").is_file() for seed in record["seeds"])):
            raise RuntimeError("Cannot verify legacy GLM completion; use --force")
    check_owner(scans, work)
    for name in ("SPM.mat", "mask.nii", "ResMS.nii", "beta_0001.nii"):
        path = work / "glm" / name
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Missing task model output: {path}")
    for run in record["runs"]:
        shape = nib.load(run["bold"]).shape[:3]
        minimum = 352 + 4 * shape[0] * shape[1] * shape[2]
        for path in volumes(scans, run):
            if not path.is_file() or path.stat().st_size < minimum:
                raise RuntimeError(f"Missing or truncated GLM scan: {path}; check node or use --force")
    return work, scans


def archive_pppi(work, current):
    """Keep failed seed products for diagnostics, but never reuse their fits."""
    archive = Path(tempfile.mkdtemp(prefix="previous-pppi-", dir=work))
    write_json(archive / "current.json", json.loads(current.read_text(encoding="utf-8")))
    (archive / "glm").mkdir()
    for seed in SEEDS:
        for path in (work / seed, work / f"{seed}.log", work / "glm" / f"PPI_{seed}_gPPI_300"):
            if path.exists():
                path.rename(archive / path.relative_to(work))
    for pattern in (f"{work.parent.name}_*", "VOI_*", "PPI_*"):
        for path in (work / "glm").glob(pattern):
            if path.is_file():
                path.rename(archive / "glm" / path.name)
    print(f"Previous PPPI outputs: {archive}", flush=True)


def run_subject(sub, force, resume_glm=False):
    directory = OUTPUT / sub
    with locked(directory):
        record = participant(sub)
        if not usable(record):
            raise ValueError(f"{sub}: no usable runs or seeds at execution time")
        if not force and completed(record):
            print(f"{sub}: already complete")
            return
        current = directory / "current.json"
        keep = os.environ.get("GPPI_KEEP_SCRATCH", "0")
        if keep not in ("0", "1"):
            raise ValueError("GPPI_KEEP_SCRATCH must be 0 or 1")
        if resume_glm:
            work, scans = resume_paths(directory, record)
            print(f"{sub}: reusing fitted task GLM in {work}", flush=True)
            archive_pppi(work, current)
        else:
            work = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
            print(f"{sub}: {work}", flush=True)
        state = dict(signature=signature(record), work=str(work), tools=tools(),
                     glm_signature=glm_signature(record), glm_ready=resume_glm,
                     status="running", images={}, excluded={})
        try:
            if not resume_glm:
                with scan_directory(work, record) as scans:
                    print(f"BOLD working directory: {scans}", flush=True)
                    state["scan_root"] = str(scans)
                    write_json(work / "inputs.json", dict(record, scan_root=str(scans)))
                    write_json(current, state)
                    matlab(work, "glm")
                    if not (work / "glm/SPM.mat").is_file():
                        raise RuntimeError(f"Missing task model; see {work / 'glm.log'}")
            state.update(glm_ready=True, scan_root=str(scans))
            write_json(current, state)
            for seed, info in record["seeds"].items():
                (work / seed).mkdir()
                nib.save(load_seed(info["path"]), work / seed / "seed.nii")
                matlab(work, seed)
                try:
                    state["images"][seed] = str(export_seed(work, seed, record))
                except SeedExcluded as exc:
                    print(f"{sub} {seed}: excluded: {exc}", flush=True)
                    state["excluded"][seed] = str(exc)
            state.update(status="complete", scratch_cleaned=False)
        except Exception as exc:
            state.update(status="failed", error=str(exc))
            raise
        finally:
            # Failure to acquire space must not displace an earlier checkpoint.
            if "scan_root" in state:
                write_json(current, state)
        # Commit the verified results before touching any generated volumes.
        if scans != work and keep == "0" and set(state["images"]) == set(SEEDS):
            try:
                cleanup(scans, work, record["runs"])
                state["scratch_cleaned"] = True
            except (OSError, RuntimeError) as exc:
                state["cleanup_warning"] = str(exc)
                print(f"Scratch cleanup incomplete: {exc}", flush=True)
            write_json(current, state)


def collect():
    """Never silently pool a partial batch, stale attempt or pilot-only subset."""
    inputs = {seed: [] for seed in SEEDS}
    exclusions = {}
    for sub in subjects():
        record = participant(sub)
        if not usable(record):
            exclusions[sub] = [record["excluded"], record["seed_errors"]]
            continue
        state = completed(record)
        if not state:
            raise RuntimeError(f"{sub}: missing, failed, in progress or stale; rerun subjects")
        if record["seed_errors"] or state["excluded"]:
            exclusions[sub] = {**record["seed_errors"], **state["excluded"]}
        for seed, path in state["images"].items():
            inputs[seed].append((sub, Path(path)))
    return inputs, exclusions


def run_group():
    settings = permutation_settings()
    directory = OUTPUT / "group"
    with locked(directory):
        inputs, exclusions = collect()
        dest = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
        print(f"Group output: {dest}", flush=True)
        write_json(dest / "excluded.json", exclusions)
        write_json(dest / "permutations.json", settings)
        print(f"Permutation settings per seed: {settings}", flush=True)
        for seed in SEEDS:
            group_test(inputs[seed], dest / seed, seed,
                       n_jobs=settings["n_jobs"], n_perm=settings["n_perm"])
        write_json(directory / "current.json", {"work": str(dest), "status": "complete"})


def preflight(selected, dry_run):
    queue = []
    for sub in selected:
        record = participant(sub)
        print(sub, "runs:", [r["number"] for r in record["runs"]],
              "seeds:", list(record["seeds"]), "excluded:", record["excluded"],
              record["seed_errors"], "counts:", record["counts"], flush=True)
        if not dry_run:
            write_json(OUTPUT / "preflight" / f"{sub}.json", record)
        if usable(record):
            queue.append(sub)
    if not queue:
        raise ValueError("No usable participants; check BIDS_ROOT, events, confounds and masks")
    return queue


def launch(mode, stage, queue, force, resume_glm=False):
    logs = OUTPUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    worker = [str(HERE / "worker.sh"), str(HERE / "pipeline.py"), stage]
    if force:
        worker.append("--force")
    if resume_glm:
        worker.append("--resume-glm")
    if mode == "slurm":
        resources = [f"--cpus-per-task={group_jobs()}"] if stage == "group" else []
        for item in queue:
            subprocess.run(["sbatch", *resources, "--job-name=dat-" + item,
                            "--output=" + str(logs / f"{item}-%j.log"), *worker, item],
                           check=True)
    elif stage == "group":
        subprocess.run(["bash", *worker, "group"], check=True)
    else:
        jobs = int(os.environ.get("GPPI_NJOBS", "1"))
        if jobs < 1:
            raise ValueError("GPPI_NJOBS must be positive")
        subprocess.run(["xargs", "-0", "-n", "1", "-P", str(jobs), "bash", *worker],
                       input=("\0".join(queue) + "\0").encode(), check=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("mode", choices=["local", "slurm", "worker"])
    parser.add_argument("stage", choices=["preflight", "subjects", "group"])
    parser.add_argument("--subject", help="one eligible code for preflight or subjects")
    retry = parser.add_mutually_exclusive_group()
    retry.add_argument("--force", action="store_true", help="new subject attempt, retain old files")
    retry.add_argument("--resume-glm", action="store_true", help="retry PPPI on a failed participant's fitted GLM")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs without writing or submitting")
    args = parser.parse_args()
    if args.force and args.stage != "subjects":
        parser.error("--force is only for subjects")
    if args.resume_glm and (args.stage != "subjects" or not args.subject):
        parser.error("--resume-glm requires subjects --subject CODE")
    if args.stage == "group":
        if args.subject:
            parser.error("Group inference uses the full eligible cohort")
        if args.mode == "worker":
            run_group()
        else:
            print(f"Requested permutation workers per seed: {group_jobs()} (sequential seeds)")
            inputs, _ = collect()
            print("Group sample sizes:", {s: len(v) for s, v in inputs.items()})
            if any(len(v) < 2 for v in inputs.values()):
                parser.error("Each seed needs at least two participants")
            if args.dry_run:
                for seed in SEEDS:
                    prepare_group(inputs[seed], seed, dry_run=True)
            else:
                launch(args.mode, "group", ["group"], False)
        return
    selected = subjects()
    if args.subject:
        sub = "sub-" + args.subject.removeprefix("sub-")
        if sub not in selected:
            parser.error(f"{sub} is not eligible")
        selected = [sub]
    if args.mode == "worker":
        if not args.subject or args.stage != "subjects" or args.dry_run:
            parser.error("Participant worker requires subjects --subject CODE")
        run_subject(selected[0], args.force, args.resume_glm)
        return
    queue = preflight(selected, args.dry_run)
    if args.resume_glm and args.dry_run:
        work, scans = resume_paths(OUTPUT / selected[0], participant(selected[0]))
        print(f"Resume task GLM: {work}; existing BOLD: {scans}")
    if args.stage == "subjects" and not args.dry_run:
        launch(args.mode, args.stage, queue, args.force, args.resume_glm)


if __name__ == "__main__":
    main()
