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


def signature(record):
    # Invalidate successful attempts when data, configuration or workers change.
    digest = hashlib.sha256(json.dumps([record, tools()], sort_keys=True).encode())
    for name in ("dat_inputs.py", "dat_group.py", "pipeline.py", "dat_glm.m",
                 "dat_pppi.m", "dat_check_fit.m", "dat_stage.m"):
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
        if (state["signature"] == signature(record) and state["status"] == "complete"
                and (set(state["images"]) | set(state["excluded"])) == set(record["seeds"])
                and all(Path(p).is_file() for p in state["images"].values())):
            return state
    return None


def run_subject(sub, force):
    directory = OUTPUT / sub
    with locked(directory):
        record = participant(sub)
        if not usable(record):
            raise ValueError(f"{sub}: no usable runs or seeds at execution time")
        if not force and completed(record):
            print(f"{sub}: already complete")
            return
        work = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
        print(f"{sub}: {work}", flush=True)
        write_json(work / "inputs.json", record)
        state = dict(signature=signature(record), work=str(work), tools=tools(),
                     status="running", images={}, excluded={})
        current = directory / "current.json"
        write_json(current, state)
        try:
            matlab(work, "glm")
            if not (work / "glm/SPM.mat").is_file():
                raise RuntimeError(f"Missing task model; see {work / 'glm.log'}")
            for seed, info in record["seeds"].items():
                (work / seed).mkdir()
                nib.save(load_seed(info["path"]), work / seed / "seed.nii")
                matlab(work, seed)
                try:
                    state["images"][seed] = str(export_seed(work, seed, record))
                except SeedExcluded as exc:
                    print(f"{sub} {seed}: excluded: {exc}", flush=True)
                    state["excluded"][seed] = str(exc)
            state["status"] = "complete"
        except Exception as exc:
            state.update(status="failed", error=str(exc))
            raise
        finally:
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
    directory = OUTPUT / "group"
    with locked(directory):
        inputs, exclusions = collect()
        dest = Path(tempfile.mkdtemp(prefix="attempt-", dir=directory))
        print(f"Group output: {dest}", flush=True)
        write_json(dest / "excluded.json", exclusions)
        for seed in SEEDS:
            group_test(inputs[seed], dest / seed, seed)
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


def launch(mode, stage, queue, force):
    logs = OUTPUT / "logs"
    logs.mkdir(parents=True, exist_ok=True)
    worker = [str(HERE / "worker.sh"), str(HERE / "pipeline.py"), stage]
    if force:
        worker.append("--force")
    if mode == "slurm":
        for item in queue:
            subprocess.run(["sbatch", "--job-name=dat-" + item,
                            "--output=" + str(logs / f"{item}-%j.log"), *worker, item],
                           check=True)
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
    parser.add_argument("--force", action="store_true", help="new subject attempt, retain old files")
    parser.add_argument("--dry-run", action="store_true", help="validate inputs without writing or submitting")
    args = parser.parse_args()
    if args.force and args.stage != "subjects":
        parser.error("--force is only for subjects")
    if args.stage == "group":
        if args.subject:
            parser.error("Group inference uses the full eligible cohort")
        if args.mode == "worker":
            run_group()
        else:
            inputs, _ = collect()
            print("Group sample sizes:", {s: len(v) for s, v in inputs.items()})
            if any(len(v) < 2 for v in inputs.values()):
                parser.error("Each seed needs at least two participants")
            if not args.dry_run:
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
        run_subject(selected[0], args.force)
        return
    queue = preflight(selected, args.dry_run)
    if args.stage == "subjects" and not args.dry_run:
        launch(args.mode, args.stage, queue, args.force)


if __name__ == "__main__":
    main()
