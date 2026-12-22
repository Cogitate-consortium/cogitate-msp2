"""Preview or remove local BOLD scratch for current, failed SPM/PPPI attempts."""
import argparse
import json
import os
from pathlib import Path
import re
import sys


ANALYSES = ("dAT-seen", "AT-seen-go", "AT-seen-no-go")
GIB = 1024 ** 3


def scan_files(scans, runs):
    """Validate the entire tree before unlinking anything, including partial GLMs."""
    expected = {f"run-{run['number']}": run for run in runs}
    files, folders = [], []
    for folder in scans.iterdir():
        if folder.name == ".attempt":
            continue
        if folder.name not in expected or folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Unexpected scratch entry: {folder}")
        run = expected[folder.name]
        raw = Path(run["bold"]).name.removesuffix(".gz")
        for path in folder.iterdir():
            volume = re.fullmatch(r"s?vol_(\d{5})\.nii", path.name)
            if (path.is_symlink() or not path.is_file() or not (
                    (volume and 1 <= int(volume[1]) <= run["scans"]) or
                    (path.name == raw and raw.endswith("_desc-preproc_bold.nii")))):
                raise ValueError(f"Unexpected scratch file: {path}")
            files.append(path)
        folders.append(folder)
    return files, folders


def failed_state(directory):
    current = directory / "current.json"
    if current.is_symlink() or not current.is_file():
        raise ValueError(f"Missing or unsafe checkpoint: {current}")
    state = json.loads(current.read_text(encoding="utf-8"))
    if state["status"] != "failed" or state.get("scratch_cleaned"):
        return None
    return state


def check_private(path):
    info = path.stat()
    if (path.is_symlink() or not path.is_dir() or
            info.st_uid != os.getuid() or info.st_mode & 0o077):
        raise ValueError(f"Not a private directory owned by this user: {path}")


def clean_attempt(pipeline, directory, base, execute):
    """Recheck the failure under the same lock as run_subject and --resume-glm."""
    state = failed_state(directory)
    if state is None:
        return None
    work = Path(state["work"])
    scans = Path(state.get("scan_root", str(work)))
    if scans == work:
        print(f"{directory.name}: skipping permanent scans")
        return None
    if (work.parent != directory or not work.name.startswith("attempt-")
            or work.is_symlink() or not work.is_dir()):
        raise ValueError(f"Invalid attempt: {work}")
    if scans.parent != base or scans.is_symlink():
        raise ValueError(f"Not in the selected private scratch directory {base}: {scans}")
    if not scans.exists():
        print(f"{directory.name}: scratch not present on this node: {scans}")
        return None
    check_private(base)
    check_private(scans)
    pipeline.check_owner(scans, work)
    manifest = work / "inputs.json"
    if manifest.is_symlink():
        raise ValueError(f"Unexpected manifest symlink: {manifest}")
    record = json.loads(manifest.read_text(encoding="utf-8"))
    if record["subject"] != directory.name or record["scan_root"] != str(scans):
        raise ValueError(f"Checkpoint and manifest disagree: {manifest}")

    files, folders = scan_files(scans, record["runs"])
    size = sum(path.stat().st_size for path in files)
    action = "Removing" if execute else "Would remove"
    print(f"{directory.name}: {action} {len(files)} files ({size / GIB:.2f} GiB) "
          f"from {scans}; GLM ready: {state.get('glm_ready', False)}", flush=True)
    if execute:
        for path in files:
            path.unlink()
        for folder in folders:
            folder.rmdir()
        (scans / ".attempt").unlink()
        scans.rmdir()
        state["scratch_cleaned"] = True
        pipeline.write_json(directory / "current.json", state)
    return size


def cleanup(pipeline, root, subject, execute):
    import fcntl

    base = root.resolve() / f"dat-gppi-{os.getuid()}"
    output = pipeline.OUTPUT
    if not output.is_dir() or output.resolve() != output:
        raise ValueError(f"Missing or redirected analysis directory: {output}")
    directories = [output / subject] if subject else sorted(
        d for d in output.glob("sub-*") if (d / "current.json").exists())
    count = total = errors = 0
    for directory in directories:
        try:
            if not re.fullmatch(r"sub-[A-Za-z0-9]+", directory.name) or directory.is_symlink():
                raise ValueError(f"Invalid participant directory: {directory}")
            if failed_state(directory) is None:
                if subject:
                    print(f"{subject}: no uncleaned failed attempt")
                continue
            lock = directory / "worker.lock"
            if lock.is_symlink() or not lock.is_file():
                raise ValueError(f"Missing or unsafe worker lock: {lock}")
            # Do not create locks or update files during a preview. NFS requires
            # a writable descriptor for an exclusive lock.
            with lock.open("r+b") as handle:
                try:
                    fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    print(f"{directory.name}: busy, skipped")
                    continue
                size = clean_attempt(pipeline, directory, base, execute)
                if size is not None:
                    count += 1
                    total += size
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            print(f"{directory.name}: cleanup error: {exc}", file=sys.stderr)
            errors += 1
    print(f"{'Removed' if execute else 'Preview'}: {count} failed attempts, "
          f"{total / GIB:.2f} GiB of scan files; {errors} errors")
    return int(bool(errors))


def main():
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("analysis", choices=ANALYSES)
    scope = parser.add_mutually_exclusive_group()
    scope.add_argument("--subject", help="one participant code, with or without sub-")
    scope.add_argument("--all-failed", action="store_true", help="all current failures in this analysis")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--dry-run", action="store_true", help="preview only (default)")
    mode.add_argument("--execute", action="store_true", help="delete scratch, preventing --resume-glm")
    args = parser.parse_args()
    if args.execute and not (args.subject or args.all_failed):
        parser.error("--execute requires --subject CODE or --all-failed")
    if args.subject is not None and not re.fullmatch(r"(?:sub-)?[A-Za-z0-9]+", args.subject):
        parser.error("invalid subject code")
    subject = "sub-" + args.subject.removeprefix("sub-") if args.subject else None
    root = Path(os.environ.get("GPPI_SCRATCH_ROOT") or os.environ.get("SLURM_TMPDIR") or "/tmp")
    if not root.is_absolute():
        parser.error("Select the original absolute scratch root; permanent 'work' scans are protected")
    if os.name != "posix":
        parser.error("Run on the Linux node holding the failed job's scratch")
    sys.path.insert(0, str(Path(__file__).resolve().parent / args.analysis))
    import pipeline

    print(f"{args.analysis}: removing failed scratch prevents --resume-glm; models and logs are kept.")
    try:
        return cleanup(pipeline, root, subject, args.execute)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    sys.exit(main())
