"""Local space for generated BOLD volumes only. Models always stay in work."""
from contextlib import contextmanager
import math
import os
from pathlib import Path
import shutil
import tempfile

import nibabel as nib

GIB = 1024 ** 3


def peak_bytes(runs):
    # dat_glm keeps all float32 smoothed volumes, but only one decompressed
    # source run and one split volume at a time. Allow for filesystem overhead.
    retained = peak = 0
    for run in runs:
        image = nib.load(run["bold"])
        volume = math.prod(image.shape[:3]) * 4 + 4096
        retained += run["scans"] * volume
        raw = math.prod(image.shape) * image.get_data_dtype().itemsize
        peak = max(peak, retained + raw + volume)
    return math.ceil(peak * 1.2)


@contextmanager
def reserve(base, needed, margin):
    """Serialize admission, not GLMs. A killed process releases its file lock."""
    import fcntl

    with tempfile.NamedTemporaryFile(dir=base, prefix="claim-") as claim:
        with (base / "admission.lock").open("a") as gate:
            fcntl.flock(gate, fcntl.LOCK_EX)
            pending = 0
            for other in base.glob("claim-*"):
                if other == Path(claim.name):
                    continue
                try:
                    with other.open("rb") as f:
                        try:
                            fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                        except BlockingIOError:
                            pending += int(f.read())
                except FileNotFoundError:
                    pass  # Another GLM just finished.
            free = shutil.disk_usage(base).free
            if free < needed + pending + margin:
                raise RuntimeError(
                    f"Insufficient scratch space on {base}: {free/GIB:.1f} GiB free, "
                    f"{needed/GIB:.1f} required, {pending/GIB:.1f} reserved by other GLMs, "
                    f"{margin/GIB:.1f} headroom. Check retained attempts or reduce concurrency.")
            claim.write(str(needed).encode())
            claim.flush()
            fcntl.flock(claim, fcntl.LOCK_EX)
        yield


def private_base(root):
    if not Path(root).is_absolute():
        raise ValueError("GPPI_SCRATCH_ROOT must be absolute or 'work'")
    uid = os.getuid()
    base = Path(root).resolve() / f"dat-gppi-{uid}"
    base.mkdir(parents=True, mode=0o700, exist_ok=True)
    if base.is_symlink() or base.stat().st_uid != uid or base.stat().st_mode & 0o077:
        raise RuntimeError(f"Expected a private scratch directory owned by you: {base}")
    return base


@contextmanager
def scan_directory(work, record):
    """Yield an attempt-specific directory. Failure deliberately keeps the scans."""
    slurm = os.environ.get("SLURM_TMPDIR")
    root = os.environ.get("GPPI_SCRATCH_ROOT") or slurm or "/tmp"
    if root == "work":
        yield work
        return
    base = private_base(root)
    margin = int(os.environ.get("GPPI_SCRATCH_RESERVE_GIB", "0" if root == slurm else "50"))
    if margin < 0:
        raise ValueError("GPPI_SCRATCH_RESERVE_GIB cannot be negative")
    with reserve(base, peak_bytes(record["runs"]), margin * GIB):
        scans = Path(tempfile.mkdtemp(prefix=record["subject"] + "-", dir=base))
        (scans / ".attempt").write_text(str(work), encoding="utf-8")
        yield scans


def check_owner(scans, work):
    if scans == work:
        return  # Durable runs, including pilots created before scratch support.
    marker = scans / ".attempt"
    if (not scans.is_absolute() or scans.resolve() != scans
            or not scans.name.startswith(work.parent.name + "-")
            or not marker.is_file() or marker.is_symlink()
            or marker.read_text(encoding="utf-8") != str(work)):
        raise RuntimeError(f"Missing or unrelated scratch at {scans}; check node or use --force")


def volumes(scans, run):
    directory = scans / f"run-{run['number']}"
    if directory.is_symlink():
        raise RuntimeError(f"Unexpected symlink: {directory}")
    for i in range(1, run["scans"] + 1):
        yield directory / f"svol_{i:05d}.nii"


def cleanup(scans, work, runs):
    """Never recursively remove a path from a manifest, or touch durable scans."""
    if scans == work:
        return
    check_owner(scans, work)
    for run in runs:
        for volume in volumes(scans, run):
            volume.unlink()
        (scans / f"run-{run['number']}").rmdir()
    (scans / ".attempt").unlink()
    scans.rmdir()
