"""Scratch admission policy shared by the SPM/PPPI workers and Wish pilot."""
from contextlib import contextmanager
import os
from pathlib import Path
import shutil
import stat
import subprocess
import tempfile
import time

from .pppi_checkpoint import write_json

GIB = 1024 ** 3
SHM = Path("/dev/shm")


def _nonnegative(name, default):
    value = os.environ.get(name, str(default))
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return int(value)


def scratch_margin(root):
    """Validate the selected filesystem before creating a private directory."""
    if Path(root).resolve().is_relative_to(SHM.resolve()):
        fs = subprocess.run(["stat", "-f", "-c", "%T", "--", str(root)],
                            capture_output=True, text=True)
        if fs.returncode or fs.stdout.strip() != "tmpfs":
            raise ValueError(f"RAM scratch requires a mounted tmpfs at {root}")
        default = 25
    else:
        default = 0 if str(root) == os.environ.get("SLURM_TMPDIR") else 50
    return _nonnegative("GPPI_SCRATCH_RESERVE_GIB", default) * GIB


def available_memory():
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("Cannot verify MemAvailable for RAM scratch")


class InsufficientRAM(ValueError):
    """Transient memory pressure, not a configuration or mount error."""


class InsufficientScratch(RuntimeError):
    """Transient filesystem pressure."""


def check_ram(root, required):
    """tmpfs free space is not a guarantee of physical memory availability."""
    if not Path(root).resolve().is_relative_to(SHM.resolve()):
        return
    available = available_memory()
    margin = _nonnegative("GPPI_RAM_RESERVE_GIB", 50) * GIB
    print(f"RAM: {available/GIB:.1f} GiB available, {required/GIB:.1f} GiB scratch "
          f"including pending claims, {margin/GIB:.0f} GiB headroom required", flush=True)
    if available < required + margin:
        raise InsufficientRAM(f"Insufficient available RAM for /dev/shm: "
                              f"{available/GIB:.1f} GiB available, {required/GIB:.1f} required, "
                              f"{margin/GIB:.1f} headroom")


def _allocated(scans):
    """Credit only allocated blocks of persistent smoothed scans, never transient raw files."""
    if not scans.name.startswith("sub-") or scans.is_symlink():
        return 0  # Old unpaired numeric claims keep their full reservation.
    allocated = 0
    try:
        for run in scans.glob("run-*"):
            if run.is_symlink():
                continue
            for volume in run.glob("svol_*.nii"):
                info = volume.lstat()
                if stat.S_ISREG(info.st_mode) and info.st_nlink == 1:
                    allocated += getattr(info, "st_blocks", 0) * 512
    except OSError:
        return 0  # A finishing worker may already be cleaning up.
    return allocated


def _pending(base, own):
    import fcntl

    pending = 0
    for other in base.glob("claim-*"):
        if other == own:
            continue
        try:
            with other.open("rb") as f:
                try:
                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
                except BlockingIOError:
                    peak = int(f.read())
                    scans = base / other.name.removeprefix("claim-")
                    pending += max(0, peak - _allocated(scans))
        except FileNotFoundError:
            pass  # Another GLM just finished.
    return pending


@contextmanager
def reserve(base, needed, margin, *, work=None):
    """Serialize check-and-claim only. Waiting workers hold neither lock nor capacity."""
    import fcntl

    timeout = _nonnegative("GPPI_SCRATCH_WAIT_SECONDS", 0)
    deadline = time.monotonic() + timeout
    subject = work.parent.name if work else "worker"
    with tempfile.NamedTemporaryFile(dir=base, prefix=f"claim-{subject}-") as claim:
        own = Path(claim.name)
        # Keep the claim numeric for workers from older checkouts. Its random
        # suffix links it to exactly one scratch directory on this filesystem.
        scans = base / own.name.removeprefix("claim-")
        while True:
            try:
                with (base / "admission.lock").open("a") as gate:
                    fcntl.flock(gate, fcntl.LOCK_EX)
                    pending = _pending(base, own)
                    free = shutil.disk_usage(base).free
                    if free < needed + pending + margin:
                        raise InsufficientScratch(
                            f"Insufficient scratch space on {base}: {free/GIB:.1f} GiB free, "
                            f"{needed/GIB:.1f} required, {pending/GIB:.1f} reserved by other GLMs, "
                            f"{margin/GIB:.1f} headroom")
                    check_ram(base, needed + pending)
                    if work:
                        scans.mkdir(mode=0o700)
                    claim.write(str(needed).encode())
                    claim.flush()
                    fcntl.flock(claim, fcntl.LOCK_EX)
                break
            except (InsufficientScratch, InsufficientRAM) as exc:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise type(exc)(f"{exc}. Scratch admission timed out after {timeout}s; "
                                    "check retained attempts or reduce concurrency.") from exc
                delay = min(30, remaining)
                if work:
                    write_json(work.parent / "admission.json", dict(
                        status="waiting", work=str(work), reason=str(exc), updated=time.time(),
                        remaining_seconds=round(remaining)))
                print(f"{subject}: waiting for scratch; retry in {delay:.0f}s "
                      f"({remaining:.0f}s left): {exc}", flush=True)
                time.sleep(delay)
        if work:
            (work.parent / "admission.json").unlink(missing_ok=True)
        yield scans
