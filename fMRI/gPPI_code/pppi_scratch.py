"""Scratch admission policy shared by the SPM/PPPI workers and Wish pilot."""
import os
from pathlib import Path
import subprocess

GIB = 1024 ** 3
SHM = Path("/dev/shm")


def _reserve_bytes(name, default):
    value = os.environ.get(name, str(default))
    if not value.isascii() or not value.isdecimal():
        raise ValueError(f"{name} must be a nonnegative integer, got {value!r}")
    return int(value) * GIB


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
    return _reserve_bytes("GPPI_SCRATCH_RESERVE_GIB", default)


def available_memory():
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        if line.startswith("MemAvailable:"):
            return int(line.split()[1]) * 1024
    raise ValueError("Cannot verify MemAvailable for RAM scratch")


def check_ram(root, required):
    """tmpfs free space is not a guarantee of physical memory availability."""
    if not Path(root).resolve().is_relative_to(SHM.resolve()):
        return
    available = available_memory()
    margin = _reserve_bytes("GPPI_RAM_RESERVE_GIB", 50)
    print(f"RAM: {available/GIB:.1f} GiB available, {required/GIB:.1f} GiB scratch "
          f"including pending claims, {margin/GIB:.0f} GiB headroom required", flush=True)
    if available < required + margin:
        raise ValueError("Insufficient available RAM for /dev/shm; reduce concurrency or use disk")
