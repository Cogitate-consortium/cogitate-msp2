"""Atomic participant status files and compatibility with earlier fit signatures."""
from functools import lru_cache
import hashlib
import json
import os
import subprocess
import tempfile


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                     encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(f.name, path)


@lru_cache(maxsize=None)
def _historical_source(here, revision, name):
    return subprocess.check_output(["git", "show", f"{revision}:./{name}"],
                                   cwd=here, stderr=subprocess.DEVNULL)


def fit_signature(here, record, tools, *, previous=False, pilot=False):
    """Reproduce known scheduling-only changes without trusting arbitrary old fits."""
    before_wait = "eed9024f97235b0871421bd4dcf2a2c24f5f5072"
    before_group = "cc920421e6529dfb7ca60b579e744ec639afbd89"
    digest = hashlib.sha256(json.dumps([record, tools], sort_keys=True).encode())
    for name in ("dat_inputs.py", "dat_group.py", "dat_scratch.py", "pipeline.py",
                 "dat_glm.m", "dat_pppi.m", "dat_check_fit.m", "dat_stage.m"):
        revision = None
        if previous or pilot:
            if name in ("dat_scratch.py", "pipeline.py"):
                revision = before_wait
            if pilot and name in ("dat_group.py", "pipeline.py"):
                revision = before_group
        if revision:
            try:
                source = _historical_source(here, revision, name)
            except (OSError, subprocess.CalledProcessError):
                return None  # Cannot verify old signatures in an archive/shallow clone.
        else:
            source = (here / name).read_bytes()
        digest.update(source)
    return digest.hexdigest()
