"""Atomic participant status files and compatibility with earlier fit signatures."""
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile


def write_json(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", dir=path.parent, delete=False,
                                     encoding="utf-8") as f:
        json.dump(data, f, indent=2, allow_nan=False)
    os.replace(f.name, path)


def _read_record(path):
    record = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(record, dict):
        raise ValueError(f"Expected a JSON record: {path}")
    return record


def read_report_fit(folder, subject):
    """Return state, attempt directory and inputs for EVC and participant QC."""
    directory = folder / subject
    preflight = folder / "preflight" / f"{subject}.json"
    current = directory / "current.json"
    expected = _read_record(preflight) if preflight.exists() else None
    if expected is not None:
        if (expected["subject"] != subject or expected.get("analysis", folder.name) != folder.name
                or not isinstance(expected["runs"], list)):
            raise ValueError(f"Invalid preflight record: {preflight}")
        # Ineligible participants are never queued, so current.json can still
        # point to a successful attempt from before the inclusion rule changed.
        if not expected["runs"] or expected.get("seeds") == {} or not current.exists():
            return {}, None, expected
    elif not current.exists():
        raise ValueError(f"missing participant fit: {current}")

    state = _read_record(current)
    # A copied Wish dataset keeps the attempt name but not its absolute path.
    recorded = Path(state["work"])
    local = directory / recorded.name
    if local.is_dir():
        work = local
    elif recorded.is_dir():
        work = recorded
    else:
        raise ValueError(f"Missing attempt directory {recorded.name}")
    inputs = work / "inputs.json"
    if expected is None and not inputs.exists():
        # Legacy EVC/coverage exports can lack both preflight and fitted inputs.
        return state, work, {}
    manifest = _read_record(inputs)
    manifest.pop("scan_root", None)  # Attempt-specific scratch, not a fit input.
    if expected is not None and manifest != expected:
        raise ValueError(f"Stale fit: {inputs} differs from preflight; rerun subjects")
    return state, work, manifest


def report_exclusion(manifest, state, seed):
    if manifest and not manifest.get("runs"):
        return "No usable runs"
    if manifest and "seeds" in manifest and not manifest["seeds"]:
        return "No usable seeds"
    reason = manifest.get("seed_errors", {}).get(seed)
    if reason:
        return reason
    if "seeds" in manifest and seed not in manifest["seeds"]:
        return f"No usable {seed} seed"
    return (state.get("excluded") or {}).get(seed)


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
