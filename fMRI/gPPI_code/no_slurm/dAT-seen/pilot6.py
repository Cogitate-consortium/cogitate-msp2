"""Select and validate the six-person Wish dAT-seen load test."""
import argparse
from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import sys

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[1] / "dAT-seen"))
import dat_inputs as data
from dat_scratch import peak_bytes
from gPPI_code.pppi_scratch import GIB, SHM, check_ram, scratch_margin

SITES = ("SC", "SD")
COHORT = HERE.parents[2] / "ses-v2-analysis-subs-fmri.csv"


@dataclass
class Candidate:
    sub: str
    runs: int
    faces: int
    objects: int
    sparse: int
    absent_fa: int
    scratch: int


def candidate(sub, *, repeat=False):
    current = data.OUTPUT / sub / "current.json"
    if sub == "sub-SC108" or (not repeat and current.exists()):
        return None
    record = data.participant(sub)
    if repeat:
        state = json.loads(current.read_text(encoding="utf-8"))
        if (state.get("status") != "complete" or state.get("scratch_cleaned") is not True
                or set(state.get("images", {})) != {"FFA", "LOC"}):
            raise ValueError(f"{sub}: need a completed two-seed pilot with scratch cleaned")
        work = Path(state["work"])
        previous = json.loads((work / "inputs.json").read_text(encoding="utf-8"))
        previous.pop("scan_root", None)
        if previous != record:
            raise ValueError(f"{sub}: participant inputs changed since the baseline")
        print(f"{sub} baseline: {work}")
    runs = record["runs"]
    if not runs or set(record["seeds"]) != {"FFA", "LOC"}:
        return None
    counts = [record["counts"][str(run["number"])] for run in runs]
    faces = [c["probedSeenFace"] for c in counts]
    objects = [c["probedSeenObject"] for c in counts]
    return Candidate(sub, len(runs), sum(faces), sum(objects),
                     sum(min(f, o) < 5 for f, o in zip(faces, objects)),
                     sum(c["probedFalsealarmNone"] == 0 for c in counts),
                     peak_bytes(runs))


def select(candidates):
    selected = []
    for site in SITES:
        pool = [p for p in candidates if p.sub.startswith("sub-" + site)]
        full = [p for p in pool if p.runs == 8]
        if len(full) < 2 or len(pool) < 3:
            raise ValueError(f"{site}: need three new participants with both seeds, "
                             "including two with eight usable runs")
        rich = max(full, key=lambda p: min(p.faces, p.objects))
        full.remove(rich)
        sparse = max(full, key=lambda p: (p.sparse, p.absent_fa))
        other = min((p for p in pool if p not in (rich, sparse)),
                    key=lambda p: (p.runs, -p.absent_fa))
        selected.extend([("rich", rich), ("sparse", sparse),
                         ("short" if other.runs < 8 else "fallback", other)])
    return selected


def read_pilot(path, eligible):
    subs = data.subjects(path)
    if (len(subs) != 6 or "sub-SC108" in subs or not set(subs).issubset(eligible)
            or any(sum(s.startswith("sub-" + site) for s in subs) != 3 for site in SITES)):
        raise ValueError("Expected three eligible SC and three SD participants, excluding SC108")
    return subs


def check_space(selected):
    root = Path(os.environ["GPPI_SCRATCH_ROOT"])
    if not root.is_absolute():
        raise ValueError("The pilot requires an absolute scratch root, not 'work'")
    reserve = scratch_margin(root)
    free = shutil.disk_usage(root).free
    required = sum(p.scratch for _, p in selected)
    print(f"{root}: {free/GIB:.1f} GiB free, {required/GIB:.1f} GiB estimated peak, "
          f"{(free-required)/GIB:.1f} GiB remaining ({reserve/GIB:.0f} GiB reserve)")
    if free < required + reserve:
        raise ValueError("Insufficient scratch for all six jobs; do not launch")
    check_ram(root, required)


def report(subs):
    """Show failed or partial jobs even if group validation cannot proceed."""
    for sub in subs:
        current = data.OUTPUT / sub / "current.json"
        if not current.is_file():
            print(f"{sub}: no checkpoint")
            continue
        state = json.loads(current.read_text(encoding="utf-8"))
        print(f"{sub}: {state['status']} scratch_cleaned={state.get('scratch_cleaned', False)} "
              f"excluded={state.get('excluded', {})} work={state['work']}")
        for seed in state.get("images", {}):
            qc = json.loads((Path(state["work"]) / seed / "qc.json").read_text(encoding="utf-8"))
            weights = qc["face_object"]["weights"]
            pos = sum(w for w in weights if w > 0)
            neg = sum(w for w in weights if w < 0)
            print(f"  {seed}: runs={qc['runs']} overlap={qc['overlap']} "
                  f"weight sums={pos:.6g}, {neg:.6g}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("prepare", "run", "rerun-ram", "check"))
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    eligible = data.subjects(COHORT)
    if args.stage == "prepare":
        if args.csv.exists():
            raise ValueError(f"Refusing to overwrite {args.csv}; use a new GPPI_PILOT_CSV")
        selected = select([p for sub in eligible if (p := candidate(sub)) is not None])
    else:
        subs = read_pilot(args.csv, eligible)
        if args.stage == "check":
            report(subs)
            return
        repeat = args.stage == "rerun-ram"
        if repeat and Path(os.environ["GPPI_SCRATCH_ROOT"]) != SHM:
            raise ValueError("rerun-ram requires /dev/shm")
        selected = []
        for sub in subs:
            p = candidate(sub, repeat=repeat)
            if p is None:
                raise ValueError(f"{sub}: already attempted or no longer usable with both seeds")
            selected.append(("verified", p))

    for profile, p in selected:
        print(f"{profile:8} {p.sub} runs={p.runs} faces={p.faces} objects={p.objects} "
              f"sparse_runs={p.sparse} absent_FA={p.absent_fa} scratch={p.scratch/GIB:.2f} GiB")
    check_space(selected)
    if args.stage == "prepare":
        with args.csv.open("x", encoding="utf-8") as f:
            f.write("sub_code;SYNCHRONY_min_seen\n")
            for _, p in selected:
                f.write(f"{p.sub.removeprefix('sub-')};TRUE\n")
        print(f"Pilot CSV: {args.csv}")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError) as exc:
        sys.exit(f"Pilot stopped: {exc}")
