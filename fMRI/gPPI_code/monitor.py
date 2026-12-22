"""Read-only Wish cohort snapshot. Run under watch for periodic updates."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import shutil
import sys
import time


def read(path):
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        return None


def report(out, cohort):
    counts, images = Counter(), Counter()
    details, excluded = [], []
    smoothed = total = 0
    for sub in cohort:
        record = read(out / "preflight" / f"{sub}.json")
        if record is None:
            counts["no preflight"] += 1
            continue
        if not record["runs"] or not record["seeds"]:
            excluded.append(sub)
            continue
        scans = sum(run["scans"] for run in record["runs"])
        total += scans
        directory = out / sub
        admission = read(directory / "admission.json")
        if admission:
            status = admission["status"]
            if status == "waiting":
                if time.time() - admission["updated"] > 90:
                    status = "stale wait"
                details.append(f"{sub}  {status} ({admission['remaining_seconds']}s left): "
                               f"{admission['reason']}")
            else:
                details.append(f"{sub}  admission failed: {admission['reason']}")
            counts[status] += 1
            continue
        state = read(directory / "current.json")
        if not state:
            counts["pending"] += 1
            continue
        status = state["status"]
        counts[status] += 1
        if status == "complete":
            images.update(state["images"].keys())
            smoothed += scans
        elif status == "failed":
            details.append(f"{sub}  failed: {state.get('error', 'see worker log')}")
        elif status == "running":
            work = Path(state["work"])
            if state.get("glm_ready"):
                done = scans
                stage = next((s for s in ("LOC", "FFA") if (work / f"{s}.log").exists()), "GLM ready")
            else:
                done = sum(1 for _ in Path(state["scan_root"]).glob("run-*/svol_*.nii"))
                stage = "GLM fitting" if done == scans else "smoothing"
            smoothed += done
            details.append(f"{sub}  {stage:12}  {done}/{scans} ({100*done/scans:.1f}%)")

    usable = len(cohort) - len(excluded) - counts["no preflight"]
    print(f"{out.name} | {len(cohort)} eligible | {len(excluded)} excluded | "
          f"{counts['no preflight']} no preflight")
    print(f"Complete: {counts['complete']}/{usable} | FFA: {images['FFA']} | LOC: {images['LOC']} | "
          f"Smoothed (running + complete): {smoothed:,}/{total:,}")
    print(" | ".join(f"{s.capitalize()}: {counts[s]}" for s in
                     ("running", "waiting", "pending", "failed", "stale wait")))
    for line in details:
        print(line)
    if excluded:
        print("Excluded:", ", ".join(excluded))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("analysis", choices=["dAT-seen", "AT-seen-go", "AT-seen-no-go"])
    args = parser.parse_args()
    sys.path.insert(0, str(Path(__file__).resolve().parent / args.analysis))
    from dat_inputs import OUTPUT, subjects
    from gPPI_code.pppi_scratch import GIB, available_memory

    if not (OUTPUT / "preflight").is_dir():
        parser.error(f"No preflight records under {OUTPUT}; check BIDS_ROOT")
    report(OUTPUT, subjects())
    scratch = os.environ.get("GPPI_SCRATCH_ROOT", "/dev/shm")
    for root in ([OUTPUT] if scratch == "work" else [scratch, OUTPUT]):
        print(f"{root}: {shutil.disk_usage(root).free / GIB:.1f} GiB free")
    if Path("/proc/meminfo").is_file():
        print(f"Available RAM: {available_memory() / GIB:.1f} GiB")


if __name__ == "__main__":
    main()
