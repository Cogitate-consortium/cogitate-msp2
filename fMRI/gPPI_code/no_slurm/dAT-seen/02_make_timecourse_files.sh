#!/usr/bin/env bash

#@author: matthias.ekman
#
# Modified by Yamil Vidal (05/2026)
# Local (no Slurm) per-run fslmeants jobs (see job_templates/make_timecourse_files.sh).
# Seeds are extracted after dropping ndelete=3 dummy volumes (same as FEAT).
# TIMECOURSE_OK / in-flight markers are skipped; failed markers are retried.
# Reset OK timecourses with 00_reset_for_rerun.sh --with-timecourses.
# Official and no_slurm dAT-seen share derivatives/gppi_timecourse/ task-VG
# files; 02 flock-serializes overlapping jobs. Do not run 00 --with-timecourses
# while the other dAT-seen 02 is running.
# Concurrent jobs: GPPI_NJOBS defaults to 16 here (fslroi/fslmeants are light).
# 04/07/10 still default to 8. Override with e.g. GPPI_NJOBS=8 bash 02_...
# Prints an ETA from TIMECOURSE_OK start/finish times and GPPI_NJOBS; refreshes
# every 60s while jobs run.
#"""

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_CODE_ROOT="$(cd "${_SCRIPT_DIR}/../../.." && pwd)"
# shellcheck source=../../../demo_paths.sh
source "${_CODE_ROOT}/demo_paths.sh"
# shellcheck source=local_parallel.sh
source "${_SCRIPT_DIR}/local_parallel.sh"
export GPPI_NJOBS="${GPPI_NJOBS:-16}"
gppi_local_init || exit 1

GPPI_CODE_ROOT="${_SCRIPT_DIR}"
JOB_FILES_ROOT="${GPPI_CODE_ROOT}/job_files/make_timecourse_files"
# shellcheck source=gppi_job_markers.sh
source "${GPPI_CODE_ROOT}/gppi_job_markers.sh"
JOB_TEMPLATE="${GPPI_CODE_ROOT}/job_templates/make_timecourse_files.sh"
SEEDS_ROOT="${BIDS_ROOT}/derivatives/gppi_seeds"
TIMECOURSE_ROOT="${BIDS_ROOT}/derivatives/gppi_timecourse"
FMRIPREP_ROOT="${BIDS_ROOT}/derivatives/fmriprep"

if [ ! -f "$SUBJECT_CSV" ]; then
    echo "ERROR: subject CSV not found: $SUBJECT_CSV" >&2
    exit 1
fi

if [ ! -f "$JOB_TEMPLATE" ]; then
    echo "ERROR: job template not found: $JOB_TEMPLATE" >&2
    exit 1
fi

_sublist_tmp="$(mktemp)"
SUBJECT_CSV="$SUBJECT_CSV" python3 <<'PY' >"$_sublist_tmp"
import os
import sys
import pandas as pd

path = os.environ["SUBJECT_CSV"]
subj_df = pd.read_csv(path, sep=None, engine="python")
if "sub_code" not in subj_df.columns and len(subj_df.columns) == 1 and ";" in subj_df.columns[0]:
    subj_df = pd.read_csv(path, sep=";")

col = "SYNCHRONY_min_seen"
if col not in subj_df.columns:
    print(f"ERROR: missing column {col} in {path}", file=sys.stderr)
    sys.exit(1)
subj_df = subj_df.loc[subj_df[col].astype(str).str.upper().eq("TRUE")]

for sub in subj_df["sub_code"].values:
    print(sub)
PY
_py_st=$?
if [ "$_py_st" -ne 0 ]; then
    rm -f "$_sublist_tmp"
    exit "$_py_st"
fi
mapfile -t SUBJECTS < "$_sublist_tmp"
rm -f "$_sublist_tmp"

if [ ${#SUBJECTS[@]} -eq 0 ]; then
    echo "ERROR: no subjects after loading/filtering $SUBJECT_CSV" >&2
    exit 1
fi

echo ">> Number of subjects to use: ${#SUBJECTS[@]} (SYNCHRONY_min_seen == TRUE; list: $SUBJECT_CSV)"

# To test/run just one participant, uncomment and set the line below (use the sub_code, e.g., SUBJECTS=(SC108))
# SUBJECTS=(SC108)

declare -a RUNS=(1 2 3 4 5 6 7 8)

mkdir -p "$JOB_FILES_ROOT"
job_list="${JOB_FILES_ROOT}/_queued_jobs.txt"
marker_list="${JOB_FILES_ROOT}/_queued_markers.txt"
: > "$job_list"
: > "$marker_list"
n_queued=0
n_skipped=0

gppi_report_timecourse_eta() {
    JOB_FILES_ROOT="$JOB_FILES_ROOT" \
    GPPI_NJOBS="$GPPI_NJOBS" \
    MARKER_LIST="$marker_list" \
    python3 <<'PY'
import datetime as dt
import os
import re
import statistics
import sys
from pathlib import Path

root = Path(os.environ["JOB_FILES_ROOT"])
marker_list = Path(os.environ["MARKER_LIST"])
nslot = max(1, int(os.environ.get("GPPI_NJOBS", "16")))
start_re = re.compile(r"job start (\S+)")
fin_re = re.compile(r"job finished (\S+)")
status_re = re.compile(r"^status=(.+)$", re.M)
now = dt.datetime.now().astimezone()


def last_status(text: str) -> str:
    found = status_re.findall(text)
    return found[-1] if found else ""


def fmt(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m {sec:02d}s"


durs = []
for marker in root.rglob("*_timecourse.run"):
    try:
        text = marker.read_text(encoding="utf-8", errors="replace")
    except OSError:
        continue
    if last_status(text) != "TIMECOURSE_OK":
        continue
    sm, fm = start_re.search(text), fin_re.search(text)
    if not sm or not fm:
        continue
    try:
        t0 = dt.datetime.fromisoformat(sm.group(1))
        t1 = dt.datetime.fromisoformat(fm.group(1))
    except ValueError:
        continue
    sec = (t1 - t0).total_seconds()
    if sec > 0:
        durs.append(sec)

n_queue = 0
n_running = 0
running_elapsed = []
if marker_list.is_file():
    for line in marker_list.read_text(encoding="utf-8", errors="replace").splitlines():
        path = Path(line.strip())
        if not path.is_file():
            n_queue += 1
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError:
            n_queue += 1
            continue
        st = last_status(text)
        if st == "TIMECOURSE_OK":
            continue
        sm, fm = start_re.search(text), fin_re.search(text)
        if sm and not fm:
            n_running += 1
            try:
                t0 = dt.datetime.fromisoformat(sm.group(1))
                running_elapsed.append(max(0.0, (now - t0).total_seconds()))
            except ValueError:
                pass
            continue
        n_queue += 1

left = n_queue + n_running
print()
if not durs:
    print(
        f">> ETA: no TIMECOURSE_OK start/finish times yet  "
        f"queued={n_queue}  running={n_running}  slots={nslot}"
    )
    if left:
        print(">> estimated remaining: wait until the first job finishes")
    sys.exit(0)

med = statistics.median(durs)
slots = max(1, min(nslot, left) if left else nslot)
work = n_queue * med + sum(max(0.0, med - e) for e in running_elapsed)
eta = work / slots
finish_at = now + dt.timedelta(seconds=eta)
print(
    f">> ETA from {len(durs)} TIMECOURSE_OK job(s): "
    f"median={fmt(med)}  min={fmt(min(durs))}  max={fmt(max(durs))}"
)
print(
    f">> remaining: queued={n_queue}  running={n_running}  "
    f"slots={slots} (GPPI_NJOBS={nslot})"
)
if left == 0:
    print(">> nothing left in queue/running")
else:
    print(f">> estimated remaining ≈ {fmt(eta)}  (around {finish_at.isoformat(timespec='minutes')})")
    if len(durs) < 3:
        print(">> (rough: fewer than 3 finished jobs)")
PY
}

_eta_stop() {
    if [ -n "${_ETA_PID:-}" ]; then
        kill "${_ETA_PID}" 2>/dev/null || true
        wait "${_ETA_PID}" 2>/dev/null || true
        _ETA_PID=""
    fi
}
trap '_eta_stop' EXIT INT TERM

for subj in "${SUBJECTS[@]}"; do
    subj_id="sub-${subj}"
    job_dir="${JOB_FILES_ROOT}/${subj}"
    mkdir -p "$job_dir"
    echo ">> queue timecourse jobs for: ${subj_id}"

    for i_run in "${RUNS[@]}"; do
        run_base="${subj_id}_ses-V2_task-VG_run-${i_run}"
        seed_path="${SEEDS_ROOT}/${subj_id}"
        tc_path="${TIMECOURSE_ROOT}/${subj_id}"
        seed_LOC="${seed_path}/${subj_id}_rel_irrel_bh_object_LOC_n_voxels_300_space-MNI152NLin2009cAsym.nii.gz"
        seed_FFA="${seed_path}/${subj_id}_rel_irrel_bh_face_FFA_n_voxels_300_space-MNI152NLin2009cAsym.nii.gz"
        func_data="${FMRIPREP_ROOT}/${subj_id}/ses-V2/func/${run_base}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz"
        ts_LOC="${tc_path}/${run_base}_timecourse_LOC.txt"
        ts_FFA="${tc_path}/${run_base}_timecourse_FFA.txt"

        run_marker="${job_dir}/${subj_id}_ses-V2_task-VG_run-${i_run}_timecourse.run"
        job_script="${job_dir}/local_${subj_id}_run-${i_run}_timecourse.sh"
        job_log="${job_dir}/timecourse_${subj_id}_run-${i_run}.log"

        if gppi_marker_is_complete_or_inflight "$run_marker"; then
            echo " > Skipping, marker exists: $run_marker"
            n_skipped=$((n_skipped + 1))
            continue
        fi
        if [ -f "$run_marker" ]; then
            echo " > Retrying (status=$(gppi_marker_last_status "$run_marker")): $run_marker"
        fi

        cat > "$run_marker" <<EOF
# gPPI seed timecourses — marker / local job summary
status=QUEUED
date_queued=$(date -Iseconds)
submit_host=$(hostname)
user=${USER:-unknown}
subj_id=${subj_id}
subj_code=${subj}
run=${i_run}
func_data=${func_data}
seed_loc=${seed_LOC}
seed_ffa=${seed_FFA}
ts_loc=${ts_LOC}
ts_ffa=${ts_FFA}
job_log=${job_log}
job_script=${job_script}
---
EOF
        gppi_assemble_job "$job_script" "$JOB_TEMPLATE" "### GPPI_EXPORT_BLOCK_INSERT ###" \
            "$(printf 'export RUN_MARKER=%q' "$run_marker")" \
            "$(printf 'export JOB_LOG=%q' "$job_log")" \
            "$(printf 'export FUNC_DATA=%q' "$func_data")" \
            "$(printf 'export SEED_LOC=%q' "$seed_LOC")" \
            "$(printf 'export SEED_FFA=%q' "$seed_FFA")" \
            "$(printf 'export TS_LOC=%q' "$ts_LOC")" \
            "$(printf 'export TS_FFA=%q' "$ts_FFA")"
        printf '%s\n' "$job_script" >> "$job_list"
        printf '%s\n' "$run_marker" >> "$marker_list"
        n_queued=$((n_queued + 1))
    done
done

echo ">> queued=${n_queued} skipped=${n_skipped} GPPI_NJOBS=${GPPI_NJOBS}"
if [ "$n_queued" -gt 0 ]; then
    gppi_report_timecourse_eta || true
    (
        while true; do
            sleep 60
            gppi_report_timecourse_eta || true
        done
    ) &
    _ETA_PID=$!
fi
n_run_failed=0
if ! gppi_run_job_list "$job_list"; then
    n_run_failed=1
fi
_eta_stop
echo ">> timecourse local run finished (run_failed=${n_run_failed})"
if [ "$n_run_failed" -ne 0 ]; then
    echo "ERROR: one or more timecourse jobs failed (see job_files/make_timecourse_files/*.run)" >&2
    exit 1
fi
