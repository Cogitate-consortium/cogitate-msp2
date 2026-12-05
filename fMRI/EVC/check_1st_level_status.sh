#!/usr/bin/env bash
# Summarise 1st-level EVC localizer FEAT jobs from .run markers written by
# 04_run_EVC_1st_level.sh / slurm_templates/EVC_1st_lvl.sh.
#
# Expected jobs: one T1w FEAT per SYNCHRONY_min_seen subject (EVCLoc run-1).
#
# Usage:
#   bash check_1st_level_status.sh            # counts + ETA (lists errors/running only)
#   bash check_1st_level_status.sh --queue    # also list QUEUED and NOT_QUEUED jobs
#
# If some jobs are FEAT_OK with start/finish timestamps, prints an ETA for
# QUEUED + RUNNING using median duration and EVC_NJOBS (default 12, or
# GPPI_NJOBS if that is set). On Slurm, set EVC_NJOBS to how many FEAT jobs
# typically run at once if that is not 12.
#
# Writes job_files/run_EVC_1st_level/_1st_level_status.tsv
# Markers are this folder's job_files/ (not EVC/no_slurm/).

set -euo pipefail

SHOW_QUEUE=0
usage() {
    cat <<EOF
Usage: bash $(basename "$0") [--queue]

  (default)   counts, errors/running lists, ETA
  --queue     also print QUEUED and NOT_QUEUED job lists
  -h, --help  this message
EOF
}
while [ $# -gt 0 ]; do
    case "$1" in
        --queue) SHOW_QUEUE=1 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
    shift
done

EVC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=evc_config.sh
source "${EVC_DIR}/evc_config.sh"

JOB_FILES_ROOT="${EVC_CODE_ROOT}/job_files/run_EVC_1st_level"
OUT_TSV="${JOB_FILES_ROOT}/_1st_level_status.tsv"
FEAT_ROOT="${FSLFEAT_ROOT}/EVC"
EVC_NJOBS="${EVC_NJOBS:-${GPPI_NJOBS:-12}}"

if [ ! -f "$SUBJECT_CSV" ]; then
    echo "ERROR: subject CSV not found: $SUBJECT_CSV" >&2
    exit 1
fi

if ! evc_load_subjects; then
    exit 1
fi

last_status() {
    local f="$1"
    if [ ! -f "$f" ]; then
        return 0
    fi
    grep -E '^status=' "$f" 2>/dev/null | tail -n 1 | sed 's/^status=//' || true
}

# Prints: bucket<TAB>note
classify() {
    local marker="$1"
    local feat_dir="$2"
    if [ ! -f "$marker" ]; then
        if [ -d "$feat_dir" ] && [ -f "${feat_dir}/report.html" ]; then
            printf '%s\t%s\n' "OK" "existing feat (no marker)"
        else
            printf '%s\t%s\n' "NOT_QUEUED" "no .run marker"
        fi
        return 0
    fi
    local st started finished
    st="$(last_status "$marker")"
    started=0
    finished=0
    grep -q '========== job start' "$marker" 2>/dev/null && started=1 || true
    grep -q '========== job finished' "$marker" 2>/dev/null && finished=1 || true

    case "$st" in
        FEAT_OK|OK)
            if [ -d "$feat_dir" ]; then
                printf '%s\t%s\n' "OK" "${st}"
            else
                printf '%s\t%s\n' "OK" "${st} (feat dir missing)"
            fi
            ;;
        FEAT_FAILED)
            printf '%s\t%s\n' "ERROR" "FEAT_FAILED"
            ;;
        PREFLIGHT_FAILED)
            printf '%s\t%s\n' "ERROR" "PREFLIGHT_FAILED"
            ;;
        SBATCH_FAILED)
            printf '%s\t%s\n' "ERROR" "SBATCH_FAILED"
            ;;
        QUEUED|SUBMITTED|"")
            if [ "$started" -eq 1 ] && [ "$finished" -eq 0 ]; then
                printf '%s\t%s\n' "RUNNING" "job started, no finish yet"
            else
                printf '%s\t%s\n' "QUEUED" "${st:-QUEUED}"
            fi
            ;;
        *)
            if [ "$started" -eq 1 ] && [ "$finished" -eq 0 ]; then
                printf '%s\t%s\n' "RUNNING" "status=${st}"
            else
                printf '%s\t%s\n' "ERROR" "status=${st}"
            fi
            ;;
    esac
}

mkdir -p "$JOB_FILES_ROOT"
{
    printf '%s\n' $'bucket\tsub\tstatus\tnote\tmarker\tfeat_dir'
} >"$OUT_TSV"

n_ok=0
n_err=0
n_run=0
n_queue=0
n_none=0
n_ok_missing_feat=0

echo ">> subjects=${#SUBJECTS[@]}  jobs_expected=${#SUBJECTS[@]}  (${EVC_SUBJECT_FILTER_DESC}; 1 FEAT each)"
echo ">> markers: $JOB_FILES_ROOT"
echo ">> feat:    $FEAT_ROOT"
echo

for subj in "${SUBJECTS[@]}"; do
    subj_id="sub-${subj}"
    job_dir="${JOB_FILES_ROOT}/${subj}"
    marker="${job_dir}/${subj_id}_${FEAT_BASENAME}.run"
    feat_dir="${FEAT_ROOT}/${subj_id}/${subj_id}_${FEAT_BASENAME}.feat"
    IFS=$'\t' read -r bucket note < <(classify "$marker" "$feat_dir")
    printf '%s\t%s\t%s\t%s\t%s\t%s\n' \
        "$bucket" "$subj" \
        "$(last_status "$marker")" \
        "$note" "$marker" "$feat_dir" >>"$OUT_TSV"
    case "$bucket" in
        OK)
            n_ok=$((n_ok + 1))
            if [[ "$note" == *"feat dir missing"* ]]; then
                n_ok_missing_feat=$((n_ok_missing_feat + 1))
            fi
            ;;
        ERROR) n_err=$((n_err + 1)) ;;
        RUNNING) n_run=$((n_run + 1)) ;;
        QUEUED) n_queue=$((n_queue + 1)) ;;
        NOT_QUEUED) n_none=$((n_none + 1)) ;;
    esac
done

n_total=$((n_ok + n_err + n_run + n_queue + n_none))

echo "========== 1st-level status =========="
echo "OK (completed correctly):  ${n_ok}"
echo "ERROR (failed):            ${n_err}"
echo "RUNNING (started, not done): ${n_run}"
echo "QUEUED (waiting for slot): ${n_queue}"
echo "NOT_QUEUED (no marker):    ${n_none}"
echo "total expected:            ${n_total}"
if [ "$n_ok_missing_feat" -gt 0 ]; then
    echo "WARN: ${n_ok_missing_feat} FEAT_OK marker(s) have no .feat directory (check BIDS_ROOT)"
fi
echo "======================================"
echo ">> table: $OUT_TSV"
if [ "$SHOW_QUEUE" -eq 0 ] && { [ "$n_queue" -gt 0 ] || [ "$n_none" -gt 0 ]; }; then
    echo ">> pass --queue to list QUEUED / NOT_QUEUED jobs"
fi

print_bucket() {
    local label="$1"
    local bucket="$2"
    local n
    n="$(awk -F '\t' -v b="$bucket" 'NR>1 && $1==b {c++} END {print c+0}' "$OUT_TSV")"
    if [ "$n" -eq 0 ]; then
        return
    fi
    echo
    echo "---- ${label} (${n}) ----"
    awk -F '\t' -v b="$bucket" 'NR>1 && $1==b {printf "  %s  %s\n", $2, $4}' "$OUT_TSV"
}

print_bucket "errors" "ERROR"
print_bucket "running" "RUNNING"
if [ "$SHOW_QUEUE" -eq 1 ]; then
    print_bucket "queued" "QUEUED"
    print_bucket "not queued" "NOT_QUEUED"
fi

OUT_TSV="$OUT_TSV" EVC_NJOBS="$EVC_NJOBS" python3 <<'PY'
import datetime as dt
import os
import re
import statistics
import sys
from pathlib import Path

tsv = Path(os.environ["OUT_TSV"])
nslot = max(1, int(os.environ.get("EVC_NJOBS", "12")))
start_re = re.compile(r"job start (\S+)")
fin_re = re.compile(r"job finished (\S+)")
now = dt.datetime.now().astimezone()

durs = []
running_elapsed = []
n_queue = 0
n_running = 0

if not tsv.is_file():
    sys.exit(0)

with tsv.open(encoding="utf-8", errors="replace") as fh:
    next(fh, None)
    for line in fh:
        parts = line.rstrip("\n").split("\t")
        if len(parts) < 5:
            continue
        bucket, marker = parts[0], Path(parts[4])
        if bucket == "QUEUED":
            n_queue += 1
            continue
        if not marker.is_file():
            continue
        text = marker.read_text(encoding="utf-8", errors="replace")
        sm, fm = start_re.search(text), fin_re.search(text)
        if bucket == "OK" and sm and fm:
            try:
                t0 = dt.datetime.fromisoformat(sm.group(1))
                t1 = dt.datetime.fromisoformat(fm.group(1))
            except ValueError:
                continue
            sec = (t1 - t0).total_seconds()
            if sec > 0:
                durs.append(sec)
        elif bucket == "RUNNING":
            n_running += 1
            if sm:
                try:
                    t0 = dt.datetime.fromisoformat(sm.group(1))
                except ValueError:
                    continue
                running_elapsed.append(max(0.0, (now - t0).total_seconds()))

def fmt(seconds: float) -> str:
    s = max(0, int(round(seconds)))
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    if h:
        return f"{h}h {m:02d}m"
    return f"{m}m {sec:02d}s"

print()
if not durs:
    print(">> ETA: no finished jobs with start/finish timestamps yet")
    sys.exit(0)

med = statistics.median(durs)
slots = max(1, min(nslot, n_queue + n_running) if (n_queue + n_running) else nslot)
work = n_queue * med + sum(max(0.0, med - e) for e in running_elapsed)
eta = work / slots
finish_at = now + dt.timedelta(seconds=eta)
print(
    f">> ETA from {len(durs)} FEAT_OK job(s): "
    f"median={fmt(med)}  min={fmt(min(durs))}  max={fmt(max(durs))}"
)
print(
    f">> remaining: queued={n_queue}  running={n_running}  "
    f"slots={slots} (EVC_NJOBS={nslot})"
)
if n_queue + n_running == 0:
    print(">> nothing left in queue/running")
else:
    print(f">> estimated remaining ≈ {fmt(eta)}  (around {finish_at.isoformat(timespec='minutes')})")
    if len(durs) < 3:
        print(">> (rough: fewer than 3 finished jobs)")
PY
