#!/usr/bin/env bash
# Reset AT-seen-no-go gPPI so 01 then 03–14 can be re-run from a clean slate.
#
# Removes previous FEAT trees, generated FSFs, job markers (except 02 by default),
# 3rd-level reports, EVC ROI tables, copied 2nd-level maps, and BF maps.
# Does **not** delete seed masks or Correctreject EV files.
# Pass --with-timecourses to also delete Replay seed timecourse txt files and
# 02 job markers (official/no_slurm AT-seen-go and AT-seen-no-go share
# derivatives/gppi_timecourse) so 02 can re-extract them after dropping
# ndelete=3 dummy volumes.
#
# Default is dry-run. Pass --execute to delete.
#
# Usage:
#   bash 00_reset_for_rerun.sh
#     Dry-run: print the FEAT trees, generated FSFs, job markers (not 02),
#     3rd-level reports, EVC ROI tables, copied 2nd-level maps, and BF maps
#     that would be removed. Does not delete anything.
#   bash 00_reset_for_rerun.sh --execute
#     Same paths as the dry-run, actually deleted. Seed masks, Replay
#     timecourses, and Correctreject EV files stay.
#   bash 00_reset_for_rerun.sh --with-timecourses --execute
#     Also delete Replay FFA/LOC seed timecourse txt files and 02 job markers
#     (this pipeline and the other official/no_slurm AT-seen-go/no-go clones;
#     they share derivatives/gppi_timecourse). Then re-run 02 before 03.

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_CODE_ROOT="$(cd "${_SCRIPT_DIR}/../../.." && pwd)"
# shellcheck source=../../../demo_paths.sh
source "${_CODE_ROOT}/demo_paths.sh"

set -euo pipefail

GPPI_CODE_ROOT="${CODE_PATH}/gPPI_code/FSL_implementation/AT-seen-no-go"
FSLFEAT_GPPI="${BIDS_ROOT}/derivatives/fslFeat/gPPI_AT-seen-no-go"
FSF_FILES_ROOT="${GPPI_CODE_ROOT}/fsf_files"
JOB_FILES_ROOT="${GPPI_CODE_ROOT}/job_files"
REPORT_3RD_DIR="${GPPI_CODE_ROOT}/3rd level report"
TIMECOURSE_ROOT="${BIDS_ROOT}/derivatives/gppi_timecourse"
GPPI_DERIV="${BIDS_ROOT}/derivatives/gppi"
BF_DIR="${BIDS_ROOT}/derivatives/bf/AT-seen-no-go"

EXECUTE=0
WITH_TIMECOURSES=0

usage() {
    cat <<EOF
Reset AT-seen-no-go gPPI outputs for a full re-run (01, then 03–14).

Usage: bash 00_reset_for_rerun.sh [--execute] [--with-timecourses]

  (default)           print what would be deleted
  --execute           actually delete
  --with-timecourses  also remove Replay FFA/LOC seed timecourses and 02 job
                      markers (this pipeline and the other official/no_slurm
                      AT-seen-go/no-go clones; shared txt files)
  -h, --help          this message

Kept by default: gppi_seeds/, Replay timecourses (02), CorrectrejectFace/Object EV files.
FEAT will not overwrite existing .feat/.gfeat dirs; this script removes them.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --execute) EXECUTE=1 ;;
        --with-timecourses) WITH_TIMECOURSES=1 ;;
        -h|--help) usage; exit 0 ;;
        *)
            echo "ERROR: unknown argument: $1" >&2
            usage >&2
            exit 1
            ;;
    esac
    shift
done

if [ -z "${BIDS_ROOT:-}" ]; then
    echo "ERROR: BIDS_ROOT is not set" >&2
    exit 1
fi

# Refuse to rm anything that is not under BIDS_ROOT or this pipeline folder.
_assert_safe() {
    local path="$1"
    local bids="${BIDS_ROOT%/}"
    local code="${GPPI_CODE_ROOT%/}"
    local code_root="${CODE_PATH%/}"
    case "$path" in
        "$bids"|"$bids"/*|"$code"|"$code"/*|"$code_root"|"$code_root"/*) ;;
        *)
            echo "ERROR: refusing to touch path outside BIDS_ROOT/pipeline: ${path}" >&2
            exit 1
            ;;
    esac
    case "$path" in
        "$bids"|"$code"|"$code_root"|"$bids/derivatives"|"$bids/derivatives/fslFeat"|"$code_root/gPPI_code"|"$code_root/gPPI_code/FSL_implementation")
            echo "ERROR: refusing to delete root path: ${path}" >&2
            exit 1
            ;;
    esac
}

_collect_targets() {
    local p
    TARGETS=()

    TARGETS+=("${FSLFEAT_GPPI}")
    TARGETS+=("${REPORT_3RD_DIR}")
    TARGETS+=("${BF_DIR}")
    TARGETS+=("${GPPI_DERIV}/AT-seen-no-go")

    if [ -d "$FSF_FILES_ROOT" ]; then
        while IFS= read -r p; do
            TARGETS+=("$p")
        done < <(find "$FSF_FILES_ROOT" -mindepth 1 -maxdepth 1)
    fi

    if [ -d "$JOB_FILES_ROOT" ]; then
        while IFS= read -r p; do
            if [ "$WITH_TIMECOURSES" -eq 0 ] && [ "$(basename "$p")" = "make_timecourse_files" ]; then
                continue
            fi
            TARGETS+=("$p")
        done < <(find "$JOB_FILES_ROOT" -mindepth 1 -maxdepth 1)
    fi

    if [ -d "$GPPI_DERIV" ]; then
        while IFS= read -r p; do
            TARGETS+=("$p")
        done < <(find "$GPPI_DERIV" -maxdepth 1 \( \
            -name 'gppi_AT-seen-no-go_evc_*' -o \
            -name 'gppi_AT-seen-no-go_evc_averaging_inclusion_report.txt' \
            \) )
    fi

    if [ "$WITH_TIMECOURSES" -eq 1 ] && [ -d "$TIMECOURSE_ROOT" ]; then
        while IFS= read -r p; do
            TARGETS+=("$p")
        done < <(find "$TIMECOURSE_ROOT" -type f -name 'sub-*_ses-V2_task-Replay_run-*_timecourse_*.txt')
        for sibling in \
            "${CODE_PATH}/gPPI_code/FSL_implementation/AT-seen-go/job_files/make_timecourse_files" \
            "${CODE_PATH}/gPPI_code/FSL_implementation/AT-seen-no-go/job_files/make_timecourse_files" \
            "${CODE_PATH}/gPPI_code/FSL_implementation/no_slurm/AT-seen-go/job_files/make_timecourse_files" \
            "${CODE_PATH}/gPPI_code/FSL_implementation/no_slurm/AT-seen-no-go/job_files/make_timecourse_files"
        do
            [ "$sibling" = "${JOB_FILES_ROOT}/make_timecourse_files" ] && continue
            if [ -d "$sibling" ]; then
                TARGETS+=("$sibling")
            fi
        done
    fi
}

_exists_targets() {
    local p
    EXISTING=()
    for p in "${TARGETS[@]}"; do
        if [ -e "$p" ]; then
            EXISTING+=("$p")
        fi
    done
}

_collect_targets
_exists_targets

echo "BIDS_ROOT=${BIDS_ROOT}"
echo "pipeline=${GPPI_CODE_ROOT}"
if [ "$EXECUTE" -eq 1 ]; then
    echo "mode=DELETE"
else
    echo "mode=DRY-RUN (pass --execute to delete)"
fi
if [ "$WITH_TIMECOURSES" -eq 1 ]; then
    echo "timecourses=WILL REMOVE Replay seed txt + official/no_slurm AT-seen-go and AT-seen-no-go 02 markers"
else
    echo "timecourses=keep (pass --with-timecourses to also reset 02)"
fi
echo "targets found: ${#EXISTING[@]}"
echo

if [ "${#EXISTING[@]}" -eq 0 ]; then
    echo "Nothing to remove. Pipeline is already clean for a re-run."
    exit 0
fi

echo ">> sizes"
du -sh "${EXISTING[@]}" 2>/dev/null || true
echo

n_ok=0
n_err=0
for p in "${EXISTING[@]}"; do
    _assert_safe "$p"
    if [ "$EXECUTE" -eq 1 ]; then
        if rm -rf "$p"; then
            echo "removed: ${p}"
            n_ok=$((n_ok + 1))
        else
            echo "ERROR: failed to remove ${p}" >&2
            n_err=$((n_err + 1))
        fi
    else
        echo "would remove: ${p}"
        n_ok=$((n_ok + 1))
    fi
done

echo
if [ "$EXECUTE" -eq 1 ]; then
    echo ">> removed ${n_ok} path(s); failed ${n_err}"
    if [ "$n_err" -gt 0 ]; then
        exit 1
    fi
    echo "Re-run:"
    echo "  bash 01_create_ev_files.sh"
    if [ "$WITH_TIMECOURSES" -eq 1 ]; then
        echo "  bash 02_make_timecourse_files.sh"
    fi
    echo "  bash 03_make_fsf_files.sh"
    echo "  … then 04–11 as usual"
else
    echo ">> dry-run listed ${n_ok} path(s). Re-run with --execute to delete."
fi
