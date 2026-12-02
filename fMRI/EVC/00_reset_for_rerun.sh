#!/usr/bin/env bash
# Reset the EVC localizer / ROI pipeline so 03–07 can be re-run from a clean slate.
#
# Removes previous EVC FEAT trees, evc_rois, generated FSFs, job markers,
# and inclusion reports.
# Official EVC/ and EVC/no_slurm share fslFeat/EVC and evc_rois; this also
# clears the sibling copy's fsf_files/, job_files/, and inclusion report so
# the other launcher does not skip on stale markers.
#
# Does **not** delete BIDS EVCLoc events.tsv, EVCLoc EV/confound txt files, or
# 01/02 QC CSVs unless you pass --with-regressors / --with-events.
# Does **not** touch gPPI FEAT trees, other-task EVs, fMRIPrep, or anything
# under FreeSurfer (including register.dat from 05).
#
# Default is dry-run. Pass --execute to delete.
#
# Usage:
#   bash 00_reset_for_rerun.sh
#     Dry-run: print paths that would be removed. Does not delete anything.
#   bash 00_reset_for_rerun.sh --execute
#     Same paths, actually deleted. 01 events and 02 EVs/confounds stay.
#   bash 00_reset_for_rerun.sh --with-regressors --execute
#     Also delete EVCLoc EV txt, confound txt, and 02 status CSVs. Re-run 02
#     before 03.
#   bash 00_reset_for_rerun.sh --with-events --execute
#     Also delete BIDS EVCLoc events.tsv/json and 01 QC CSVs (implies
#     --with-regressors). Re-run 01 then 02 before 03.

EVC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=evc_config.sh
source "${EVC_DIR}/evc_config.sh"

set -euo pipefail

FSLFEAT_EVC="${FSLFEAT_ROOT}/EVC"
JOB_FILES_ROOT="${EVC_CODE_ROOT}/job_files"
REPORT_DIR="${EVC_CODE_ROOT}/inclusion report"
QC_DIR="${BIDS_ROOT}/derivatives/logfilechecks"

if [ -d "${EVC_DIR}/no_slurm" ]; then
    SIBLING="${EVC_DIR}/no_slurm"
else
    SIBLING="$(cd "${EVC_DIR}/.." && pwd)"
fi

EXECUTE=0
WITH_REGRESSORS=0
WITH_EVENTS=0

usage() {
    cat <<EOF
Reset EVC localizer outputs for a re-run (03–07 by default).

Usage: bash 00_reset_for_rerun.sh [--execute] [--with-regressors] [--with-events]

  (default)            print what would be deleted
  --execute            actually delete
  --with-regressors    also remove EVCLoc EV/confound txt and 02 status CSVs
  --with-events        also remove BIDS EVCLoc events.tsv/json and 01 QC
                       (implies --with-regressors)
  -h, --help           this message

Kept by default: BIDS EVCLoc events.tsv, EVCLoc EV/confound files, 01/02 QC,
FreeSurfer (including register.dat from 05).
Removed: fslFeat/EVC, evc_rois, this copy and the sibling's fsf_files/job_files
and inclusion report.
FEAT will not overwrite existing .feat dirs; 06 skips existing MNI ROIs.
Do not run this while 04/05/06 jobs are still running.
EOF
}

while [ $# -gt 0 ]; do
    case "$1" in
        --execute) EXECUTE=1 ;;
        --with-regressors) WITH_REGRESSORS=1 ;;
        --with-events) WITH_EVENTS=1; WITH_REGRESSORS=1 ;;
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

# Refuse to rm anything that is not under BIDS_ROOT or this clone's EVC tree.
_assert_safe() {
    local path="$1"
    local bids="${BIDS_ROOT%/}"
    local code="${EVC_CODE_ROOT%/}"
    local evc_dir="${EVC_DIR%/}"
    local sibling="${SIBLING%/}"
    local code_root="${_CODE_ROOT%/}"
    case "$path" in
        "$bids"|"$bids"/*|"$code"|"$code"/*|"$evc_dir"|"$evc_dir"/*|"$sibling"|"$sibling"/*|"$code_root"|"$code_root"/*) ;;
        *)
            echo "ERROR: refusing to touch path outside BIDS_ROOT/EVC: ${path}" >&2
            exit 1
            ;;
    esac
    case "$path" in
        "$bids"|"$code"|"$evc_dir"|"$sibling"|"$code_root"|"$bids/derivatives"|"$bids/derivatives/fslFeat"|"$bids/derivatives/regressoreventfiles"|"$bids/derivatives/logfilechecks"|"$bids/derivatives/exclude"|"$bids/derivatives/freesurfer"|"$bids/derivatives/freesurfer"/*|"$code_root/EVC"|"$code_root/gPPI_code")
            echo "ERROR: refusing to delete root or FreeSurfer path: ${path}" >&2
            exit 1
            ;;
    esac
    if [ -n "${FREESURFER_ROOT:-}" ]; then
        local fs="${FREESURFER_ROOT%/}"
        case "$path" in
            "$fs"|"$fs"/*)
                echo "ERROR: refusing to delete FreeSurfer path: ${path}" >&2
                exit 1
                ;;
        esac
    fi
}

_add_children() {
    local dir="$1"
    local p
    [ -d "$dir" ] || return 0
    while IFS= read -r p; do
        TARGETS+=("$p")
    done < <(find "$dir" -mindepth 1 -maxdepth 1)
}

_collect_targets() {
    local p
    TARGETS=()

    TARGETS+=("${FSLFEAT_EVC}")
    TARGETS+=("${EVC_ROIS_ROOT}")
    TARGETS+=("${REPORT_DIR}")

    _add_children "$FSF_FILES_ROOT"
    _add_children "$JOB_FILES_ROOT"

    if [ -d "$SIBLING" ] && [ "$SIBLING" != "$EVC_DIR" ] && [ "$SIBLING" != "$EVC_CODE_ROOT" ]; then
        TARGETS+=("${SIBLING}/inclusion report")
        _add_children "${SIBLING}/fsf_files"
        _add_children "${SIBLING}/job_files"
    fi

    if [ "$WITH_REGRESSORS" -eq 1 ]; then
        if [ -d "$REGRESSOR_EVENT_ROOT" ]; then
            while IFS= read -r p; do
                TARGETS+=("$p")
            done < <(find "$REGRESSOR_EVENT_ROOT" -type f \( \
                -name '*_task-EVCLoc_*_EV.txt' -o \
                -name '*_task-EVCLoc_*_confounds.txt' \
                \))
        fi
        if [ -d "$QC_DIR" ]; then
            shopt -s nullglob
            for p in "${QC_DIR}"/sub-*-EVCLoc_regressor_status.csv; do
                TARGETS+=("$p")
            done
            shopt -u nullglob
        fi
    fi

    if [ "$WITH_EVENTS" -eq 1 ]; then
        shopt -s nullglob
        for p in \
            "${BIDS_ROOT}"/sub-*/ses-V2/func/*_task-EVCLoc_run-1_events.tsv \
            "${BIDS_ROOT}"/sub-*/ses-V2/func/*_task-EVCLoc_run-1_events.json
        do
            TARGETS+=("$p")
        done
        if [ -d "$QC_DIR" ]; then
            for p in "${QC_DIR}"/sub-*-EVCLoc_errorFlags.csv; do
                TARGETS+=("$p")
            done
        fi
        shopt -u nullglob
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
echo "pipeline=${EVC_CODE_ROOT}"
echo "sibling=${SIBLING}"
if [ "$EXECUTE" -eq 1 ]; then
    echo "mode=DELETE"
else
    echo "mode=DRY-RUN (pass --execute to delete)"
fi
if [ "$WITH_EVENTS" -eq 1 ]; then
    echo "events=WILL REMOVE EVCLoc events.tsv/json + 01 QC (and 02 EVs)"
elif [ "$WITH_REGRESSORS" -eq 1 ]; then
    echo "regressors=WILL REMOVE EVCLoc EV/confound txt + 02 status CSVs"
else
    echo "events/regressors=keep (pass --with-regressors or --with-events)"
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
    if [ "$WITH_EVENTS" -eq 1 ]; then
        echo "  python3 01_create_events_tsv.py"
    fi
    if [ "$WITH_REGRESSORS" -eq 1 ]; then
        echo "  python3 02_create_regressor_txt_files.py"
    fi
    echo "  bash 03_make_fsf_files.sh"
    echo "  … then 04–07 as usual"
else
    echo ">> dry-run listed ${n_ok} path(s). Re-run with --execute to delete."
fi
