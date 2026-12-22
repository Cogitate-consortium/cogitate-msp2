#!/usr/bin/env bash
# Wish only. Run with bash (not source) so the pilot CSV stays local to this job.
if [[ ${BASH_SOURCE[0]} != "$0" ]]; then
    echo "Run with bash, do not source pilot6.sh" >&2
    return 2
fi
set -euo pipefail
if [[ $# != 1 || ! $1 =~ ^(prepare|run|monitor|check)$ ]]; then
    echo "Usage: bash pilot6.sh {prepare|run|monitor|check}" >&2
    exit 2
fi

here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
export CODE_PATH="$(cd "$here/../../.." && pwd)"
export BIDS_ROOT="${BIDS_ROOT:-/wishData/cogitate-data/fMRI/bids}"
export GPPI_SCRATCH_ROOT="${GPPI_SCRATCH_ROOT:-/tmp}"
export GPPI_SCRATCH_RESERVE_GIB=50 GPPI_KEEP_SCRATCH=0 GPPI_NJOBS=6
export SUBJECT_CSV="${GPPI_PILOT_CSV:-$HOME/gppi_pilot6.csv}"
export SPM12_DIR="${SPM12_DIR:-/wishData/apps/spm/spm12}"
export SPM8_DIR="${SPM8_DIR:-$HOME/matlab/spm8}"
export PPPI_DIR="${PPPI_DIR:-$SPM8_DIR/toolbox/PPPI}"
export MATLAB_BIN="${MATLAB_BIN:-$(command -v matlab || true)}"
launcher="$here/run_gppi.sh"

if [[ $1 == monitor ]]; then
    exec watch -n 15 'uptime; free -h; df -h "$GPPI_SCRATCH_ROOT" "$BIDS_ROOT"; ps -u "$USER" -o pid,etime,%cpu,rss,stat,comm | grep -iE "PID|matlab"'
fi
if [[ $SUBJECT_CSV != /* || $SUBJECT_CSV != *.csv || $BIDS_ROOT != /* ]]; then
    echo "Use absolute paths for BIDS_ROOT and GPPI_PILOT_CSV (ending in .csv)" >&2
    exit 2
fi
if [[ $1 != prepare && ! -x $MATLAB_BIN ]]; then
    echo "Load spm/12 and set MATLAB_BIN to the MATLAB executable" >&2
    exit 1
fi
if [[ $1 == run ]]; then
    for file in "$SPM12_DIR/spm.m" "$SPM8_DIR/spm.m" "$PPPI_DIR/PPPIv13/PPPI.m" \
                "$PPPI_DIR/createVec.m" "$PPPI_DIR/defContrasts.m"; do
        [[ -r $file ]] || { echo "Missing or unreadable: $file" >&2; exit 1; }
    done
fi

if [[ $1 != check ]]; then
    uptime
    free -h
    df -h "$GPPI_SCRATCH_ROOT" "$BIDS_ROOT"
fi
"${PYTHON_BIN:-python3}" "$here/pilot6.py" "$1" "$SUBJECT_CSV"
case "$1" in
    prepare)
        preview="${SUBJECT_CSV%.csv}.preflight.log"
        bash "$launcher" subjects --dry-run > "$preview"
        echo "Review $preview before running the six jobs."
        ;;
    run)
        log="${SUBJECT_CSV%.csv}.log"
        echo "Timing six dAT-seen workers; launcher log: $log"
        /usr/bin/time -v bash "$launcher" subjects 2>&1 | tee -a "$log"
        ;;
    check)
        exec bash "$launcher" group --dry-run
        ;;
esac
