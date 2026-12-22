#!/usr/bin/env bash
# One-sample tests of EVC ROI mean 2nd-level gPPI z-stats vs 0
# (FFA, LOC, and per-subject (FFA+LOC)/2).
# Reads derivatives/gppi/gppi_AT-seen-no-go_evc_roi_means_zstat_${FILTER_COL}.csv
# (run 11 / run_average_gppi_in_evc.sh first).
#
# Usage: bash run_stats_evc_table.sh

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_CODE_ROOT="$(cd "${_SCRIPT_DIR}/../../../.." && pwd)"
# shellcheck source=../../../../demo_paths.sh
source "${_CODE_ROOT}/demo_paths.sh"

set -euo pipefail

STATS_PY="${_CODE_ROOT}/gPPI_code/stats_evc_table.py"
FILTER_COL="${FILTER_COL:-SYNCHRONY_min_seen}"
OUT_DIR="${BIDS_ROOT}/derivatives/gppi"

if [ ! -f "$STATS_PY" ]; then
    echo "ERROR: stats script not found: ${STATS_PY}" >&2
    exit 1
fi

if ! python3 -c "import numpy, scipy" >/dev/null 2>&1; then
    echo "ERROR: python3 needs numpy and scipy (module load cogitate_fmri)" >&2
    exit 1
fi

BIDS_ROOT="$BIDS_ROOT" \
FILTER_COL="$FILTER_COL" \
GPPI_EVC_OUT_DIR="$OUT_DIR" \
python3 "$STATS_PY" --analysis AT-seen-no-go --bids-root "$BIDS_ROOT" --filter-col "$FILTER_COL" --out-dir "$OUT_DIR"
