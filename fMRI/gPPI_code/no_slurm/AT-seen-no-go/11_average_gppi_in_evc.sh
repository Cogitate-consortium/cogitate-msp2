#!/usr/bin/env bash
# Author: Yamil Vidal
# Mean 2nd-level Replay AT-seen-no-go gPPI (both seeds → cope4 = ppi_pref_gt_nonpref) inside EVC ROI masks.
# Wrapper around run_average_gppi_in_evc.sh (Python). Single writer for
# derivatives/gppi/gppi_AT-seen-no-go_evc_roi_means_{cope,zstat}_*.csv
# (.gfeat then .feat; headers FFA_cope/LOC_cope and FFA_zstat/LOC_zstat).
#
# Usage: bash 11_average_gppi_in_evc.sh

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec bash "${_SCRIPT_DIR}/run_average_gppi_in_evc.sh" "$@"
