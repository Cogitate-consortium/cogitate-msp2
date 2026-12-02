#!/usr/bin/env bash

#@author: Yamil Vidal (12/2026)
# Mean overlap of 06 MNI EVC ROIs (binary sub-XX_evc_300_V1V2.nii.gz).
# Writes a 0–1 fraction and a count volume under derivatives/evc_rois/group/.
# Same CSV filter as 06 (SYNCHRONY_min_seen). Subjects without a 06 mask are skipped.
#
# Usage: bash 08_average_evc_rois.sh

set -euo pipefail

EVC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=evc_config.sh
source "${EVC_DIR}/evc_config.sh"

AVG_PY="${EVC_CODE_ROOT}/average_evc_rois.py"

if [ ! -f "$AVG_PY" ]; then
    echo "ERROR: average script not found: ${AVG_PY}" >&2
    exit 1
fi

if [ ! -f "$SUBJECT_CSV" ]; then
    echo "ERROR: subject CSV not found: $SUBJECT_CSV" >&2
    exit 1
fi

if ! python3 -c "import nibabel, numpy" >/dev/null 2>&1; then
    echo "ERROR: python3 needs nibabel and numpy (module load cogitate_fmri)" >&2
    exit 1
fi

SUBJECT_CSV="$SUBJECT_CSV" \
EVC_ROIS_ROOT="$EVC_ROIS_ROOT" \
SUBJECT_CSV_COLUMNS="$SUBJECT_CSV_COLUMNS" \
SUBJECT_CSV_COLUMN="$SUBJECT_CSV_COLUMN" \
python3 "$AVG_PY"
