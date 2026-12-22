#!/usr/bin/env bash

#@author: matthias.ekman
#
# Modified by Yamil Vidal (05/2026)
# After 1st-level gPPI FEAT with registration off (fMRIPrep MNI BOLD), create a
# dummy reg/ in each run-level .feat so 2nd-level FEAT can merge inputs without
# re-registering. No FLIRT/FNIRT is run; func space is treated as standard space.
#
# Usage: bash 05_create_identity_reg_for_2nd_lvl.sh
#
# Requires FSL in PATH. Shared fallbacks/QC: glm/identity_reg_for_2nd_lvl.sh

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_CODE_ROOT="$(cd "${_SCRIPT_DIR}/../../.." && pwd)"
# shellcheck source=../../../demo_paths.sh
source "${_CODE_ROOT}/demo_paths.sh"

module load FSL

GPPI_CODE_ROOT="${CODE_PATH}/gPPI_code/FSL_implementation/AT-seen-no-go"
FSLFEAT_ROOT="${BIDS_ROOT}/derivatives/fslFeat"
JOB_FILES_ROOT="${GPPI_CODE_ROOT}/job_files/create_identity_reg_for_2nd_lvl"
IDENTITY_REG_LIB="${CODE_PATH}/glm/identity_reg_for_2nd_lvl.sh"

# shellcheck source=identity_reg_for_2nd_lvl.sh
source "${IDENTITY_REG_LIB}"

if [ ! -f "$SUBJECT_CSV" ]; then
    echo "ERROR: subject CSV not found: $SUBJECT_CSV" >&2
    exit 1
fi

if [ ! -f "${FSLDIR}/etc/flirtsch/ident.mat" ]; then
    echo "ERROR: identity matrix not found (is FSL loaded?): ${FSLDIR}/etc/flirtsch/ident.mat" >&2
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
#SUBJECTS=(SC108)

declare -a RUNS=(1 2 3 4)
declare -a ANALYSES=(PPI_LOC PPI_FFA)
n_total_failed=0

for subj in "${SUBJECTS[@]}"; do
    subj_id="sub-${subj}"
    job_dir="${JOB_FILES_ROOT}/${subj}"
    mkdir -p "$job_dir"
    n_created=0
    n_skipped=0
    n_missing_feat=0
    n_failed=0

    for analysis in "${ANALYSES[@]}"; do
        for i_run in "${RUNS[@]}"; do
            feat_analysis="${subj_id}_ses-V2_task-Replay_run-${i_run}_analysis-1stGLM_${analysis}-MNI152NLin2009cAsym.feat"
            feat_path="${FSLFEAT_ROOT}/gPPI_AT-seen-no-go/${subj_id}/${feat_analysis}"
            reg_marker="${job_dir}/${subj_id}_ses-V2_task-Replay_run-${i_run}_analysis-1stGLM_${analysis}-MNI152NLin2009cAsym_identity_reg.run"

            if [ ! -d "$feat_path" ]; then
                n_missing_feat=$((n_missing_feat + 1))
                continue
            fi

            if [ -f "$reg_marker" ]; then
                if spot_check_identity_reg "$feat_path" >/dev/null 2>&1; then
                    n_skipped=$((n_skipped + 1))
                    continue
                fi
                echo "WARN: marker present but reg/QC missing; re-creating identity reg for ${feat_path}" >&2
            fi

            if run_identity_reg_and_qc "$feat_path" "$reg_marker"; then
                n_created=$((n_created + 1))
            else
                n_failed=$((n_failed + 1))
            fi
        done
    done
    n_total_failed=$((n_total_failed + n_failed))
    echo ">> ${subj_id}: created=${n_created} skipped=${n_skipped} missing_feat=${n_missing_feat} failed=${n_failed}"
done

if [ "$n_total_failed" -gt 0 ]; then
    echo "ERROR: identity reg creation failed for ${n_total_failed} run(s)" >&2
    exit 1
fi
