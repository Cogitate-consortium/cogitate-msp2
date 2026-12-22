#!/usr/bin/env bash

#@author: matthias.ekman
#
# Modified by Yamil Vidal (05/2026)
# AT-seen-no-go (task-Replay): concatenate L/R Correctreject face and object EVs for FSL gPPI.

# Subjects from ses-v2-analysis-subs-fmri.csv with SYNCHRONY_min_seen == TRUE only
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_CODE_ROOT="$(cd "${_SCRIPT_DIR}/../../../.." && pwd)"
# shellcheck source=../../../../demo_paths.sh
source "${_CODE_ROOT}/demo_paths.sh"

EV_FILES_ROOT="${BIDS_ROOT}/derivatives/regressoreventfiles"

if [ ! -f "$SUBJECT_CSV" ]; then
    echo "ERROR: subject CSV not found: $SUBJECT_CSV" >&2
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
    print(f"sub-{sub}")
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

# Run just one subject for testing
#SUBJECTS=(SC108)

require_ev() {
    local path="$1"
    if [ ! -f "$path" ]; then
        echo "ERROR: missing EV file: ${path}" >&2
        exit 1
    fi
}

concat_lr() {
    local left="$1"
    local right="$2"
    local out="$3"
    require_ev "$left"
    require_ev "$right"
    # Drop 0 0 0 placeholders from empty L/R files; keep only real events.
    awk '$3+0 != 0' "$left" "$right" > "$out"
}

declare -a RUNS=(1 2 3 4)

for subj_id in "${SUBJECTS[@]}"; do
    echo ">> create ev-files for: ${subj_id}"
    ev_dir="${EV_FILES_ROOT}/${subj_id}/ses-V2"

    for i_run in "${RUNS[@]}"; do
        run_base="${subj_id}_ses-V2_task-Replay_run-${i_run}"

        concat_lr \
            "${ev_dir}/${run_base}_CorrectrejectObjectRight_EV.txt" \
            "${ev_dir}/${run_base}_CorrectrejectObjectLeft_EV.txt" \
            "${ev_dir}/${run_base}_CorrectrejectObject.txt"

        concat_lr \
            "${ev_dir}/${run_base}_CorrectrejectFaceRight_EV.txt" \
            "${ev_dir}/${run_base}_CorrectrejectFaceLeft_EV.txt" \
            "${ev_dir}/${run_base}_CorrectrejectFace.txt"
    done
done
