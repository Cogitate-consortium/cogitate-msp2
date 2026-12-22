#!/usr/bin/env bash

#@author: matthias.ekman
#
# Modified by Yamil Vidal (05/2026)
# Build 1st-level gPPI FSFs (CorrectrejectFace/Object + seed + two FSL PPI EVs).

# Use the same subject list and filtering as in 02_make_timecourse_files.sh
_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_CODE_ROOT="$(cd "${_SCRIPT_DIR}/../../.." && pwd)"
# shellcheck source=../../../demo_paths.sh
source "${_CODE_ROOT}/demo_paths.sh"

module load FSL 2>/dev/null || true

GPPI_CODE_ROOT="${CODE_PATH}/gPPI_code/FSL_implementation/AT-seen-no-go"
FSF_TEMPLATE_DIR="${GPPI_CODE_ROOT}/fsf_templates"
FSF_FILES_ROOT="${GPPI_CODE_ROOT}/fsf_files"
FMRIPREP_ROOT="${BIDS_ROOT}/derivatives/fmriprep"
EV_FILES_ROOT="${BIDS_ROOT}/derivatives/regressoreventfiles"
TIMECOURSE_ROOT="${BIDS_ROOT}/derivatives/gppi_timecourse"
TEMPLATE_BIDS_ROOT="/mnt/beegfs/XNAT/COGITATE/fMRI/phase_2/processed/bids"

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

# True if the 3-column EV has at least one real event (non-zero weight).
# Upstream empty conditions are a 0 0 0 placeholder, not an empty file.
ev_has_events() {
    local path="$1"
    [ -f "$path" ] || return 1
    awk '$3+0 != 0 { found=1; exit } END { exit !found }' "$path"
}

rewrite_regstandard() {
    local fsf="$1"
    local std
    [ -n "${FSLDIR:-}" ] || return 0
    std="${FSLDIR}/data/standard/MNI152_T1_2mm_brain"
    if [ -e "$std" ] || [ -e "${std}.nii.gz" ]; then
        sed -i "s|set fmri(regstandard) \".*\"|set fmri(regstandard) \"${std}\"|" "$fsf"
    fi
}

# Must match set fmri(ndelete) in 1st-level FSF and 02 fslroi of the seed BOLD.
NDELETE=3
declare -a RUNS=(1 2 3 4)
declare -a ANALYSES=(PPI_LOC PPI_FFA)
n_written=0
n_skipped=0

for subj in "${SUBJECTS[@]}"; do
    subj_id="sub-${subj}"
    fsf_dir="${FSF_FILES_ROOT}/${subj}"
    mkdir -p "$fsf_dir"

    for analysis in "${ANALYSES[@]}"; do
        echo "Creating first-level design file(s) for subject ${subj} analysis=${analysis}"
        template_fsf="${FSF_TEMPLATE_DIR}/sub-PXX_ses-V2_task-Replay_run-X_analysis-1stGLM_${analysis}-MNI152NLin2009cAsym.fsf"
        if [ ! -f "$template_fsf" ]; then
            echo "ERROR: missing template: ${template_fsf}" >&2
            exit 1
        fi
        seed="FFA"
        [ "$analysis" = "PPI_LOC" ] && seed="LOC"

        for i_run in "${RUNS[@]}"; do
            run_base="${subj}_ses-V2_task-Replay_run-${i_run}"
            fsf_name="${run_base}_analysis-1stGLM_${analysis}-MNI152NLin2009cAsym.fsf"
            fsf_tmp="${fsf_dir}/${fsf_name%.fsf}_.fsf"
            fsf_out="${fsf_dir}/${fsf_name}"
            nifti_file="${FMRIPREP_ROOT}/${subj_id}/ses-V2/func/${subj_id}_ses-V2_task-Replay_run-${i_run}_space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz"
            seed_ts="${TIMECOURSE_ROOT}/${subj_id}/${subj_id}_ses-V2_task-Replay_run-${i_run}_timecourse_${seed}.txt"
            cr_face="${EV_FILES_ROOT}/${subj_id}/ses-V2/${subj_id}_ses-V2_task-Replay_run-${i_run}_CorrectrejectFace.txt"
            cr_object="${EV_FILES_ROOT}/${subj_id}/ses-V2/${subj_id}_ses-V2_task-Replay_run-${i_run}_CorrectrejectObject.txt"

            skip_1st() {
                echo "SKIP ${subj_id} run-${i_run} ${analysis}: $1" >&2
                rm -f "$fsf_out"
                n_skipped=$((n_skipped + 1))
            }

            if [ ! -f "$nifti_file" ]; then
                skip_1st "missing BOLD ${nifti_file}"
                continue
            fi
            if [ ! -f "$seed_ts" ]; then
                skip_1st "missing seed ts ${seed_ts}"
                continue
            fi
            if ! ev_has_events "$cr_face"; then
                skip_1st "no real CorrectrejectFace events ${cr_face}"
                continue
            fi
            if ! ev_has_events "$cr_object"; then
                skip_1st "no real CorrectrejectObject events ${cr_object}"
                continue
            fi

            NO_VOLUMES=$(fslhd "$nifti_file" | awk '/^dim4/ {print $2; exit}')
            if ! [[ "$NO_VOLUMES" =~ ^[0-9]+$ ]]; then
                skip_1st "could not read npts from ${nifti_file}"
                continue
            fi
            expected_ts=$((NO_VOLUMES - NDELETE))
            ts_rows=$(grep -c '[^[:space:]]' "$seed_ts" || true)
            if [ "$ts_rows" -ne "$expected_ts" ]; then
                skip_1st "seed ts has ${ts_rows} rows, expected npts-ndelete=${expected_ts} (npts=${NO_VOLUMES})"
                continue
            fi

            sed "s/sub-PXX/sub-${subj}/g" "$template_fsf" > "$fsf_tmp"
            sed "s/run-X/run-${i_run}/g" "$fsf_tmp" > "$fsf_out"
            rm -f "$fsf_tmp"
            sed -i "s|${TEMPLATE_BIDS_ROOT}|${BIDS_ROOT}|g" "$fsf_out"
            sed -i "s!set fmri(npts) XXX_NTPS!set fmri(npts) ${NO_VOLUMES}!g" "$fsf_out"
            rewrite_regstandard "$fsf_out"
            n_written=$((n_written + 1))
        done
    done
done

echo ">> wrote ${n_written} 1st-level FSF(s); skipped ${n_skipped} run/analysis pair(s)"
