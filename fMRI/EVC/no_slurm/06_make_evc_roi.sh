#!/usr/bin/env bash

#@author: matthias.ekman
#
# Modified by Yamil Vidal (05/2026)
# Local (no Slurm) per-subject: func-grid ROI, top-150+fill to 300,
# then antsApplyTransforms with fMRIPrep T1w→MNI152NLin2009cAsym (not FLIRT usesqform).
# Run after 04_run_EVC_1st_level.sh and 05_make_anat_masks.sh.
#
# Usage: bash 06_make_evc_roi.sh

EVC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=evc_config.sh
source "${EVC_DIR}/evc_config.sh"
# shellcheck source=evc_make_evc_roi_functions.sh
source "${EVC_DIR}/evc_make_evc_roi_functions.sh"
# shellcheck source=local_parallel.sh
source "${EVC_DIR}/local_parallel.sh"
evc_local_init || exit 1
# shellcheck source=evc_job_markers.sh
source "${EVC_DIR}/evc_job_markers.sh"

JOB_FILES_ROOT="${EVC_CODE_ROOT}/job_files/run_make_evc_roi"
JOB_TEMPLATE="${EVC_CODE_ROOT}/job_templates/EVC_make_evc_roi.sh"

EVC_ROI_FILL_N=$((EVC_ROI_TOTAL_VOXELS - EVC_ROI_TOP_N_PER_CONTRAST))

if [ ! -f "$SUBJECT_CSV" ]; then
    echo "ERROR: subject CSV not found: $SUBJECT_CSV" >&2
    exit 1
fi

if [ ! -f "$JOB_TEMPLATE" ]; then
    echo "ERROR: job template not found: ${JOB_TEMPLATE}" >&2
    exit 1
fi

if ! command -v antsApplyTransforms >/dev/null 2>&1; then
    echo "ERROR: antsApplyTransforms not in PATH (load ANTs before 06_make_evc_roi.sh)" >&2
    exit 1
fi
if ! command -v flirt >/dev/null 2>&1; then
    echo "ERROR: flirt not in PATH (load FSL before 06_make_evc_roi.sh)" >&2
    exit 1
fi
if ! python3 -c "import nibabel, numpy" >/dev/null 2>&1; then
    echo "ERROR: python3 needs nibabel and numpy (module load cogitate_fmri before 06_make_evc_roi.sh)" >&2
    exit 1
fi

if ! evc_load_subjects; then
    exit 1
fi

echo ">> subjects=${#SUBJECTS[@]} roi=${EVC_ROI_TOP_N_PER_CONTRAST}+${EVC_ROI_FILL_N}=${EVC_ROI_TOTAL_VOXELS} (${EVC_SUBJECT_FILTER_DESC})"

mkdir -p "$JOB_FILES_ROOT"
job_list="${JOB_FILES_ROOT}/_queued_jobs.txt"
: > "$job_list"
n_queued=0
n_skipped=0
n_preflight_failed=0

for subj in "${SUBJECTS[@]}"; do
    subj_id="sub-${subj}"
    feat_path="${FSLFEAT_ROOT}/EVC/${subj_id}/${subj_id}_${FEAT_BASENAME}.feat"
    roi_dir="${EVC_ROIS_ROOT}/${subj_id}"
    anat_v1v2="${roi_dir}/anat/${subj_id}_V1V2.nii.gz"
    roi_mni="${roi_dir}/${subj_id}_evc_300_V1V2.nii.gz"

    job_dir="${JOB_FILES_ROOT}/${subj}"
    mkdir -p "$job_dir"
    run_marker="${job_dir}/${subj_id}_make_evc_roi.run"
    job_script="${job_dir}/local_${subj_id}_make_evc_roi.sh"
    job_log="${job_dir}/make_evc_roi_${subj_id}.log"

    if [ -f "$roi_mni" ]; then
        n_skipped=$((n_skipped + 1))
        echo ">> ${subj_id}: queued=0 skipped=1"
        continue
    fi

    if evc_marker_is_complete_or_inflight "$run_marker"; then
        n_skipped=$((n_skipped + 1))
        echo ">> ${subj_id}: queued=0 skipped=1"
        continue
    fi
    if [ -f "$run_marker" ]; then
        echo ">> ${subj_id}: retrying (status=$(evc_marker_last_status "$run_marker"))"
    fi

    preflight_failed=0
    if [ ! -d "${feat_path}/stats" ] || [ ! -f "${feat_path}/report.html" ]; then
        echo "ERROR: ${subj_id}: missing or incomplete FEAT: ${feat_path}" >&2
        preflight_failed=1
    elif [ ! -f "${feat_path}/stats/zstat4.nii.gz" ] || [ ! -f "${feat_path}/stats/zstat5.nii.gz" ]; then
        echo "ERROR: ${subj_id}: missing zstat4 or zstat5 in ${feat_path}/stats" >&2
        preflight_failed=1
    elif [ ! -f "$anat_v1v2" ]; then
        echo "ERROR: ${subj_id}: missing T1w V1V2 (run 05_make_anat_masks.sh): ${anat_v1v2}" >&2
        preflight_failed=1
    else
        func_ref="${feat_path}/mean_func.nii.gz"
        if [ ! -f "$func_ref" ]; then
            func_ref="${FMRIPREP_ROOT}/${subj_id}/${EVC_SESSION}/func/${subj_id}_${EVC_SESSION}_${EVC_TASK}_space-T1w_desc-preproc_bold.nii.gz"
        fi
        if [ ! -f "$func_ref" ]; then
            echo "ERROR: ${subj_id}: no functional reference for resampling" >&2
            preflight_failed=1
        elif ! evc_find_mni_ref "$subj_id"; then
            echo "ERROR: ${subj_id}: missing MNI boldref (fMRIPrep)" >&2
            preflight_failed=1
        elif ! evc_find_t1w_to_mni_xfm "$subj_id"; then
            echo "ERROR: ${subj_id}: missing fMRIPrep T1w→MNI152NLin2009cAsym warp" >&2
            preflight_failed=1
        fi
    fi

    if [ "$preflight_failed" -eq 1 ]; then
        n_preflight_failed=$((n_preflight_failed + 1))
        echo ">> ${subj_id}: queued=0 skipped=0 preflight_failed=1"
        continue
    fi

    cat > "$run_marker" <<EOF
# EVC make_evc_roi — marker / local job summary
status=QUEUED
date_queued=$(date -Iseconds)
subj_id=${subj_id}
roi_dir=${roi_dir}
feat_path=${feat_path}
job_log=${job_log}
job_script=${job_script}
---
EOF
    evc_assemble_job "$job_script" "$JOB_TEMPLATE" "### EVC_EXPORT_BLOCK_INSERT ###" \
        "$(printf 'export RUN_MARKER=%q' "$run_marker")" \
        "$(printf 'export JOB_LOG=%q' "$job_log")" \
        "$(printf 'export SUBJ_ID=%q' "$subj_id")" \
        "$(printf 'export EVC_DIR=%q' "$EVC_DIR")"
    printf '%s\n' "$job_script" >> "$job_list"
    n_queued=$((n_queued + 1))
    echo ">> ${subj_id}: queued=1 skipped=0"
done

echo ">> make_evc_roi queued=${n_queued} skipped=${n_skipped} preflight_failed=${n_preflight_failed} EVC_NJOBS=${EVC_NJOBS}"
n_run_failed=0
if ! evc_run_job_list "$job_list"; then
    n_run_failed=1
fi
echo ">> make_evc_roi local run finished (run_failed=${n_run_failed})"
if [ "$n_preflight_failed" -gt 0 ] || [ "$n_run_failed" -ne 0 ]; then
    echo "ERROR: EVC ROI jobs had preflight or job failures (see job_files/run_make_evc_roi/)" >&2
    exit 1
fi
