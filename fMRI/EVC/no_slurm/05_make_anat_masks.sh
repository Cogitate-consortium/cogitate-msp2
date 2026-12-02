#!/usr/bin/env bash

#@author: matthias.ekman
#
# Modified by Yamil Vidal (05/2026)
# Local (no Slurm) FreeSurfer V1/V2 exvivo labels → T1w masks (ses-V2 anat, else ses-V1).
# Run before 06_make_evc_roi.sh (can run in parallel with 04_run_EVC_1st_level.sh).
#
# Usage: bash 05_make_anat_masks.sh

EVC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=evc_config.sh
source "${EVC_DIR}/evc_config.sh"
# shellcheck source=local_parallel.sh
source "${EVC_DIR}/local_parallel.sh"
evc_local_init || exit 1
# shellcheck source=evc_job_markers.sh
source "${EVC_DIR}/evc_job_markers.sh"

JOB_FILES_ROOT="${EVC_CODE_ROOT}/job_files/run_make_anat_masks"
JOB_TEMPLATE="${EVC_CODE_ROOT}/job_templates/EVC_anat_masks.sh"

# Prefer ses-V2 T1w; fall back to ses-V1. Sets T1W_ANAT_SESSION, T1W_PATH, t1w.
evc_resolve_t1w_anat() {
    local subj_id="$1"
    local ses name
    for ses in ses-V2 ses-V1; do
        for name in \
            "${subj_id}_${ses}_acq-anat_run-1_T1w.nii.gz" \
            "${subj_id}_${ses}_acq-anat_T1w.nii.gz" \
            "${subj_id}_${ses}_run-1_T1w.nii.gz" \
            "${subj_id}_${ses}_T1w.nii.gz"
        do
            t1w="${BIDS_ROOT}/${subj_id}/${ses}/anat/${name}"
            if [ -f "$t1w" ]; then
                T1W_ANAT_SESSION="$ses"
                T1W_PATH="$t1w"
                return 0
            fi
        done
    done
    t1w=""
    T1W_PATH=""
    T1W_ANAT_SESSION=""
    return 1
}

if [ ! -f "$SUBJECT_CSV" ]; then
    echo "ERROR: subject CSV not found: $SUBJECT_CSV" >&2
    exit 1
fi

if [ ! -f "$JOB_TEMPLATE" ]; then
    echo "ERROR: job template not found: ${JOB_TEMPLATE}" >&2
    exit 1
fi

if ! command -v bbregister >/dev/null 2>&1; then
    echo "ERROR: bbregister not in PATH (load FreeSurfer before 05_make_anat_masks.sh)" >&2
    exit 1
fi
if ! command -v flirt >/dev/null 2>&1; then
    echo "ERROR: flirt not in PATH (load FSL; bbregister --init-fsl needs FSLDIR)" >&2
    exit 1
fi

if ! evc_load_subjects; then
    exit 1
fi

echo ">> Number of subjects: ${#SUBJECTS[@]} (${EVC_SUBJECT_FILTER_DESC})"

mkdir -p "$JOB_FILES_ROOT"
job_list="${JOB_FILES_ROOT}/_queued_jobs.txt"
: > "$job_list"
n_queued=0
n_skipped=0
n_preflight_failed=0

for subj in "${SUBJECTS[@]}"; do
    subj_id="sub-${subj}"
    fs_subj_dir="${FREESURFER_ROOT}/${subj_id}"
    anat_dir="${EVC_ROIS_ROOT}/${subj_id}/anat"
    done_marker="${anat_dir}/.${subj_id}_V1V2_T1w.done"

    job_dir="${JOB_FILES_ROOT}/${subj}"
    mkdir -p "$job_dir"
    run_marker="${job_dir}/${subj_id}_anat_masks.run"
    job_script="${job_dir}/local_${subj_id}_anat_masks.sh"
    job_log="${job_dir}/anat_masks_${subj_id}.log"

    if [ -f "$done_marker" ] && [ -f "${anat_dir}/${subj_id}_V1V2.nii.gz" ]; then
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

    if [ ! -f "${fs_subj_dir}/scripts/recon-all.done" ]; then
        echo "ERROR: ${subj_id}: FreeSurfer not finished (${fs_subj_dir})" >&2
        n_preflight_failed=$((n_preflight_failed + 1))
        echo ">> ${subj_id}: queued=0 skipped=0 preflight_failed=1"
        continue
    fi
    if ! evc_resolve_t1w_anat "$subj_id"; then
        echo "ERROR: ${subj_id}: missing T1w (tried ses-V2, ses-V1)" >&2
        n_preflight_failed=$((n_preflight_failed + 1))
        echo ">> ${subj_id}: queued=0 skipped=0 preflight_failed=1"
        continue
    fi

    cat > "$run_marker" <<EOF
# EVC anat masks — marker / local job summary
status=QUEUED
date_queued=$(date -Iseconds)
subj_id=${subj_id}
t1w_anat_session=${T1W_ANAT_SESSION}
anat_dir=${anat_dir}
job_log=${job_log}
job_script=${job_script}
---
EOF
    evc_assemble_job "$job_script" "$JOB_TEMPLATE" "### EVC_EXPORT_BLOCK_INSERT ###" \
        "$(printf 'export RUN_MARKER=%q' "$run_marker")" \
        "$(printf 'export JOB_LOG=%q' "$job_log")" \
        "$(printf 'export SUBJ_ID=%q' "$subj_id")" \
        "$(printf 'export EVC_DIR=%q' "$EVC_DIR")" \
        "$(printf 'export T1W_ANAT_SESSION=%q' "$T1W_ANAT_SESSION")" \
        "$(printf 'export T1W_PATH=%q' "$T1W_PATH")"
    printf '%s\n' "$job_script" >> "$job_list"
    n_queued=$((n_queued + 1))
    echo ">> ${subj_id}: queued=1 skipped=0"
done

echo ">> anat-masks queued=${n_queued} skipped=${n_skipped} preflight_failed=${n_preflight_failed} EVC_NJOBS=${EVC_NJOBS}"
n_run_failed=0
if ! evc_run_job_list "$job_list"; then
    n_run_failed=1
fi
echo ">> anat-masks local run finished (run_failed=${n_run_failed})"
if [ "$n_preflight_failed" -gt 0 ] || [ "$n_run_failed" -ne 0 ]; then
    echo "ERROR: EVC anat-mask jobs had preflight or job failures (see job_files/run_make_anat_masks/)" >&2
    exit 1
fi
