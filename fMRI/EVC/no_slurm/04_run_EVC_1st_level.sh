#!/usr/bin/env bash

#@author: matthias.ekman
#
# Modified by Yamil Vidal (05/2026)
# Local (no Slurm) 1st-level EVC localizer FEAT (T1w space, registration off).
# Run after 03_make_fsf_files.sh.
#
# Usage: bash 04_run_EVC_1st_level.sh

EVC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=evc_config.sh
source "${EVC_DIR}/evc_config.sh"
# shellcheck source=local_parallel.sh
source "${EVC_DIR}/local_parallel.sh"
evc_local_init || exit 1
# shellcheck source=evc_job_markers.sh
source "${EVC_DIR}/evc_job_markers.sh"

JOB_FILES_ROOT="${EVC_CODE_ROOT}/job_files/run_EVC_1st_level"
JOB_TEMPLATE="${EVC_CODE_ROOT}/job_templates/EVC_1st_lvl.sh"

if [ ! -f "$SUBJECT_CSV" ]; then
    echo "ERROR: subject CSV not found: $SUBJECT_CSV" >&2
    exit 1
fi

if [ ! -f "$JOB_TEMPLATE" ]; then
    echo "ERROR: job template not found: $JOB_TEMPLATE" >&2
    exit 1
fi

if ! command -v feat >/dev/null 2>&1; then
    echo "ERROR: feat not in PATH (load FSL before 04_run_EVC_1st_level.sh)" >&2
    exit 1
fi

if ! evc_load_subjects; then
    exit 1
fi

echo ">> Number of subjects: ${#SUBJECTS[@]} (${EVC_SUBJECT_FILTER_DESC})"

fsf_path_exists() {
    local path="$1"
    [[ -e "${path}" ]] && return 0
    [[ "${path}" == *.nii.gz ]] && return 1
    [[ -e "${path}.nii.gz" ]] && return 0
    return 1
}

check_fsf_inputs() {
    local fsf="$1"
    local missing="" line t path
    if ! evc_assert_no_legacy_regressor_paths "$fsf"; then
        return 1
    fi
    while IFS= read -r line || [ -n "${line}" ]; do
        [[ "${line}" == *\"*\"* ]] || continue
        t="${line#*\"}"
        path="${t%%\"*}"
        [[ -n "${path}" ]] || continue
        if ! fsf_path_exists "${path}"; then
            missing="${missing}${missing:+$'\n'}  missing: ${path}"
        fi
    done < <(grep -E '^(set feat_files\(1\)|set confoundev_files\(1\)|set fmri\(custom[0-9]+\))' "${fsf}" 2>/dev/null || true)
    if [[ -n "${missing}" ]]; then
        printf '%s\n' "referenced paths from FSF are missing:${missing}" >&2
        if [[ "${missing}" == *"_task-EVCLoc_"*".txt" ]]; then
            printf '%s\n' \
                "Hint: run 01/02 (outputs: ${REGRESSOR_EVENT_ROOT}/)." >&2
        fi
        return 1
    fi
    return 0
}

mkdir -p "$JOB_FILES_ROOT"
job_list="${JOB_FILES_ROOT}/_queued_jobs.txt"
: > "$job_list"
n_queued=0
n_skipped=0
n_preflight_failed=0

for subj in "${SUBJECTS[@]}"; do
    subj_id="sub-${subj}"
    fsf_dir="${FSF_FILES_ROOT}/${subj}"
    job_dir="${JOB_FILES_ROOT}/${subj}"
    mkdir -p "$job_dir"
    n_subj_queued=0
    n_subj_skipped=0

    run_marker="${job_dir}/${subj_id}_${FEAT_BASENAME}.run"
    job_script="${job_dir}/local_${subj_id}_EVCLoc_${FEAT_SUFFIX}.sh"
    fsf_file="${fsf_dir}/${subj}_${EVC_SESSION}_${EVC_TASK}_analysis-1stROI_space-T1w.fsf"
    feat_log="${job_dir}/feat_${subj_id}_EVCLoc.log"
    feat_path="${FSLFEAT_ROOT}/EVC/${subj_id}/${subj_id}_${FEAT_BASENAME}.feat"

    if evc_marker_is_complete_or_inflight "$run_marker"; then
        n_subj_skipped=1
        n_skipped=$((n_skipped + 1))
        echo ">> ${subj_id}: queued=0 skipped=1"
        continue
    fi
    if [ -f "$run_marker" ]; then
        echo ">> ${subj_id}: retrying (status=$(evc_marker_last_status "$run_marker"))"
    fi

    if [ -d "$feat_path" ]; then
        if [ -f "${feat_path}/report.html" ]; then
            n_subj_skipped=1
            n_skipped=$((n_skipped + 1))
            echo ">> ${subj_id}: skip (existing feat: ${feat_path})"
            continue
        fi
        echo "ERROR: ${subj_id}: incomplete FEAT dir exists (feat will not overwrite): ${feat_path}" >&2
        echo "  remove that directory to retry" >&2
        n_preflight_failed=$((n_preflight_failed + 1))
        echo ">> ${subj_id}: queued=0 skipped=0 preflight_failed=1"
        continue
    fi

    if [ ! -f "$fsf_file" ]; then
        echo "ERROR: ${subj_id}: missing FSF file: ${fsf_file} (run 03_make_fsf_files.sh?)" >&2
        n_preflight_failed=$((n_preflight_failed + 1))
        echo ">> ${subj_id}: queued=0 skipped=0 preflight_failed=1"
        continue
    fi

    if ! check_fsf_inputs "$fsf_file"; then
        echo "ERROR: ${subj_id}: preflight failed for ${fsf_file}" >&2
        n_preflight_failed=$((n_preflight_failed + 1))
        echo ">> ${subj_id}: queued=0 skipped=0 preflight_failed=1"
        continue
    fi

    cat > "$run_marker" <<EOF
# EVC 1st-level FEAT — marker / local job summary
status=QUEUED
date_queued=$(date -Iseconds)
subj_id=${subj_id}
fsf_file=${fsf_file}
feat_log=${feat_log}
job_script=${job_script}
---
EOF
    evc_assemble_job "$job_script" "$JOB_TEMPLATE" "### EVC_EXPORT_BLOCK_INSERT ###" \
        "$(printf 'export RUN_MARKER=%q' "$run_marker")" \
        "$(printf 'export FEAT_LOG=%q' "$feat_log")" \
        "$(printf 'export FSF_FILE=%q' "$fsf_file")"
    printf '%s\n' "$job_script" >> "$job_list"
    n_subj_queued=1
    n_queued=$((n_queued + 1))
    echo ">> ${subj_id}: queued=${n_subj_queued} skipped=${n_subj_skipped}"
done

echo ">> 1st-level queued=${n_queued} skipped=${n_skipped} preflight_failed=${n_preflight_failed} EVC_NJOBS=${EVC_NJOBS}"
n_run_failed=0
if ! evc_run_job_list "$job_list"; then
    n_run_failed=1
fi
echo ">> 1st-level local run finished (run_failed=${n_run_failed})"
if [ "$n_preflight_failed" -gt 0 ] || [ "$n_run_failed" -ne 0 ]; then
    echo "ERROR: 1st-level EVC FEAT had preflight or job failures (see job_files/run_EVC_1st_level/)" >&2
    exit 1
fi
