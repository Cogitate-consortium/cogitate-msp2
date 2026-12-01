#!/usr/bin/env bash
# Local (no Slurm) job helper for EVC/no_slurm.
# Source from 04 / 05 / 06 after evc_config.sh.
#
# EVC_NJOBS — concurrent jobs (default 12, or GPPI_NJOBS if that is set).

evc_local_init() {
    export EVC_NJOBS="${EVC_NJOBS:-${GPPI_NJOBS:-12}}"
    export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-1}"
    export FSLPARALLEL="${FSLPARALLEL:-0}"
    export FSLOUTPUTTYPE="${FSLOUTPUTTYPE:-NIFTI_GZ}"
    export FSLMULTIFILEQUIT="${FSLMULTIFILEQUIT:-TRUE}"
    if ! [[ "${EVC_NJOBS}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: EVC_NJOBS must be a positive integer (got: ${EVC_NJOBS})" >&2
        return 1
    fi
}

# Assemble a job script from a job_templates/* file (### EVC_EXPORT_BLOCK_INSERT ###).
evc_assemble_job() {
    local dest="$1"
    local template="$2"
    local insert_marker="$3"
    shift 3
    if [ ! -f "$template" ]; then
        echo "ERROR: job template not found: $template" >&2
        return 1
    fi
    {
        awk -v m="$insert_marker" '$0 == m {exit} {print}' "$template"
        printf '%s\n' "$@"
        awk -v m="$insert_marker" '$0 == m {f=1; next} f' "$template"
    } > "$dest"
    chmod +x "$dest"
}

# Run one bash job script per line in LIST_FILE, up to EVC_NJOBS at a time.
evc_run_job_list() {
    local list="$1"
    local n=0
    if [ -f "$list" ]; then
        n="$(grep -cve '^[[:space:]]*$' "$list" || true)"
    fi
    if [ "${n:-0}" -eq 0 ]; then
        echo ">> no queued local jobs"
        return 0
    fi
    echo ">> running ${n} local job(s) with EVC_NJOBS=${EVC_NJOBS}"
    xargs -d '\n' -n 1 -P "$EVC_NJOBS" bash < "$list"
}
