#!/usr/bin/env bash

#@author: matthias.ekman
#
# Modified by Yamil Vidal (05/2026)
# Generate per-subject EVC localizer 1st-level FSFs (T1w BOLD, registration off).
# Subjects: SYNCHRONY_min_seen == TRUE (see evc_config.sh).
# Run after 02_create_regressor_txt_files.sh, before 04_run_EVC_1st_level.sh.
# FSFs are written under this no_slurm folder (fsf_files/).
#
# Usage: bash 03_make_fsf_files.sh

EVC_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
# shellcheck source=evc_config.sh
source "${EVC_DIR}/evc_config.sh"

rewrite_regstandard() {
    local fsf="$1"
    local std
    [ -n "${FSLDIR:-}" ] || return 0
    std="${FSLDIR}/data/standard/MNI152_T1_2mm_brain"
    if [ -e "$std" ] || [ -e "${std}.nii.gz" ]; then
        sed -i "s|set fmri(regstandard) \".*\"|set fmri(regstandard) \"${std}\"|" "$fsf"
    fi
}

if [ -z "${BIDS_ROOT:-}" ] || [ ! -d "$BIDS_ROOT" ]; then
    echo "ERROR: BIDS_ROOT is not a directory: ${BIDS_ROOT:-<unset>}" >&2
    echo "  export BIDS_ROOT to this host's BIDS tree before 03_make_fsf_files.sh" >&2
    exit 1
fi

if ! command -v fslhd >/dev/null 2>&1; then
    echo "ERROR: fslhd not in PATH (load FSL before 03_make_fsf_files.sh)" >&2
    exit 1
fi

if [ ! -f "$SUBJECT_CSV" ]; then
    echo "ERROR: subject CSV not found: $SUBJECT_CSV" >&2
    exit 1
fi

if ! evc_load_subjects; then
    exit 1
fi

echo ">> Number of subjects: ${#SUBJECTS[@]} (${EVC_SUBJECT_FILTER_DESC}; ${SUBJECT_CSV})"

template_fsf="${FSF_TEMPLATE_DIR}/sub-PXX_${EVC_SESSION}_${EVC_TASK}_analysis-1stROI_space-T1w.fsf"
if [ ! -f "$template_fsf" ]; then
    echo "ERROR: missing template: $template_fsf" >&2
    exit 1
fi
if ! evc_assert_no_legacy_regressor_paths "$template_fsf"; then
    exit 1
fi

n_ok=0
n_err=0
for subj in "${SUBJECTS[@]}"; do
    subj_id="sub-${subj}"
    fsf_dir="${FSF_FILES_ROOT}/${subj}"
    mkdir -p "$fsf_dir"
    fsf_out="${fsf_dir}/${subj}_${EVC_SESSION}_${EVC_TASK}_analysis-1stROI_space-T1w.fsf"
    nifti_file="${FMRIPREP_ROOT}/${subj_id}/${EVC_SESSION}/func/${subj_id}_${EVC_SESSION}_${EVC_TASK}_space-T1w_desc-preproc_bold.nii.gz"

    if [ ! -f "$nifti_file" ]; then
        echo "ERROR: ${subj_id}: missing T1w BOLD: ${nifti_file}" >&2
        n_err=$((n_err + 1))
        continue
    fi

    feat_out="${FSLFEAT_ROOT}/EVC/${subj_id}/${subj_id}_${FEAT_BASENAME}.feat"
    mkdir -p "$(dirname "$feat_out")"

    sed -e "s/sub-PXX/sub-${subj}/g" \
        -e "s|__REGRESSOR_EVENT_ROOT__|${REGRESSOR_EVENT_ROOT}|g" \
        -e "s|__BIDS_ROOT__|${BIDS_ROOT}|g" \
        "$template_fsf" > "$fsf_out"
    sed -i "s|^set feat_files(1) .*|set feat_files(1) \"${nifti_file}\"|g" "$fsf_out"
    sed -i "s|^set fmri(outputdir) .*|set fmri(outputdir) \"${feat_out}\"|g" "$fsf_out"
    rewrite_regstandard "$fsf_out"
    if ! evc_assert_no_legacy_regressor_paths "$fsf_out"; then
        exit 1
    fi
    if ! evc_assert_resolved_fsf_paths "$fsf_out"; then
        exit 1
    fi

    NO_VOLUMES=$(fslhd "$nifti_file" 2>/dev/null | awk '/^dim4/ {print $2; exit}')
    if ! [[ "${NO_VOLUMES}" =~ ^[1-9][0-9]*$ ]]; then
        echo "ERROR: ${subj_id}: cannot read dim4 from ${nifti_file}" >&2
        rm -f "$fsf_out"
        n_err=$((n_err + 1))
        continue
    fi
    sed -i "s!set fmri(npts) XXX_NTPS!set fmri(npts) ${NO_VOLUMES}!g" "$fsf_out"
    echo ">> ${subj_id}: ${fsf_out} npts=${NO_VOLUMES}"
    n_ok=$((n_ok + 1))
done

echo ">> wrote ${n_ok} FSF(s); errors=${n_err}"
if [ "$n_ok" -eq 0 ]; then
    echo "ERROR: no FSF files written" >&2
    exit 1
fi
if [ "$n_err" -gt 0 ]; then
    echo "WARN: ${n_err} subject(s) skipped (missing T1w BOLD or npts); 04 will omit them" >&2
fi
