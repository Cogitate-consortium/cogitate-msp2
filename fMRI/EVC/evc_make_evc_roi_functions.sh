# Shared helpers for EVC functional ROI (06_make_evc_roi.sh). Source after evc_config.sh.
# Not executable on its own.

: "${EVC_SESSION:?}"
: "${EVC_TASK:?}"
: "${FMRIPREP_ROOT:?}"
: "${EVC_ROIS_ROOT:?}"

MNI_REF=""
T1W_TO_MNI_XFM=""

evc_find_mni_ref() {
    local subj_id="$1"
    local _func_dir="${FMRIPREP_ROOT}/${subj_id}/${EVC_SESSION}/func"
    local _prefix="${subj_id}_${EVC_SESSION}_${EVC_TASK}"
    local _cand

    MNI_REF=""
    for _cand in \
        "${_func_dir}/${_prefix}_space-MNI152NLin2009cAsym_boldref.nii.gz" \
        "${_func_dir}/${subj_id}_${EVC_SESSION}_task-VG_run-1_space-MNI152NLin2009cAsym_boldref.nii.gz" \
        "${_func_dir}/${subj_id}_ses-V1_task-Dur_run-1_space-MNI152NLin2009cAsym_boldref.nii.gz"; do
        if [ -f "$_cand" ]; then
            MNI_REF="$_cand"
            return 0
        fi
    done
    return 1
}

# fMRIPrep composite warp (T1w world → MNI152NLin2009cAsym). Do not use
# flirt -usesqform here: that only resamples onto the MNI voxel grid using
# native-space headers, so the mask is not in standard space.
evc_find_t1w_to_mni_xfm() {
    local subj_id="$1"
    local _dir _f

    T1W_TO_MNI_XFM=""
    for _dir in \
        "${FMRIPREP_ROOT}/${subj_id}/${EVC_SESSION}/anat" \
        "${FMRIPREP_ROOT}/${subj_id}/ses-V1/anat" \
        "${FMRIPREP_ROOT}/${subj_id}/anat"; do
        [ -d "$_dir" ] || continue
        for _f in "$_dir"/*from-T1w_to-MNI152NLin2009cAsym*xfm.h5; do
            if [ -f "$_f" ]; then
                T1W_TO_MNI_XFM="$_f"
                return 0
            fi
        done
    done
    return 1
}

evc_warp_to_mni() {
    local in_img="$1"
    local out_img="$2"
    local interp="$3"
    local subj_id="$4"
    local _ants_interp="Linear"

    if [ -z "$MNI_REF" ] || [ ! -f "$MNI_REF" ]; then
        echo "ERROR: MNI_REF is not set or missing (call evc_find_mni_ref first)" >&2
        return 1
    fi
    if ! evc_find_t1w_to_mni_xfm "$subj_id"; then
        echo "ERROR: missing fMRIPrep T1w→MNI152NLin2009cAsym warp for ${subj_id}" >&2
        return 1
    fi
    if ! command -v antsApplyTransforms >/dev/null 2>&1; then
        echo "ERROR: antsApplyTransforms not in PATH (load ANTs)" >&2
        return 1
    fi

    [ "$interp" = "nearestneighbour" ] && _ants_interp="NearestNeighbor"

    antsApplyTransforms -d 3 \
        --input "$in_img" \
        --reference-image "$MNI_REF" \
        --output "$out_img" \
        --interpolation "$_ants_interp" \
        --default-value 0 \
        --transform "$T1W_TO_MNI_XFM" || return 1

    # Some ANTs builds write uncompressed .nii even when the output name is .nii.gz.
    _plain="${out_img%.nii.gz}.nii"
    if [ ! -f "$out_img" ] && [ -f "$_plain" ]; then
        gzip -f "$_plain" || return 1
    fi
    [ -f "$out_img" ] || return 1

    if [ "$interp" = "nearestneighbour" ]; then
        fslmaths "$out_img" -bin "$out_img" || return 1
    fi
}

evc_build_top_voxel_roi() {
    local masked_tlbr="$1"
    local masked_trbl="$2"
    local roi_out="$3"
    local top_n="$4"
    local total_vox="$5"

    MASKED_TLBR="$masked_tlbr" \
    MASKED_TRBL="$masked_trbl" \
    ROI_OUT="$roi_out" \
    EVC_ROI_TOP_N_PER_CONTRAST="$top_n" \
    EVC_ROI_TOTAL_VOXELS="$total_vox" \
    python3 <<'PY'
import os
import sys
import numpy as np
import nibabel as nib

top_n = int(os.environ["EVC_ROI_TOP_N_PER_CONTRAST"])
total_vox = int(os.environ["EVC_ROI_TOTAL_VOXELS"])
fill_n = max(0, total_vox - top_n)
paths = {
    "tlbr": os.environ["MASKED_TLBR"],
    "trbl": os.environ["MASKED_TRBL"],
}
out_path = os.environ["ROI_OUT"]

img1 = nib.load(paths["tlbr"])
d1 = img1.get_fdata().ravel()
d2 = nib.load(paths["trbl"]).get_fdata().ravel()
affine = img1.affine

mask = np.zeros(d1.size, dtype=np.float32)

k1 = min(top_n, d1.size)
idx1 = np.argsort(d1)[::-1][:k1]
mask[idx1] = 1.0

if fill_n > 0:
    d2_rank = d2.copy()
    d2_rank[mask > 0] = -np.inf
    k2 = min(fill_n, d2.size)
    idx2 = np.argsort(d2_rank)[::-1][:k2]
    idx2 = idx2[d2_rank[idx2] > -np.inf]
    mask[idx2] = 1.0

roi = mask.reshape(img1.shape)
n_vox = int(mask.sum())
hdr = img1.header.copy()
nib.save(nib.Nifti1Image(roi, affine, hdr), out_path)
print(n_vox, file=sys.stderr)
PY
}
