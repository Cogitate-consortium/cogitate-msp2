#!/usr/bin/env bash
#
# Copy gPPI group-level products (no_slurm steps 10–14) from {BIDS_ROOT}/derivatives
# into this repo's gitignored derivatives/ tree. All three seen conditions.
#
# Step 10: 3rd-level FEAT z-maps only (not the .gfeat).
#   zstat1 / thresh_zstat1 = pref > nonpref
#   zstat2 / thresh_zstat2 = nonpref > pref
# Step 11: EVC ROI-mean tables (FFA/LOC are columns; no NIfTIs).
# Step 12: voxel-wise Bayes Factor maps.
# Step 13: BF ROI summary CSVs.
# Step 14: frequentist cluster-corrected ROI voxel-count CSVs.
# Figures: inflated positive-cluster plots from plot_gppi_positive_clusters.py
#   ({BIDS_ROOT}/derivatives/gppi/figures/gppi_positive_clusters/).
#
# Usage: bash gPPI_code/fetch_derivatives.sh
# Optional: BIDS_ROOT, DEST, FILTER_COL (default SYNCHRONY_min_seen).
#
# Missing or ambiguous sources are warned and skipped. Exit 1 if any were missing.

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
_CODE_ROOT="$(cd "${_SCRIPT_DIR}/.." && pwd)"
# shellcheck source=../demo_paths.sh
source "${_CODE_ROOT}/demo_paths.sh"

set -euo pipefail

DEST="${DEST:-${_CODE_ROOT}/derivatives}"
FILTER_COL="${FILTER_COL:-SYNCHRONY_min_seen}"
FSLFEAT_ROOT="${BIDS_ROOT}/derivatives/fslFeat"
GPPI_DERIV="${BIDS_ROOT}/derivatives/gppi"
BF_DERIV="${BIDS_ROOT}/derivatives/bf"

n_copied=0
n_missing=0

copy_one() {
    local src="$1"
    local dest="$2"
    if [ ! -e "$src" ]; then
        echo "WARN: missing ${src}" >&2
        n_missing=$((n_missing + 1))
        return 0
    fi
    mkdir -p "$(dirname "$dest")"
    cp -f "$src" "$dest"
    echo "  ${src} -> ${dest}"
    n_copied=$((n_copied + 1))
}

# Resolve unique 3rd-level .gfeat. Sets RESOLVED_GFEAT or leaves it empty.
resolve_gfeat() {
    local group_dir="$1"
    local pattern="$2"
    local label="$3"
    local -a matches
    RESOLVED_GFEAT=""

    shopt -s nullglob
    matches=( "${group_dir}"/${pattern} )
    shopt -u nullglob

    if [ ${#matches[@]} -eq 0 ]; then
        echo "WARN: no gfeat for ${label}: ${group_dir}/${pattern}" >&2
        n_missing=$((n_missing + 1))
        return 1
    fi
    if [ ${#matches[@]} -gt 1 ]; then
        echo "WARN: multiple gfeat for ${label}; skipping:" >&2
        printf '      %s\n' "${matches[@]}" >&2
        n_missing=$((n_missing + 1))
        return 1
    fi
    RESOLVED_GFEAT="${matches[0]}"
    return 0
}

fetch_10() {
    local cond="$1"
    local task="$2"
    local seed="$3"
    local group_dir="${FSLFEAT_ROOT}/gPPI_${cond}/group"
    local pattern="N*_ses-V2_task-${task}_analysis-3rdGLM_PPI_${seed}-MNI152NLin2009cAsym_desc-cope4.gfeat"
    local out="${DEST}/${cond}/10_3rd_level"

    echo ">> ${cond} 10_3rd_level ${seed}"
    if ! resolve_gfeat "$group_dir" "$pattern" "${cond} ${seed}"; then
        return 0
    fi
    local gfeat="${RESOLVED_GFEAT}"
    echo "   gfeat=${gfeat}"
    copy_one "${gfeat}/cope1.feat/stats/zstat1.nii.gz" \
        "${out}/${seed}_zstat_unthresh_pref_gt_nonpref.nii.gz"
    copy_one "${gfeat}/cope1.feat/thresh_zstat1.nii.gz" \
        "${out}/${seed}_zstat_thresh_pref_gt_nonpref.nii.gz"
    copy_one "${gfeat}/cope1.feat/stats/zstat2.nii.gz" \
        "${out}/${seed}_zstat_unthresh_nonpref_gt_pref.nii.gz"
    copy_one "${gfeat}/cope1.feat/thresh_zstat2.nii.gz" \
        "${out}/${seed}_zstat_thresh_nonpref_gt_pref.nii.gz"
}

fetch_11() {
    local cond="$1"
    local out="${DEST}/${cond}/11_evc_tables"
    local src="${GPPI_DERIV}"

    echo ">> ${cond} 11_evc_tables"
    copy_one "${src}/gppi_${cond}_evc_roi_means_cope_${FILTER_COL}.csv" \
        "${out}/gppi_${cond}_evc_roi_means_cope_${FILTER_COL}.csv"
    copy_one "${src}/gppi_${cond}_evc_roi_means_zstat_${FILTER_COL}.csv" \
        "${out}/gppi_${cond}_evc_roi_means_zstat_${FILTER_COL}.csv"
    copy_one "${src}/gppi_${cond}_evc_averaging_inclusion_report.txt" \
        "${out}/gppi_${cond}_evc_averaging_inclusion_report.txt"
}

fetch_12() {
    local cond="$1"
    local seed="$2"
    local src="${BF_DERIV}/${cond}/${seed}"
    local out="${DEST}/${cond}/12_bf_maps"

    echo ">> ${cond} 12_bf_maps ${seed}"
    copy_one "${src}/bf10.nii.gz" "${out}/${seed}_bf10.nii.gz"
    copy_one "${src}/log10_bf10.nii.gz" "${out}/${seed}_log10_bf10.nii.gz"
    copy_one "${src}/bf01.nii.gz" "${out}/${seed}_bf01.nii.gz"
    copy_one "${src}/log10_bf01.nii.gz" "${out}/${seed}_log10_bf01.nii.gz"
}

fetch_13() {
    local cond="$1"
    local seed="$2"
    local src="${BF_DERIV}/${cond}"
    local out="${DEST}/${cond}/13_bf_tables"
    local bf

    echo ">> ${cond} 13_bf_tables ${seed}"
    for bf in bf10 bf01; do
        copy_one "${src}/${seed}_${bf}_roi_summary.csv" \
            "${out}/${cond}_${seed}_${bf}_roi_summary.csv"
        copy_one "${src}/${seed}_${bf}_GNW_roi_summary.csv" \
            "${out}/${cond}_${seed}_${bf}_GNW_roi_summary.csv"
        copy_one "${src}/${seed}_${bf}_IIT_roi_summary.csv" \
            "${out}/${cond}_${seed}_${bf}_IIT_roi_summary.csv"
    done
}

fetch_14() {
    local cond="$1"
    local seed="$2"
    local src="${GPPI_DERIV}/${cond}"
    local out="${DEST}/${cond}/14_freq_tables"

    echo ">> ${cond} 14_freq_tables ${seed}"
    copy_one "${src}/${seed}_thresh_zstat1_roi_summary.csv" \
        "${out}/${cond}_${seed}_thresh_pref_gt_nonpref_roi_summary.csv"
    copy_one "${src}/${seed}_thresh_zstat1_GNW_roi_summary.csv" \
        "${out}/${cond}_${seed}_thresh_pref_gt_nonpref_GNW_roi_summary.csv"
    copy_one "${src}/${seed}_thresh_zstat1_IIT_roi_summary.csv" \
        "${out}/${cond}_${seed}_thresh_pref_gt_nonpref_IIT_roi_summary.csv"
    copy_one "${src}/${seed}_thresh_zstat2_roi_summary.csv" \
        "${out}/${cond}_${seed}_thresh_nonpref_gt_pref_roi_summary.csv"
    copy_one "${src}/${seed}_thresh_zstat2_GNW_roi_summary.csv" \
        "${out}/${cond}_${seed}_thresh_nonpref_gt_pref_GNW_roi_summary.csv"
    copy_one "${src}/${seed}_thresh_zstat2_IIT_roi_summary.csv" \
        "${out}/${cond}_${seed}_thresh_nonpref_gt_pref_IIT_roi_summary.csv"
}

fetch_condition() {
    local cond="$1"
    local task="$2"
    local seed

    echo "==== ${cond} (task-${task}) ===="
    for seed in FFA LOC; do
        fetch_10 "$cond" "$task" "$seed"
    done
    fetch_11 "$cond"
    for seed in FFA LOC; do
        fetch_12 "$cond" "$seed"
        fetch_13 "$cond" "$seed"
        fetch_14 "$cond" "$seed"
    done
}

fetch_figures() {
    local src="${GPPI_DERIV}/figures/gppi_positive_clusters"
    local out="${DEST}/gppi/figures/gppi_positive_clusters"
    local -a files
    local f

    echo "==== figures (gppi_positive_clusters) ===="
    if [ ! -d "$src" ]; then
        echo "WARN: missing figure directory ${src}" >&2
        n_missing=$((n_missing + 1))
        return 0
    fi
    shopt -s nullglob
    files=( "${src}"/* )
    shopt -u nullglob
    if [ ${#files[@]} -eq 0 ]; then
        echo "WARN: no files in ${src}" >&2
        n_missing=$((n_missing + 1))
        return 0
    fi
    for f in "${files[@]}"; do
        if [ -f "$f" ]; then
            copy_one "$f" "${out}/$(basename "$f")"
        fi
    done
}

echo "BIDS_ROOT=${BIDS_ROOT}"
echo "DEST=${DEST}"
echo "FILTER_COL=${FILTER_COL}"

fetch_condition AT-seen-go Replay
fetch_condition AT-seen-no-go Replay
fetch_condition dAT-seen VG
fetch_figures

echo ">> copied=${n_copied} missing=${n_missing}"
if [ "$n_missing" -gt 0 ]; then
    echo "ERROR: ${n_missing} source(s) missing or ambiguous (see WARN lines)" >&2
    exit 1
fi
