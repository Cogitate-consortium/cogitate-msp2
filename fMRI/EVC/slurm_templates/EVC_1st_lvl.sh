#!/bin/bash
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --partition=octopus
#SBATCH --time=6:00:00
#SBATCH --mem=8G

### EVC_EXPORT_BLOCK_INSERT ###
# 04_run_EVC_1st_level.sh inserts #SBATCH --output/--error and exports before the body runs.

module load FSL 2>/dev/null || module load FSL
module load SciPy-bundle/2024.05-gfbf-2024a 2>/dev/null || true

export OPENBLAS_NUM_THREADS=1
export FSLPARALLEL="${FSLPARALLEL:-0}"
export FSLOUTPUTTYPE="${FSLOUTPUTTYPE:-NIFTI_GZ}"

{
  echo ""
  echo "========== job start $(date -Iseconds) =========="
  echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
} >> "${RUN_MARKER}"

preflight_fail() {
  local msg="$1"
  {
    echo ""
    echo "========== PREFLIGHT FAILED $(date -Iseconds) =========="
    echo "${msg}"
    echo "status=PREFLIGHT_FAILED"
  } >> "${RUN_MARKER}"
  printf '%s\n' "${msg}" | tee -a "${FEAT_LOG}"
  exit 1
}

fsf_path_exists() {
  local path="$1"
  [[ -e "${path}" ]] && return 0
  [[ "${path}" == *.nii.gz ]] && return 1
  [[ -e "${path}.nii.gz" ]] && return 0
  return 1
}

mkdir -p "$(dirname "${FEAT_LOG}")" || preflight_fail "cannot create log directory for FEAT_LOG=${FEAT_LOG}"
[ -n "${FSF_FILE}" ] || preflight_fail "FSF_FILE is empty"
[ -f "${FSF_FILE}" ] || preflight_fail "missing FSF file: ${FSF_FILE}"
[ -r "${FSF_FILE}" ] || preflight_fail "unreadable FSF file: ${FSF_FILE}"
command -v feat >/dev/null 2>&1 || preflight_fail "feat not in PATH (is FSL loaded above?)"

missing=""
while IFS= read -r line || [ -n "${line}" ]; do
  [[ "${line}" == *\"*\"* ]] || continue
  t="${line#*\"}"
  path="${t%%\"*}"
  [[ -n "${path}" ]] || continue
  if ! fsf_path_exists "${path}"; then
    missing="${missing}${missing:+$'\n'}  missing: ${path}"
  fi
done < <(grep -E '^(set feat_files\(1\)|set confoundev_files\(1\)|set fmri\(custom[0-9]+\))' "${FSF_FILE}" 2>/dev/null || true)
[[ -z "${missing}" ]] || preflight_fail "referenced paths from FSF are missing:${missing}"

feat_out="$(awk -F'"' '/^set fmri\(outputdir\)/ {print $2; exit}' "${FSF_FILE}")"
[ -n "${feat_out}" ] || preflight_fail "could not read fmri(outputdir) from ${FSF_FILE}"
mkdir -p "$(dirname "${feat_out}")" || preflight_fail "cannot create parent of ${feat_out}"

set +e
feat "${FSF_FILE}" 2>&1 | tee -a "${FEAT_LOG}"
exit_feat=${PIPESTATUS[0]}
set -e
{
  echo ""
  echo "========== job finished $(date -Iseconds) =========="
  echo "feat_exit_code=${exit_feat}"
  tail -n 150 "${FEAT_LOG}" 2>/dev/null || true
} >> "${RUN_MARKER}"
if [ "${exit_feat}" -eq 0 ]; then
  echo "status=FEAT_OK" >> "${RUN_MARKER}"
else
  echo "status=FEAT_FAILED" >> "${RUN_MARKER}"
fi
exit "${exit_feat}"
