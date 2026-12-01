#!/bin/bash
#SBATCH --nodes=1

### GPPI_EXPORT_BLOCK_INSERT ###
# 02_make_timecourse_files.sh inserts #SBATCH --output/--error and exports before the body runs.

module load FSL
module load SciPy-bundle/2024.05-gfbf-2024a

export OPENBLAS_NUM_THREADS=1

# Must match set fmri(ndelete) in 1st-level FSF. fMRIPrep keeps dummy volumes
# in desc-preproc_bold; FEAT deletes them before stats. feat_model reads a
# Custom (1 entry per volume) EV from the top and only npts-ndelete rows.
NDELETE=3

{
  echo ""
  echo "========== job start $(date -Iseconds) =========="
  echo "SLURM_JOB_ID=${SLURM_JOB_ID:-}"
  echo "SLURM_SUBMIT_DIR=${SLURM_SUBMIT_DIR:-}"
  echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST:-}"
} >> "${RUN_MARKER}"

preflight_fail() {
  local msg="$1"
  {
    echo ""
    echo "========== PREFLIGHT FAILED $(date -Iseconds) =========="
    echo "${msg}"
    echo "status=PREFLIGHT_FAILED"
  } >> "${RUN_MARKER}"
  printf '%s\n' "${msg}" | tee -a "${JOB_LOG}"
  exit 1
}

ts_nrows() {
  local f="$1"
  [ -f "$f" ] || { echo 0; return; }
  grep -c '[^[:space:]]' "$f" || true
}

ts_matches() {
  local f="$1" expected="$2"
  [ -f "$f" ] || return 1
  local n
  n=$(ts_nrows "$f")
  [ "$n" -eq "$expected" ]
}

mkdir -p "$(dirname "${JOB_LOG}")" || preflight_fail "cannot create log directory for JOB_LOG=${JOB_LOG}"
command -v fslmeants >/dev/null 2>&1 || preflight_fail "fslmeants not in PATH (is FSL loaded above?)"
command -v fslroi >/dev/null 2>&1 || preflight_fail "fslroi not in PATH (is FSL loaded above?)"
command -v fslnvols >/dev/null 2>&1 || preflight_fail "fslnvols not in PATH (is FSL loaded above?)"
[ -n "${FUNC_DATA}" ] || preflight_fail "FUNC_DATA is empty"
[ -f "${FUNC_DATA}" ] || preflight_fail "missing functional data: ${FUNC_DATA}"
[ -n "${SEED_LOC}" ] || preflight_fail "SEED_LOC is empty"
[ -f "${SEED_LOC}" ] || preflight_fail "missing LOC seed mask: ${SEED_LOC}"
[ -n "${SEED_FFA}" ] || preflight_fail "SEED_FFA is empty"
[ -f "${SEED_FFA}" ] || preflight_fail "missing FFA seed mask: ${SEED_FFA}"
[ -n "${TS_LOC}" ] || preflight_fail "TS_LOC is empty"
[ -n "${TS_FFA}" ] || preflight_fail "TS_FFA is empty"
mkdir -p "$(dirname "${TS_LOC}")" || preflight_fail "cannot create output directory for timecourses"

set +e
{
  echo ""
  echo "========== fslmeants $(date -Iseconds) =========="
  echo "FUNC_DATA=${FUNC_DATA}"
  echo "SEED_LOC=${SEED_LOC}"
  echo "SEED_FFA=${SEED_FFA}"
  echo "TS_LOC=${TS_LOC}"
  echo "TS_FFA=${TS_FFA}"
  echo "NDELETE=${NDELETE}"

  nvols=$(fslnvols "${FUNC_DATA}" | tr -d '[:space:]')
  echo "nvols=${nvols}"
  if ! [[ "${nvols}" =~ ^[0-9]+$ ]] || [ "${nvols}" -le "${NDELETE}" ]; then
    echo "ERROR: cannot drop ${NDELETE} dummy volumes from nvols=${nvols}"
    exit 1
  fi
  expected=$((nvols - NDELETE))
  echo "expected_seed_rows=${expected}"

  # Serialize official / no_slurm dAT-seen 02 jobs that share task-VG timecourses.
  lock="${TS_LOC%_LOC.txt}.lock"
  exec 200>"${lock}" || exit 1
  if command -v flock >/dev/null 2>&1; then
    flock 200 || exit 1
    echo ">> acquired lock ${lock}"
  else
    echo ">> flock not in PATH; using temp+mv only (${lock})"
  fi

  need_loc=1
  need_ffa=1
  if ts_matches "${TS_LOC}" "${expected}"; then
    echo ">> TS_LOC already has ${expected} rows, skipping"
    need_loc=0
  elif [ -f "${TS_LOC}" ]; then
    echo ">> TS_LOC has $(ts_nrows "${TS_LOC}") rows (expected ${expected}); re-extracting"
  fi
  if ts_matches "${TS_FFA}" "${expected}"; then
    echo ">> TS_FFA already has ${expected} rows, skipping"
    need_ffa=0
  elif [ -f "${TS_FFA}" ]; then
    echo ">> TS_FFA has $(ts_nrows "${TS_FFA}") rows (expected ${expected}); re-extracting"
  fi

  if [ "${need_loc}" -eq 0 ] && [ "${need_ffa}" -eq 0 ]; then
    exit 0
  fi

  tmpd=$(mktemp -d "${TMPDIR:-/tmp}/gppi_seed_trim.XXXXXX")
  trim="${tmpd}/bold_keep"
  echo ">> fslroi ${FUNC_DATA} ${trim} ${NDELETE} ${expected}"
  fslroi "${FUNC_DATA}" "${trim}" "${NDELETE}" "${expected}"
  st=$?
  echo "fslroi exit_code=${st}"
  if [ "${st}" -ne 0 ]; then
    rm -rf "${tmpd}"
    exit "${st}"
  fi

  write_seed_ts() {
    local out="$1" mask="$2" label="$3"
    local tmp="${out}.tmp.$$"
    rm -f "$tmp"
    fslmeants -i "${trim}" -o "$tmp" -m "$mask"
    local wst=$?
    echo "fslmeants ${label} exit_code=${wst}"
    if [ "${wst}" -ne 0 ]; then
      rm -f "$tmp"
      return "${wst}"
    fi
    if ! ts_matches "$tmp" "${expected}"; then
      echo "ERROR: ${label} temp has $(ts_nrows "$tmp") rows, expected ${expected}"
      rm -f "$tmp"
      return 1
    fi
    mv -f "$tmp" "$out"
  }

  exit_ts=0
  if [ "${need_loc}" -eq 1 ]; then
    write_seed_ts "${TS_LOC}" "${SEED_LOC}" "LOC" || exit_ts=$?
  fi
  if [ "${need_ffa}" -eq 1 ]; then
    write_seed_ts "${TS_FFA}" "${SEED_FFA}" "FFA" || exit_ts=$?
  fi

  rm -f "${trim}.nii.gz" "${trim}.nii"
  rm -rf "${tmpd}"

  if [ "${exit_ts}" -eq 0 ]; then
    if [ "${need_loc}" -eq 1 ] && ! ts_matches "${TS_LOC}" "${expected}"; then
      echo "ERROR: TS_LOC has $(ts_nrows "${TS_LOC}") rows, expected ${expected}"
      exit_ts=1
    fi
    if [ "${need_ffa}" -eq 1 ] && ! ts_matches "${TS_FFA}" "${expected}"; then
      echo "ERROR: TS_FFA has $(ts_nrows "${TS_FFA}") rows, expected ${expected}"
      exit_ts=1
    fi
  fi
  exit "${exit_ts}"
} 2>&1 | tee -a "${JOB_LOG}"
exit_ts=${PIPESTATUS[0]}
set -e

{
  echo ""
  echo "========== job finished $(date -Iseconds) =========="
  echo "timecourse_exit_code=${exit_ts}"
  echo "---- last 80 lines of ${JOB_LOG} ----"
  tail -n 80 "${JOB_LOG}" 2>/dev/null || echo "(could not read JOB_LOG)"
} >> "${RUN_MARKER}"

if [ "${exit_ts}" -eq 0 ]; then
  echo "status=TIMECOURSE_OK" >> "${RUN_MARKER}"
else
  echo "status=TIMECOURSE_FAILED" >> "${RUN_MARKER}"
fi
exit "${exit_ts}"
