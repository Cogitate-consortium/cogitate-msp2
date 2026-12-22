#!/usr/bin/env bash
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=1
#SBATCH --mem=24G
#SBATCH --time=12:00:00
set -euo pipefail
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
# Slurm runs a spool copy, so use the absolute driver path from the launcher.
driver=$1
stage=$2
shift 2
item=${!#}
args=()
if [[ $stage == subjects ]]; then
    args=(--subject "$item")
    if [[ $1 == --force || $1 == --resume-glm ]]; then args+=("$1"); fi
fi
log="$BIDS_ROOT/derivatives/spm_gppi/AT-seen-no-go/logs/$item.log"
echo "Starting $item; log: $log"
exec "${PYTHON_BIN:-python3}" -u "$driver" worker "$stage" "${args[@]}" >>"$log" 2>&1
