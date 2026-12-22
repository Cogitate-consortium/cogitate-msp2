#!/usr/bin/env bash
# SLURM entry point. The no_slurm wrapper uses the same workers.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../.." && pwd)"
export CODE_PATH="${CODE_PATH:-$root}"
# shellcheck source=../../demo_paths.sh
source "$root/demo_paths.sh"
if [[ ${1:-} == cleanup-failed ]]; then
    exec "${PYTHON_BIN:-python3}" "$root/gPPI_code/cleanup_failed_scratch.py" AT-seen-no-go "${@:2}"
fi
exec "${PYTHON_BIN:-python3}" "$here/pipeline.py" slurm "$@"
