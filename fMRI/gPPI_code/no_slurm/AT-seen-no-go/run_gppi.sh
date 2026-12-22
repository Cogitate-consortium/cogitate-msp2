#!/usr/bin/env bash
# Wish entry point. No scheduler or submission commands required.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
export CODE_PATH="${CODE_PATH:-$root}"
# shellcheck source=../../../demo_paths.sh
source "$root/demo_paths.sh"
source "$here/../wish_defaults.sh"
if [[ ${1:-} == monitor ]]; then
    exec "${PYTHON_BIN:-python3}" -B "$root/gPPI_code/monitor.py" AT-seen-no-go "${@:2}"
fi
if [[ ${1:-} == cleanup-failed ]]; then
    exec "${PYTHON_BIN:-python3}" "$root/gPPI_code/cleanup_failed_scratch.py" AT-seen-no-go "${@:2}"
fi
exec "${PYTHON_BIN:-python3}" "$root/gPPI_code/AT-seen-no-go/pipeline.py" local "$@"
