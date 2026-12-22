#!/usr/bin/env bash
# Wish entry point. No scheduler or submission commands required.
set -euo pipefail
here="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
root="$(cd "$here/../../.." && pwd)"
export CODE_PATH="${CODE_PATH:-$root}"
# shellcheck source=../../../demo_paths.sh
source "$root/demo_paths.sh"
exec "${PYTHON_BIN:-python3}" "$root/gPPI_code/AT-seen-no-go/pipeline.py" local "$@"
