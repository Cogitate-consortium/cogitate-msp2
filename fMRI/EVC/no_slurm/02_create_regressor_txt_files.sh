#!/usr/bin/env bash
# Wrapper: same 02 as EVC/ (writes regressoreventfiles; no Slurm).

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${_SCRIPT_DIR}/../02_create_regressor_txt_files.py" "$@"
