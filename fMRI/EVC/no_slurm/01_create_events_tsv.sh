#!/usr/bin/env bash
# Wrapper: same 01 as EVC/ (writes BIDS events; no Slurm).

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${_SCRIPT_DIR}/../01_create_events_tsv.py" "$@"
