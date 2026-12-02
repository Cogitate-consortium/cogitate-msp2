#!/usr/bin/env bash
# Compare EVCLoc EVs/confounds in exclude/new vs exclude/old (SYNCHRONY_min_seen),
# then copy EVCLoc files from new into derivatives/regressoreventfiles.
# --no-copy / --dry-run forwarded to the python script.

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${_SCRIPT_DIR}/compare_old_new_regressoreventfiles.py" "$@"
