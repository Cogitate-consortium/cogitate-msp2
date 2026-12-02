#!/usr/bin/env bash
# Compare EVCLoc EVs/confounds in exclude/new vs exclude/old (SYNCHRONY_min_seen).
# Prints nothing per file when both copies exist and match.

_SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
exec python3 "${_SCRIPT_DIR}/compare_old_new_regressoreventfiles.py" "$@"
