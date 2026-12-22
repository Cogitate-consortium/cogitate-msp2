#!/usr/bin/env bash
# Sourced by the Wish SPM/PPPI launchers only. Explicit settings take precedence.
export GPPI_NJOBS="${GPPI_NJOBS:-6}"
export GPPI_GROUP_NJOBS="${GPPI_GROUP_NJOBS:-8}"
export GPPI_SCRATCH_ROOT="${GPPI_SCRATCH_ROOT:-/dev/shm}"
export GPPI_SCRATCH_WAIT_SECONDS="${GPPI_SCRATCH_WAIT_SECONDS:-3600}"
export GPPI_RAM_RESERVE_GIB="${GPPI_RAM_RESERVE_GIB:-50}"
export GPPI_KEEP_SCRATCH="${GPPI_KEEP_SCRATCH:-0}"

# For other roots leave the filesystem-specific reserve to pppi_scratch.py.
if [[ $GPPI_SCRATCH_ROOT == /dev/shm ]]; then
    export GPPI_SCRATCH_RESERVE_GIB="${GPPI_SCRATCH_RESERVE_GIB:-25}"
fi
