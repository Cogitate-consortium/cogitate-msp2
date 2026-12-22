#!/usr/bin/env bash
# gPPI 3rd-level group FEAT (08–10). Source this file in 3rd-level scripts.
#
# Each analysis uses 1st-level cope 4 (ppi_pref_gt_nonpref) after 2nd-level pooling:
#   PPI_FFA → cope 4 (ppi_CorrectrejectFace - ppi_CorrectrejectObject)
#   PPI_LOC → cope 4 (ppi_CorrectrejectObject - ppi_CorrectrejectFace)

GPPI_3RD_ANALYSES=(PPI_LOC PPI_FFA)

gppi_3rd_cope_for() {
    case "$1" in
        PPI_FFA) echo 4 ;;
        PPI_LOC) echo 4 ;;
        *)
            echo "ERROR: unknown gPPI 3rd-level analysis: $1" >&2
            return 1
            ;;
    esac
}
