"""gPPI 3rd-level group FEAT: analyses and 2nd-level copes pooled at 3rd level."""

ANALYSES = ("PPI_LOC", "PPI_FFA")

# 2nd-level cope index per analysis (1st-level contrasts pooled at 2nd level):
#   cope 4 = ppi_pref_gt_nonpref (FFA: ppi_probedSeenFace - ppi_probedSeenObject;
#            LOC: ppi_probedSeenObject - ppi_probedSeenFace)
ANALYSIS_COPE: dict[str, int] = {
    "PPI_FFA": 4,
    "PPI_LOC": 4,
}

COPE_LABELS: dict[int, str] = {
    4: "ppi_pref_gt_nonpref",
}
