"""Synthetic checks for EVC table statistics."""
import csv
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import stats_evc_table as stats


def write_table(path, rows, columns):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh, delimiter=";")
        writer.writerow(["sub_code", *columns])
        writer.writerows(rows)


class Stats(unittest.TestCase):
    def test_new_contrast_table(self):
        with tempfile.TemporaryDirectory() as tmp:
            bids = Path(tmp) / "bids"
            table = (bids / "derivatives/spm_gppi/dAT-seen"
                     / "gppi_dAT-seen_evc_roi_means_con_SYNCHRONY_min_seen.csv")
            write_table(table, [("SC001", "1.5", "0.5"), ("SC002", "2.5", "1.5"),
                                ("SC003", "0.5", "-0.5")], ("FFA_con", "LOC_con"))
            argv = ["stats_evc_table.py", "--analysis", "dAT-seen", "--bids-root", str(bids)]
            with patch.object(sys, "argv", argv):
                self.assertEqual(stats.main(), 0)
            report = (table.parent / "gppi_dAT-seen_evc_roi_con_stats_SYNCHRONY_min_seen.txt").read_text(
                encoding="utf-8")
            self.assertIn("FFA_con=face minus object; LOC_con=object minus face", report)
            self.assertIn("## FFA_con vs 0", report)
            self.assertIn("## (FFA_con + LOC_con) / 2 vs 0", report)
            self.assertIn("n=3  mean=1.5", report)

    def test_legacy_fsl_table_from_wrapper_out_dir(self):
        with tempfile.TemporaryDirectory() as tmp:
            bids = Path(tmp) / "bids"
            legacy = bids / "derivatives/gppi"
            write_table(legacy / "gppi_dAT-seen_evc_roi_means_zstat_SYNCHRONY_min_seen.csv",
                        [("SC001", "1", "2"), ("SC002", "3", "4")],
                        ("FFA_zstat", "LOC_zstat"))
            argv = ["stats_evc_table.py", "--analysis", "dAT-seen", "--bids-root", str(bids),
                    "--out-dir", str(legacy)]
            with patch.object(sys, "argv", argv):
                self.assertEqual(stats.main(), 0)
            report = (legacy / "gppi_dAT-seen_evc_roi_zstat_stats_SYNCHRONY_min_seen.txt").read_text(
                encoding="utf-8")
            self.assertIn("## FFA_zstat vs 0", report)


if __name__ == "__main__":
    unittest.main()
