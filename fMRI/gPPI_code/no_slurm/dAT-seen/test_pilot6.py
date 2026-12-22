"""Synthetic Wish pilot checks; no MATLAB or Wish dataset required."""
from contextlib import redirect_stdout
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import pilot6 as pilot


def record(n, face, obj, false_alarm=1):
    return {
        "runs": [{"number": i} for i in range(1, n + 1)],
        "seeds": {"FFA": {}, "LOC": {}},
        "counts": {str(i): {"probedSeenFace": face, "probedSeenObject": obj,
                            "probedFalsealarmNone": false_alarm} for i in range(1, n + 1)},
    }


class PilotTest(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.csv = self.root / "pilot.csv"
        self.cohort = self.root / "cohort.csv"
        self.records = {}
        for site in ("SC", "SD"):
            self.records.update({
                f"sub-{site}101": record(8, 8, 8),
                f"sub-{site}102": record(8, 4, 9),
                f"sub-{site}103": record(8, 9, 3, 0),
                f"sub-{site}104": record(6 if site == "SC" else 8, 6, 6),
            })
        self.records["sub-SC105"] = record(8, 10, 10)
        del self.records["sub-SC105"]["seeds"]["LOC"]
        self.write_csv(self.cohort, [*self.records, "sub-SC108", "sub-SD106"])
        self.checkpoint("sub-SD106", {"status": "failed"})
        self.disk = self.start(patch.object(pilot.shutil, "disk_usage"))
        self.disk.return_value.free = 110 * pilot.GIB
        self.start(patch.dict(os.environ, GPPI_SCRATCH_ROOT=str(self.root),
                              GPPI_SCRATCH_RESERVE_GIB="50"))
        self.start(patch.object(pilot, "COHORT", self.cohort))
        self.start(patch.object(pilot.data, "OUTPUT", self.root))
        self.start(patch.object(pilot.data, "participant", side_effect=self.records.__getitem__))
        self.start(patch.object(pilot, "peak_bytes", return_value=10 * pilot.GIB))

    def start(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def checkpoint(self, sub, state):
        directory = self.root / sub
        directory.mkdir(exist_ok=True)
        (directory / "current.json").write_text(json.dumps(state))

    @staticmethod
    def write_csv(path, subs):
        path.write_text("sub_code;SYNCHRONY_min_seen\n" +
                        "".join(f"{sub};TRUE\n" for sub in subs))

    def stage(self, name):
        out = io.StringIO()
        with patch.object(sys, "argv", ["pilot6.py", name, str(self.csv)]), redirect_stdout(out):
            pilot.main()
        return out.getvalue()

    def test_profiles_and_revalidation(self):
        original = self.cohort.read_bytes()
        output = self.stage("prepare")
        self.assertIn("short    sub-SC104", output)
        self.assertIn("fallback sub-SD102", output)
        self.assertEqual(pilot.data.subjects(self.csv), [
            "sub-SC101", "sub-SC103", "sub-SC104", "sub-SD101", "sub-SD103", "sub-SD102"])
        self.assertEqual(self.stage("run").count("verified"), 6)
        self.assertEqual(self.cohort.read_bytes(), original)
        with self.assertRaisesRegex(ValueError, "overwrite"):
            self.stage("prepare")
        self.records["sub-SD102"]["runs"] = []
        with self.assertRaisesRegex(ValueError, "SD102"):
            self.stage("run")

    def test_insufficient_site(self):
        for code in ("SC102", "SC103"):
            self.records["sub-" + code]["runs"] = []
        with self.assertRaisesRegex(ValueError, "SC: need"):
            self.stage("prepare")
        self.assertFalse(self.csv.exists())

    def test_reserve_at_prepare_and_launch(self):
        self.disk.return_value.free -= 1
        with self.assertRaisesRegex(ValueError, "Insufficient scratch"):
            self.stage("prepare")
        self.assertFalse(self.csv.exists())
        self.disk.return_value.free += 1
        self.stage("prepare")
        self.disk.return_value.free -= 1
        with self.assertRaisesRegex(ValueError, "Insufficient scratch"):
            self.stage("run")

    def test_wrong_list(self):
        self.stage("prepare")
        subs = pilot.data.subjects(self.csv)
        for replacement in ("sub-SC108", "sub-SD104", "sub-SC999", subs[1]):
            self.write_csv(self.csv, [replacement, *subs[1:]])
            with self.subTest(replacement=replacement), self.assertRaises(ValueError):
                self.stage("run")
        self.write_csv(self.csv, subs[:-1])
        with self.assertRaises(ValueError):
            self.stage("check")

    def test_checkpoint_blocks_run_but_allows_report(self):
        self.stage("prepare")
        self.checkpoint("sub-SC101", {"status": "complete", "work": str(self.root),
                                      "images": {"FFA": "contrast"}, "scratch_cleaned": True})
        (self.root / "FFA").mkdir()
        qc = {"runs": [1, 2], "overlap": 288, "face_object": {"weights": [.5, -.5, .5, -.5]}}
        (self.root / "FFA" / "qc.json").write_text(json.dumps(qc))
        with self.assertRaisesRegex(ValueError, "already attempted"):
            self.stage("run")
        self.disk.return_value.free = 0
        report = self.stage("check")
        self.assertIn("weight sums=1, -1", report)
        self.assertEqual(report.count("no checkpoint"), 5)


if __name__ == "__main__":
    unittest.main()
