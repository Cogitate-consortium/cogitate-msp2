"""Exercise cleanup against disposable attempts only. No MATLAB or subject data."""
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import cleanup_failed_scratch as cleaner

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "dAT-seen"))
import pipeline


class Cleanup(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        if os.name != "posix":
            # Windows has neither POSIX mode bits nor flock.
            for mock in (patch.object(os, "getuid", create=True, return_value=123),
                         patch.object(cleaner, "check_private"),
                         patch.dict(sys.modules, fcntl=MagicMock())):
                mock.start()
                self.addCleanup(mock.stop)
        output = patch.object(pipeline, "OUTPUT", self.root / "permanent")
        output.start()
        self.addCleanup(output.stop)
        self.base = self.root / f"dat-gppi-{os.getuid()}"
        self.base.mkdir(mode=0o700)
        self.scans = self.attempt("sub-A")
        self.current = pipeline.OUTPUT / "sub-A/current.json"
        self.work = self.current.parent / "attempt-test"

    def attempt(self, sub, status="failed", durable=False):
        directory = pipeline.OUTPUT / sub
        work = directory / "attempt-test"
        work.mkdir(parents=True)
        (work / "glm.log").write_text("diagnostics")
        (directory / "worker.lock").touch()
        scans = work if durable else self.base / f"{sub}-test"
        if not durable:
            scans.mkdir(mode=0o700)
            (scans / ".attempt").write_text(str(work), encoding="utf-8")
        run = scans / "run-2"
        run.mkdir()
        for name in ("svol_00001.nii", "vol_00002.nii", "test_desc-preproc_bold.nii"):
            (run / name).write_bytes(b"partial")
        pipeline.write_json(work / "inputs.json", {
            "subject": sub, "scan_root": str(scans),
            "runs": [{"number": 2, "scans": 10, "bold": "test_desc-preproc_bold.nii.gz"}]})
        pipeline.write_json(directory / "current.json", {
            "work": str(work), "scan_root": str(scans), "status": status, "error": "test"})
        return scans

    def test_preview_cleanup_and_repeat(self):
        protected = [self.attempt("sub-B", "running"), self.attempt("sub-C", "complete"),
                     self.attempt("sub-D", durable=True)]
        before = self.current.read_bytes()
        self.assertEqual(cleaner.cleanup(pipeline, self.root, None, False), 0)
        self.assertEqual(before, self.current.read_bytes())
        self.assertTrue((self.scans / "run-2/vol_00002.nii").exists())
        for _ in range(2):
            self.assertEqual(cleaner.cleanup(pipeline, self.root, None, True), 0)
        self.assertFalse(self.scans.exists())
        self.assertEqual(json.loads(self.current.read_bytes()),
                         dict(json.loads(before), scratch_cleaned=True))
        self.assertTrue((self.work / "inputs.json").is_file())
        self.assertEqual((self.work / "glm.log").read_text(), "diagnostics")
        for scans in protected:
            self.assertTrue((scans / "run-2/svol_00001.nii").is_file())

    def test_single_subject_and_busy_lock(self):
        other = self.attempt("sub-B")
        if os.name == "posix":
            with pipeline.locked(self.current.parent):
                self.assertEqual(cleaner.cleanup(pipeline, self.root, "sub-A", True), 0)
        else:
            with patch("fcntl.flock", side_effect=BlockingIOError):
                self.assertEqual(cleaner.cleanup(pipeline, self.root, "sub-A", True), 0)
        self.assertTrue(self.scans.exists())
        self.assertEqual(cleaner.cleanup(pipeline, self.root, "sub-A", True), 0)
        self.assertFalse(self.scans.exists())
        self.assertTrue(other.exists())

    def test_refuse_unverified_or_unexpected_files_before_deletion(self):
        def refused(root):
            self.assertEqual(cleaner.cleanup(pipeline, root, "sub-A", True), 1)
            self.assertTrue((self.scans / "run-2/svol_00001.nii").exists())
            self.assertNotIn("scratch_cleaned", json.loads(self.current.read_bytes()))

        refused(self.root / "different")
        marker = self.scans / ".attempt"
        marker.write_text("other attempt")
        refused(self.root)
        marker.write_text(str(self.work), encoding="utf-8")
        (self.scans / "run-2/notes.txt").touch()
        refused(self.root)
        (self.scans / "run-2/notes.txt").unlink()
        pipeline.write_json(self.work / "inputs.json", {"subject": "sub-B"})
        refused(self.root)

    @unittest.skipUnless(os.name == "posix", "POSIX scratch permissions and symlinks")
    def test_permissions_and_symlinks(self):
        self.scans.chmod(0o755)
        self.assertEqual(cleaner.cleanup(pipeline, self.root, None, True), 1)
        self.scans.chmod(0o700)
        (self.scans / "run-2/svol_00002.nii").symlink_to(self.work / "glm.log")
        self.assertEqual(cleaner.cleanup(pipeline, self.root, None, True), 1)
        self.assertTrue((self.work / "glm.log").is_file())
        self.assertTrue((self.scans / "run-2/svol_00001.nii").is_file())

    def test_execute_requires_explicit_scope(self):
        for args in (["--execute"], ["--subject", "../B", "--execute"],
                     ["--all-failed", "--execute", "--dry-run"]):
            with patch.object(sys, "argv", ["cleanup", "dAT-seen", *args]), \
                    patch("sys.stderr"), self.assertRaises(SystemExit) as exit_code:
                cleaner.main()
            self.assertEqual(exit_code.exception.code, 2)


if __name__ == "__main__":
    unittest.main()
