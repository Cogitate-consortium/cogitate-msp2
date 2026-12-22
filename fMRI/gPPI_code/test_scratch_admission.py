"""Synthetic scratch contention, retries, and Wish monitor integration."""
from contextlib import redirect_stdout
import io
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "dAT-seen"))
import pipeline
from gPPI_code import monitor, pppi_scratch as policy


class Admission(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name).resolve()
        self.base = self.root / "scratch"
        self.base.mkdir()
        self.sub = "sub-SC001"
        self.work = self.root / self.sub / "attempt-test"
        self.work.mkdir(parents=True)
        self.marker = self.work.parent / "admission.json"
        self.record = dict(subject=self.sub, runs=[dict(scans=4)], seeds={"FFA": {}})
        pipeline.write_json(self.root / "preflight" / f"{self.sub}.json", self.record)
        self.start(patch.dict(os.environ, GPPI_SCRATCH_ROOT=str(self.root),
                              GPPI_SCRATCH_RESERVE_GIB="0", GPPI_RAM_RESERVE_GIB="0",
                              GPPI_SCRATCH_WAIT_SECONDS="0"))
        if os.name != "posix":
            self.locks = MagicMock(LOCK_EX=1, LOCK_NB=2)
            self.start(patch.dict(sys.modules, fcntl=self.locks))
        self.disk = self.start(patch.object(shutil, "disk_usage", return_value=MagicMock(free=100)))
        self.sleep = self.start(patch.object(policy.time, "sleep"))

    def start(self, mock):
        self.addCleanup(mock.stop)
        return mock.start()

    def snapshot(self):
        text = io.StringIO()
        with redirect_stdout(text):
            monitor.report(self.root, [self.sub])
        return text.getvalue()

    def test_concurrent_glm_credits_only_persistent_blocks(self):
        # Old calculation: 80 + 15 + 10 > 100. Only 60 of the 80 remain.
        self.disk.return_value.free = 100 * 512
        scans = self.base / "sub-SC002-active"
        claim = self.base / f"claim-{scans.name}"
        with claim.open("wb") as active:
            active.write(str(80 * 512).encode())
            active.flush()
            run = scans / "run-1"
            run.mkdir(parents=True)
            for name in ("svol_00001.nii", "vol_00002.nii", "raw.nii"):
                (run / name).touch()
            if os.name == "posix":
                import fcntl
                fcntl.flock(active, fcntl.LOCK_EX)
            else:
                def flock(file, operation):
                    if operation == 3:
                        raise BlockingIOError
                self.locks.flock.side_effect = flock
            real_stat = Path.lstat

            def allocated(path):
                info = real_stat(path)
                return MagicMock(st_blocks=20, st_mode=info.st_mode, st_nlink=info.st_nlink)

            with patch.object(Path, "lstat", allocated), patch.object(policy, "check_ram") as ram:
                with policy.reserve(self.base, 15 * 512, 10 * 512):
                    ram.assert_called_once_with(self.base, 75 * 512)
                with self.assertRaises(policy.InsufficientScratch):
                    with policy.reserve(self.base, 31 * 512, 10 * 512):
                        self.fail("credited transient files or ignored active claim")
        self.assertEqual(list(self.base.glob("claim-*")), [claim])

    def test_wait_rechecks_both_limits_and_releases_gate(self):
        self.disk.return_value.free = 5
        os.environ["GPPI_SCRATCH_WAIT_SECONDS"] = "120"
        self.start(patch.object(policy, "SHM", self.root))
        memory = self.start(patch.object(policy, "available_memory", return_value=5))

        def release(delay):
            self.assertEqual(delay, 30)
            self.assertIn("Waiting: 1", self.snapshot())
            self.assertFalse(list(self.base.glob("sub-*")))
            if os.name == "posix":
                import fcntl
                with (self.base / "admission.lock").open("a") as gate:
                    fcntl.flock(gate, fcntl.LOCK_EX | fcntl.LOCK_NB)
            if self.disk.return_value.free == 5:
                self.disk.return_value.free = 100
            else:
                memory.return_value = 100

        self.sleep.side_effect = release
        with policy.reserve(self.base, 10, 10, work=self.work) as scans:
            self.assertTrue(scans.is_dir())
            self.assertTrue((self.base / f"claim-{scans.name}").is_file())
            self.assertFalse(self.marker.exists())
        self.assertEqual(self.sleep.call_count, 2)
        self.assertFalse(list(self.base.glob("claim-*")))

    def test_timeout_preserves_current_and_records_failure(self):
        old = self.work.parent / "current.json"
        pipeline.write_json(old, {"status": "failed", "error": "previous attempt"})
        original = old.read_bytes()
        self.disk.return_value.free = 1
        os.environ["GPPI_SCRATCH_WAIT_SECONDS"] = "35"
        self.start(patch.object(policy.time, "monotonic", side_effect=[0, 0, 30, 35]))
        self.start(patch.object(pipeline, "OUTPUT", self.root))
        self.start(patch.object(pipeline, "participant", return_value=self.record))
        self.start(patch("dat_scratch.private_base", return_value=self.base))
        self.start(patch("dat_scratch.peak_bytes", return_value=10))
        matlab = self.start(patch.object(pipeline, "matlab"))
        with self.assertRaisesRegex(policy.InsufficientScratch, "timed out after 35s"):
            pipeline.run_subject(self.sub, False)
        matlab.assert_not_called()
        self.assertEqual([c.args[0] for c in self.sleep.call_args_list], [30, 5])
        self.assertEqual(old.read_bytes(), original)
        self.assertIn("admission failed:", self.snapshot())
        self.assertFalse(list(self.base.glob("claim-*")))
        self.assertFalse(list(self.base.glob("sub-*")))

    def test_invalid_config_does_not_wait(self):
        os.environ["GPPI_SCRATCH_WAIT_SECONDS"] = "-1"
        with self.assertRaisesRegex(ValueError, "nonnegative"):
            with policy.reserve(self.base, 10, 10):
                self.fail("invalid timeout accepted")
        self.sleep.assert_not_called()

    def test_monitor_launchers(self):
        bash = r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt" else shutil.which("bash")
        csv = self.root / "cohort.csv"
        csv.write_text("sub_code;SYNCHRONY_min_seen\nSC001;TRUE\nSC002;FALSE\n")
        env = dict(os.environ, BIDS_ROOT=str(self.root), SUBJECT_CSV=str(csv), PYTHON_BIN=sys.executable)
        for analysis in ("dAT-seen", "AT-seen-go", "AT-seen-no-go"):
            out = self.root / "derivatives/spm_gppi" / analysis
            pipeline.write_json(out / "preflight" / f"{self.sub}.json", self.record)
            pipeline.write_json(out / self.sub / "admission.json",
                                dict(status="waiting", updated=policy.time.time(),
                                     remaining_seconds=30, reason="scratch pressure"))
            result = subprocess.check_output([bash, "run_gppi.sh", "monitor"], env=env,
                                             cwd=HERE / "no_slurm" / analysis, text=True)
            self.assertIn(f"{analysis} | 1 eligible", result)
            self.assertIn("Waiting: 1 | Pending: 0 | Failed: 0", result)
            self.assertIn("scratch pressure", result)


if __name__ == "__main__":
    unittest.main()
