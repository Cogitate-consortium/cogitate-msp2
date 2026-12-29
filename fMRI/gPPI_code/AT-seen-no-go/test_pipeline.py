"""Synthetic AT-seen-no-go tests. No participant data, SPM, sbatch or MATLAB required."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest
from unittest.mock import MagicMock, patch

import nibabel as nib
import numpy as np

import dat_inputs as data
import dat_scratch as scratch
from dat_group import estimate, export_seed, group_test
import pipeline


def save(path, array):
    path.parent.mkdir(parents=True, exist_ok=True)
    img = nib.Nifti1Image(np.asarray(array, dtype=np.float32), np.eye(4))
    if img.ndim == 4:
        img.header.set_zooms((1, 1, 1, 1.5))
    nib.save(img, path)


class Inputs(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        env = patch.dict(os.environ, GPPI_SCRATCH_ROOT="work", GPPI_KEEP_SCRATCH="0")
        env.start()
        self.addCleanup(env.stop)
        self.csv = self.root / "subjects.csv"
        self.csv.write_text("sub_code;SYNCHRONY_min_seen\nSC001;TRUE\nSC002;FALSE\n")
        deriv = self.root / "derivatives"
        ev = deriv / "regressoreventfiles"
        config = patch.multiple(data, DERIV=deriv, EVENT_ROOT=ev)
        config.start()
        self.addCleanup(config.stop)
        self.sub = "sub-SC001"
        self.prefix = "sub-SC001_ses-V2_task-Replay_run-2"
        self.ev = ev / self.sub / "ses-V2"
        self.conf = self.ev / "confound_event_files" / (self.prefix + "_confounds.txt")
        self.conf.parent.mkdir(parents=True)
        np.savetxt(self.conf, np.ones((40, 26)))
        bold = deriv / "fmriprep" / self.sub / "ses-V2" / "func"
        save(bold / f"{self.prefix}_space-{data.SPACE}_desc-preproc_bold.nii.gz",
             np.ones((4, 4, 4, 43)))
        masks = deriv / "gppi_seeds" / self.sub
        self.masks = {}
        for seed, label in data.SEEDS.items():
            self.masks[seed] = masks / f"{self.sub}_rel_irrel_bh_{label}_n_voxels_300_space-{data.SPACE}.nii.gz"
            mask = np.ones((4, 4, 4))
            mask[1, 2, 3] = 0
            save(self.masks[seed], mask[..., None] if seed == "FFA" else mask)
        self.face_left = "6 0.25 1\n12 0.25 1\n18 0.25 1\n"
        self.object_left = "6 0.25 1\n12 0.25 1\n18 0.25 1\n24 0.25 1\n"
        for name in data.TASKS:
            if name == data.FACE:
                self.event(name).write_text(self.face_left)
            elif name == data.OBJECT:
                self.event(name).write_text(self.object_left)
            else:
                self.event(name).write_text("0 0 0\n")
            self.event(name, "Right").write_text("0 0 0\n")
        self.event(data.FACE, "Right").write_text("1.5 0.25 1\n")

    def event(self, name, side="Left"):
        return self.ev / f"{self.prefix}_{name}{side}_EV.txt"

    def test_sparse_pooling_and_alignment(self):
        self.assertEqual(data.subjects(self.csv), [self.sub])
        self.assertEqual((data.FACE, data.OBJECT, data.ANALYSIS, data.BOLD_TASK),
                         ("CorrectrejectFace", "CorrectrejectObject", "AT-seen-no-go", "Replay"))
        record = data.participant(self.sub)
        self.assertEqual(len(record["runs"]), 1)
        run = record["runs"][0]
        self.assertEqual((run["number"], run["scans"]), (2, 40))
        self.assertEqual(data.MIN_TRIALS, 4)
        self.assertEqual(run["events"][data.FACE]["onset"], [1.5, 6, 12, 18])
        self.assertEqual(record["counts"]["2"][data.OBJECT], 4)
        self.assertEqual(len(record["counts"]["2"]), 9)
        self.assertEqual(record["counts"]["2"]["HitFace"], 0)
        self.assertEqual(record["counts"]["2"]["FalsealarmNone"], 0)
        self.assertEqual(set(record["seeds"]), {"FFA", "LOC"})
        self.assertEqual(json.loads(json.dumps(record)), record)
        src = (data.HERE / "dat_check_fit.m").read_text(encoding="utf-8")
        self.assertIn("qc.face_condition", src)
        self.assertIn("qc.object_condition", src)
        self.assertNotRegex(src, r"(?m)^\s*qc\.face\s*=\s*face\s*;")
        self.assertNotIn("strcmp(task,qc.face)", src)
        before = pipeline.signature(record)
        self.event(data.TASKS[-1]).write_text("2 0.25 1\n")
        self.assertNotEqual(before, pipeline.signature(data.participant(self.sub)))

    def test_seed_dimensions_and_grid(self):
        record = data.participant(self.sub)
        self.assertEqual(record["seeds"]["FFA"]["voxels"], 63)
        self.assertEqual(record["seeds"]["LOC"]["voxels"], 63)
        for shape in [(4, 4, 4, 2), (4, 4, 4, 1, 1)]:
            save(self.masks["FFA"], np.ones(shape))
            record = data.participant(self.sub)
            self.assertIn("single-volume", record["seed_errors"]["FFA"])
            self.assertEqual(set(record["seeds"]), {"LOC"})
        save(self.masks["FFA"], np.ones((4, 4, 5, 1)))
        shifted = np.eye(4)
        shifted[0, 3] = 2
        nib.save(nib.Nifti1Image(np.ones((4, 4, 4, 1)), shifted), self.masks["LOC"])
        record = data.participant(self.sub)
        for seed in data.SEEDS:
            self.assertIn("Seed grid mismatch", record["seed_errors"][seed])

    def test_invalid_inputs(self):
        np.savetxt(self.conf, np.ones((40, 28)))
        self.assertIn("26 finite", data.participant(self.sub)["excluded"]["2"])
        np.savetxt(self.conf, np.ones((37, 26)))
        self.assertIn("40 x 26", data.participant(self.sub)["excluded"]["2"])
        self.event(data.OBJECT).write_text("6 0.25 1\n12 0.25 1\n18 0.25 1\n")
        self.assertIn("at least 4", data.participant(self.sub)["excluded"]["2"])
        self.event(data.OBJECT).write_text("0 0 0\n")
        self.assertIn("at least 4", data.participant(self.sub)["excluded"]["2"])
        self.event("FalsealarmNone").unlink()
        self.assertIn("FalsealarmNoneLeft", data.participant(self.sub)["excluded"]["2"])
        self.csv.write_text("sub_code;SYNCHRONY_min_seen\nSC001;TRUE\nSC001;TRUE\n")
        with self.assertRaisesRegex(ValueError, "duplicate"):
            data.subjects(self.csv)

    def test_export_and_resume(self):
        record = data.participant(self.sub)
        work = self.root / self.sub / "attempt"
        images = {}
        for seed in record["seeds"]:
            path = work / seed / "contrast.nii"
            save(path, np.ones((4, 4, 4)))
            pipeline.write_json(path.parent / "qc.json", {
                "runs": 2, "face_condition": data.FACE, "object_condition": data.OBJECT,
                "face_object": {"file": str(path)},
                "face": {"file": str(path)}, "object": {"file": str(path)},
            })
            images[seed] = str(export_seed(work, seed, record))
            comp = path.parent / "object_minus_face_exp2_con.nii.gz"
            self.assertEqual(comp.exists(), seed == "LOC")
            if seed == "LOC":
                np.testing.assert_array_equal(nib.load(comp).get_fdata(), -1)
        with patch.object(pipeline, "OUTPUT", self.root):
            pipeline.write_json(work.parent / "current.json", {
                "signature": pipeline.signature(record), "status": "complete",
                "images": images, "excluded": {},
            })
            self.assertTrue(pipeline.completed(record))
            Path(images["FFA"]).unlink()
            self.assertFalse(pipeline.completed(record))

    def test_seed_exclusion_and_failed_attempt(self):
        originals = {seed: path.read_bytes() for seed, path in self.masks.items()}

        def fake_stage(work, stage):
            if stage == "glm":
                (work / "glm").mkdir()
                (work / "glm/SPM.mat").touch()
                return
            source = nib.load(self.masks[stage])
            staged = nib.load(work / stage / "seed.nii")
            self.assertEqual(staged.shape, source.shape[:3])
            np.testing.assert_array_equal(staged.affine, source.affine)
            np.testing.assert_array_equal(staged.get_fdata(), source.get_fdata().reshape(source.shape[:3]))
            if stage == "FFA":
                pipeline.write_json(work / stage / "qc.json", {"runs": 2, "exclusion": "no overlap"})
            else:
                path = work / stage / "contrast.nii"
                save(path, np.ones((4, 4, 4)))
                pipeline.write_json(path.parent / "qc.json", {
                    "runs": 2, "face_object": {"file": str(path)},
                })

        with patch.object(pipeline, "OUTPUT", self.root), patch.dict(sys.modules, fcntl=MagicMock()), \
                patch.object(pipeline, "subjects", return_value=[self.sub]), \
                patch.object(pipeline, "matlab", side_effect=fake_stage) as matlab:
            pipeline.run_subject(self.sub, False)
            pipeline.run_subject(self.sub, False)
            self.assertEqual([call.args[1] for call in matlab.call_args_list], ["glm", "FFA", "LOC"])
            for seed, path in self.masks.items():
                self.assertEqual(path.read_bytes(), originals[seed])
            inputs, exclusions = pipeline.collect()
            self.assertFalse(inputs["FFA"])
            self.assertEqual(len(inputs["LOC"]), 1)
            self.assertEqual(exclusions[self.sub]["FFA"], "no overlap")
            matlab.side_effect = RuntimeError("aborted")
            with self.assertRaisesRegex(RuntimeError, "aborted"):
                pipeline.run_subject(self.sub, True)
            with self.assertRaisesRegex(RuntimeError, "failed"):
                pipeline.collect()

    def fake_fit(self, work, stage):
        manifest = json.loads((work / "inputs.json").read_text())
        scans = Path(manifest.get("scan_root", work))
        if stage == "glm":
            (work / "glm").mkdir()
            for name in ("SPM.mat", "mask.nii", "ResMS.nii", "beta_0001.nii"):
                (work / "glm" / name).write_bytes(b"model")
            (work / "glm.log").write_text("Done    'Model estimation'\n")
            for run in manifest["runs"]:
                for volume in scratch.volumes(scans, run):
                    save(volume, np.ones((4, 4, 4)))
            return
        self.assertTrue((scans / "run-2/svol_00040.nii").is_file())
        (work / stage / "requested.mat").write_bytes(b"settings")
        (work / f"{stage}.log").write_text(stage)
        model = work / "glm" / f"PPI_{stage}_gPPI_300"
        model.mkdir()
        path = model / "con.nii"
        save(path, np.ones((4, 4, 4)))
        pipeline.write_json(work / stage / "qc.json", {"runs": 2, "face_object": {"file": str(path)}})

    def test_resume_legacy_pilot(self):
        record = data.participant(self.sub)
        directory = self.root / self.sub
        work = directory / "attempt-pilot"
        pipeline.write_json(work / "inputs.json", record)
        self.fake_fit(work, "glm")
        (work / "FFA").mkdir()
        self.fake_fit(work, "FFA")
        current = directory / "current.json"
        pipeline.write_json(current, dict(status="failed", signature="old", work=str(work), tools=pipeline.tools()))
        with patch.object(pipeline, "OUTPUT", self.root), patch.dict(sys.modules, fcntl=MagicMock()), \
                patch.object(pipeline, "matlab", side_effect=self.fake_fit) as matlab:
            with patch.object(sys, "argv", ["pipeline.py", "local", "subjects", "--subject", "SC001",
                                            "--resume-glm", "--dry-run"]), \
                    patch.object(pipeline, "subjects", return_value=[self.sub]):
                pipeline.main()
            matlab.assert_not_called()
            self.assertFalse(list(work.glob("previous-pppi-*")))
            pipeline.run_subject(self.sub, False, resume_glm=True)
            self.assertEqual([c.args[1] for c in matlab.call_args_list], ["FFA", "LOC"])
            self.assertEqual(pipeline.completed(record)["work"], str(work))
        self.assertTrue((work / "run-2/svol_00001.nii").is_file())
        archive, = work.glob("previous-pppi-*")
        for name in ("FFA.log", "FFA/requested.mat", "glm/PPI_FFA_gPPI_300/con.nii", "current.json"):
            self.assertTrue((archive / name).is_file())

    def test_scratch_failure_resume_and_cleanup(self):
        def fail_loc(work, stage):
            if stage == "LOC":
                raise RuntimeError("PPPI failure")
            self.fake_fit(work, stage)

        current = self.root / self.sub / "current.json"
        with patch.object(pipeline, "OUTPUT", self.root), patch.dict(sys.modules, fcntl=MagicMock()), \
                patch.dict(os.environ, GPPI_SCRATCH_ROOT="", SLURM_TMPDIR=str(self.root),
                           GPPI_SCRATCH_RESERVE_GIB="0"), \
                patch.object(scratch, "private_base", return_value=self.root.resolve()) as base, \
                patch.object(pipeline, "matlab", side_effect=fail_loc) as matlab:
            with self.assertRaisesRegex(RuntimeError, "PPPI failure"):
                pipeline.run_subject(self.sub, False)
            base.assert_called_once_with(str(self.root))
            failed = json.loads(current.read_text())
            self.assertTrue(failed["glm_ready"])
            scans, work = Path(failed["scan_root"]), Path(failed["work"])
            self.assertNotEqual(scans, work)
            self.assertTrue((scans / "run-2/svol_00040.nii").is_file())
            self.assertFalse(list(self.root.glob("claim-*")))
            with patch.object(pipeline, "glm_signature", return_value="stale"):
                with self.assertRaisesRegex(RuntimeError, "GLM changed"):
                    pipeline.run_subject(self.sub, False, resume_glm=True)
            self.event(data.FACE).write_text("5 0.25 1\n12 0.25 1\n18 0.25 1\n")
            with self.assertRaisesRegex(RuntimeError, "inputs changed"):
                pipeline.run_subject(self.sub, False, resume_glm=True)
            self.event(data.FACE).write_text(self.face_left)
            volume = scans / "run-2/svol_00002.nii"
            volume.unlink()
            with self.assertRaisesRegex(RuntimeError, "Missing or truncated"):
                pipeline.run_subject(self.sub, False, resume_glm=True)
            save(volume, np.ones((4, 4, 4)))
            self.assertEqual(json.loads(current.read_text()), failed)
            matlab.side_effect = self.fake_fit
            pipeline.run_subject(self.sub, False, resume_glm=True)
            self.assertEqual([c.args[1] for c in matlab.call_args_list], ["glm", "FFA", "LOC", "FFA", "LOC"])
            self.assertFalse(scans.exists())
            self.assertTrue(pipeline.completed(data.participant(self.sub))["scratch_cleaned"])
            for name in ("glm/SPM.mat", "glm/beta_0001.nii", "glm/PPI_LOC_gPPI_300/con.nii",
                         "FFA/face_minus_object_con.nii.gz", "LOC/qc.json", "inputs.json", "glm.log"):
                self.assertTrue((work / name).is_file())

    def test_scratch_space_and_retention(self):
        with patch.object(pipeline, "OUTPUT", self.root), patch.dict(sys.modules, fcntl=MagicMock()), \
                patch.dict(os.environ, GPPI_SCRATCH_ROOT=str(self.root),
                           GPPI_KEEP_SCRATCH="1", GPPI_SCRATCH_RESERVE_GIB="0"), \
                patch.object(scratch, "private_base", return_value=self.root.resolve()), \
                patch.object(pipeline, "matlab", side_effect=self.fake_fit) as matlab:
            with patch.object(shutil, "disk_usage", return_value=MagicMock(free=1)):
                with self.assertRaisesRegex(RuntimeError, "Insufficient scratch"):
                    pipeline.run_subject(self.sub, False)
                matlab.assert_not_called()
            pipeline.run_subject(self.sub, False)
            state = pipeline.completed(data.participant(self.sub))
            self.assertFalse(state["scratch_cleaned"])
            scans = Path(state["scan_root"])
            (scans / ".attempt").write_text("another attempt")
            with self.assertRaisesRegex(RuntimeError, "unrelated scratch"):
                scratch.cleanup(scans, Path(state["work"]), data.participant(self.sub)["runs"])
            self.assertTrue((scans / "run-2/svol_00001.nii").is_file())

    def test_scratch_reservations(self):
        # Simulate a different worker holding a reservation while our gate is locked.
        (self.root / "claim-other").write_text("80")
        locks = MagicMock(LOCK_EX=1, LOCK_NB=2)
        def flock(file, operation):
            if operation == 3:
                raise BlockingIOError
        locks.flock.side_effect = flock
        with patch.dict(sys.modules, fcntl=locks), patch.object(shutil, "disk_usage", return_value=MagicMock(free=100)):
            with self.assertRaisesRegex(RuntimeError, "Insufficient scratch"):
                with scratch.reserve(self.root, 15, 10):
                    self.fail("overcommitted scratch")
            with scratch.reserve(self.root, 10, 10):
                pass

    def test_launch_dry_runs_match(self):
        bash = (r"C:\Program Files\Git\bin\bash.exe" if os.name == "nt"
                else shutil.which("bash"))
        env = dict(os.environ, BIDS_ROOT=str(self.root), SUBJECT_CSV=str(self.csv),
                   PYTHON_BIN=sys.executable, REGRESSOR_EVENT_ROOT=str(data.EVENT_ROOT))
        results = []
        for entry in (data.HERE, data.HERE.parent / "no_slurm/AT-seen-no-go"):
            results.append(subprocess.check_output(
                [bash, "run_gppi.sh", "subjects", "--dry-run", "--subject", "SC001"],
                cwd=entry, env=env, text=True))
        self.assertEqual(results[0], results[1])
        self.assertIn("runs: [2]", results[0])
        self.assertFalse((data.DERIV / "spm_gppi").exists())

    def test_matlab_check_fit(self):
        if os.environ.get("GPPI_TEST_MATLAB") != "1":
            self.skipTest("Set GPPI_TEST_MATLAB=1 to run dat_check_fit in MATLAB")
        matlab = shutil.which("matlab")
        if not matlab:
            self.skipTest("MATLAB not installed")
        subprocess.check_call([matlab, "-batch", "test_dat_check_fit"], cwd=data.HERE)

    def test_dispatch(self):
        with patch.object(pipeline, "OUTPUT", self.root), patch("subprocess.run") as run:
            pipeline.launch("slurm", "subjects", [self.sub], False)
            self.assertEqual(run.call_args.args[0][0], "sbatch")
            self.assertEqual(run.call_args.args[0][1], "--job-name=" + data.ANALYSIS + "-" + self.sub)
            self.assertEqual(run.call_args.args[0][-1], self.sub)
            with patch.dict(os.environ, GPPI_NJOBS="2"):
                pipeline.launch("local", "subjects", [self.sub], False)
            self.assertEqual(run.call_args.args[0][:6], ["xargs", "-0", "-n", "1", "-P", "2"])
            self.assertEqual(run.call_args.kwargs["input"], b"sub-SC001\0")
            for mode in ("local", "slurm"):
                pipeline.launch(mode, "subjects", [self.sub], False, resume_glm=True)
                self.assertIn("--resume-glm", run.call_args.args[0])


class Group(unittest.TestCase):
    def test_permutations_and_sign(self):
        rng = np.random.default_rng(17)
        with tempfile.TemporaryDirectory() as tmp:
            dest = Path(tmp) / "maps"
            inputs = []
            for i in range(8):
                path = Path(tmp) / f"sub-{i}" / "LOC" / "face_minus_object_con.nii.gz"
                x = np.zeros((10, 10, 10))
                x[2:8, 2:8, 2:8] = rng.normal(size=(6, 6, 6))
                x[4:6, 4:6, 4:6] += 5
                model = path.parents[1] / "glm/PPI_LOC_gPPI_300"
                mask = np.zeros_like(x, dtype=bool)
                mask[2:8, 2:8, 2:8] = True
                mask[4, 4, 5] = i != 0
                x[2, 2, 2] = i - 3.5  # Valid zero mean, not background.
                x[~mask] = np.nan
                save(model / "mask.nii", mask)
                save(model / "con_0003.nii", x)
                pipeline.write_json(path.parent / "qc.json", {
                    "face_object": {"file": str(model / "con_0003.nii")}})
                save(path, np.nan_to_num(x))
                inputs.append((f"sub-{i}", path))
            with self.assertRaisesRegex(ValueError, "duplicate"):
                group_test(inputs + inputs[:1], dest, "LOC")
            with self.assertRaisesRegex(ValueError, "Wrong seed"):
                group_test(inputs, dest, "FFA")
            group_test(inputs, dest, "LOC", n_perm=32)
            t = nib.load(dest / "face_minus_object_t.nii.gz").get_fdata()
            self.assertGreater(t[4, 4, 4], 0)
            self.assertEqual(t[4, 4, 5], 0)
            common = nib.load(dest / "group_mask.nii.gz").get_fdata()
            counts = nib.load(dest / "coverage_count.nii.gz").get_fdata()
            self.assertEqual(counts[4, 4, 5], 7)
            self.assertEqual(common[2, 2, 2], 1)
            np.testing.assert_array_equal(common, counts == 8)
            summary = json.loads((dest / "coverage_summary.json").read_text())
            self.assertEqual((summary["group_mask_voxels"], summary["union_voxels"]), (215, 216))
            self.assertEqual(summary["mask_method"], "msp1_nilearn_default")
            # Match MSP1's call: original contrasts and no explicit mask.
            import pandas as pd
            from nilearn.glm.second_level import non_parametric_inference
            raw = [json.loads((path.parent / "qc.json").read_text())["face_object"]["file"]
                   for _, path in inputs]
            msp1 = non_parametric_inference(
                raw, design_matrix=pd.DataFrame([1] * len(raw), columns=["intercept"]),
                n_perm=32, two_sided_test=True, n_jobs=1, threshold=0.001, random_state=0)
            np.testing.assert_allclose(t, msp1["t"].get_fdata())
            np.testing.assert_allclose(nib.load(dest / "logp_max_size.nii.gz").get_fdata(),
                                       msp1["logp_max_size"].get_fdata())
            np.testing.assert_allclose(nib.load(dest / "object_minus_face_exp2_t.nii.gz").get_fdata(), -t)
            p = nib.load(dest / "logp_max_size.nii.gz").get_fdata()
            masked = nib.load(dest / "face_minus_object_t_cluster_fwe05.nii.gz").get_fdata()
            np.testing.assert_allclose(masked, np.where(p > -np.log10(.05), t, 0))
            save(inputs[0][1], np.zeros_like(t))
            with self.assertRaisesRegex(ValueError, "Empty"):
                estimate(inputs[0][1])


if __name__ == "__main__":
    unittest.main()
