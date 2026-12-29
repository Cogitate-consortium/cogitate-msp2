"""Synthetic session-level SPM fits for the trial-count audit."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np
import pandas as pd
from scipy.io import savemat

if __package__:
    from . import inspect_gppi_stability as audit
else:
    import inspect_gppi_stability as audit


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def image(path, values):
    path.parent.mkdir(parents=True, exist_ok=True)
    data = np.asarray(values, dtype=np.float32).reshape(3, 1, 1)
    nib.save(nib.Nifti1Image(data, np.eye(4)), path)


class Stability(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bids = Path(tmp.name)
        self.root = self.bids / "derivatives/spm_gppi"
        self.out = self.bids / "qc"

    def fit(self, analysis, subject="sub-A", unstable=True):
        folder = self.root / analysis / subject
        work = folder / "attempt-current"
        face, obj, _ = audit.TARGETS[analysis]
        sessions = [(2, 1, 6), (4, 3, 5)]
        counts = {"1": {face: 0, obj: 4}}
        runs, names = [], []
        for i, (run, nf, no) in enumerate(sessions, 1):
            counts[str(run)] = {face: nf, obj: no}
            runs.append(dict(number=run, events={face: dict(onset=list(range(nf))),
                                                 obj: dict(onset=list(range(no)))}))
            names.extend([f"Sn({i}) PPI_{face}", f"Sn({i}) PPI_{obj}", f"Sn({i}) R1"])
        write_json(work / "inputs.json", dict(subject=subject, analysis=analysis, counts=counts,
                                              runs=runs, excluded={"1": "missing face", "3": "no scan"}))
        write_json(folder / "current.json", dict(status="complete", work=str(work),
                                                images={s: str(work / s / "face_minus_object_con.nii.gz")
                                                        for s in audit.SEEDS}))
        image(self.bids / "derivatives/evc_rois" / subject / f"{subject}{audit.EVC_MASK_SUFFIX}",
              [1, 0, 1])
        x = np.eye(6)
        if unstable:
            x[0, 2] = 100
        inverse = np.linalg.pinv(x)
        cov = inverse @ inverse.T
        cov[0, 3] = cov[3, 0] = .25
        weights = np.array([.5, -.5, 0, .5, -.5, 0])
        betas = [dict(fname=f"beta_{i:04d}.img") for i in range(1, 7)]
        spm = dict(xX=dict(name=np.array(names, dtype=object), Bcov=cov,
                           xKXs=dict(X=x), pKX=inverse), Vbeta=np.array(betas, dtype=object))
        for seed in audit.SEEDS:
            model = work / "glm" / f"PPI_{seed}_gPPI_300"
            image(model / "mask.img", [1, 1, 0])
            savemat(model / "SPM.mat", {"SPM": spm})
            first = 1001 if unstable else 3
            for col, value in [(0, first), (1, 1), (3, 7), (4, 3)]:
                image(model / betas[col]["fname"], [value, 1, np.nan])
            image(model / "con.img", [(first - 1 + 4) / 2, 0, np.nan])
            contrast = dict(weights=weights.tolist(), file=str(model / "con.img"),
                            variance_factor=float(weights @ cov @ weights))
            write_json(work / seed / "qc.json", dict(runs=[2, 4], columns=names,
                                                     nonestimable=[], face_object=contrast))
        return work

    def invoke(self, *args):
        with redirect_stdout(StringIO()):
            return audit.main(["--bids-root", str(self.bids), "--out-dir", str(self.out),
                               "--max-min-trials", "4", *args])

    def table(self, name):
        return pd.read_csv(self.out / f"{name}.tsv", sep="\t")

    def test_preflight_exclusions_preserve_counts_and_discard_stale_sessions(self):
        analysis = "dAT-seen"
        self.fit(analysis, "sub-A", False)
        self.fit(analysis, "sub-B")
        work = self.fit(analysis, "sub-C")
        preflight = self.root / analysis / "preflight"
        write_json(preflight / "sub-B.json", dict(
            subject="sub-B", runs=[], excluded={"2": "below cutoff"},
            counts={"2": {"probedSeenFace": 3, "probedSeenObject": 7}}))
        changed = audit.read_json(work / "inputs.json")
        changed["runs"].pop()
        write_json(preflight / "sub-C.json", changed)

        self.assertEqual(self.invoke("--analysis", analysis, "--n-jobs", "2"), 1)
        subjects = self.table("subjects")
        self.assertEqual(subjects.query("subject == 'sub-B'").status.tolist(), ["excluded"] * 2)
        stale = subjects.query("subject == 'sub-C'")
        self.assertEqual(stale.status.tolist(), ["error"] * 2)
        self.assertTrue(stale.reason.str.contains("Stale fit").all())
        runs = self.table("runs").query("subject == 'sub-B'")
        self.assertFalse(runs.retained.any())
        self.assertEqual(runs.query("run == 2").min_trials.tolist(), [3, 3])
        self.assertEqual(set(self.table("sensitivity").subject), {"sub-A"})

    def test_all_analyses_recontrast_and_thresholds(self):
        for analysis in audit.TARGETS:
            self.fit(analysis)
        self.fit("dAT-seen", "sub-B", False)
        self.fit("dAT-seen", "sub-C", False)
        self.assertEqual(self.invoke(), 0)
        subjects = self.table("subjects")
        self.assertEqual(set(subjects.analysis), set(audit.TARGETS))
        self.assertEqual(subjects.flagged.sum(), 6)
        dat = subjects.query("analysis == 'dAT-seen' and subject == 'sub-A'")
        self.assertTrue(dat.high_p99_abs.all() and dat.high_variance_factor.all())
        self.assertTrue(dat.high_abs_evc.all())
        runs = self.table("runs").query("analysis == 'AT-seen-no-go' and seed == 'FFA'")
        self.assertEqual(runs.face_trials.fillna(-1).tolist(), [0, 1, -1, 3])
        self.assertEqual(runs.object_trials.fillna(-1).tolist(), [4, 6, -1, 5])
        self.assertEqual(runs.loc[runs.retained, "run"].tolist(), [2, 4])
        self.assertAlmostEqual(runs.iloc[1].face_vif, 10001)
        sensitivity = self.table("sensitivity").query("analysis == 'AT-seen-go' and seed == 'LOC'")
        self.assertEqual(sensitivity.n_runs.tolist(), [2, 1, 1, 0])
        self.assertEqual(sensitivity.evc_mean.iloc[:2].tolist(), [-502, -4])
        self.assertAlmostEqual(sensitivity.variance_factor.iloc[0], 2501.125)
        self.assertAlmostEqual(sensitivity.variance_factor.iloc[1], 2)
        self.assertTrue(pd.isna(sensitivity.flagged.iloc[-1]))
        by_count = self.table("by_trial_count").query("analysis == 'AT-seen-go' and seed == 'LOC'")
        self.assertEqual(by_count.flagged.tolist(), [1, 0])
        sweep = self.table("thresholds").query("analysis == 'dAT-seen' and seed == 'LOC'")
        self.assertEqual(sweep.cleared.tolist(), [0, 1, 1, 0])
        self.assertEqual(sweep.flagged_lost.tolist(), [0, 0, 0, 1])
        self.assertEqual(sweep.retained.tolist(), [3, 3, 3, 0])

    def test_errors_exclusions_and_optional_evc(self):
        work = self.fit("AT-seen-go")
        image(work / "glm/PPI_FFA_gPPI_300/con.img", [0, 1, 2])
        (self.bids / "derivatives/evc_rois/sub-A/sub-A_evc_300_V1V2.nii.gz").unlink()
        write_json(self.root / "AT-seen-go/preflight/sub-B.json",
                   dict(subject="sub-B", runs=[], excluded={"1": "missing events"}))
        self.assertEqual(self.invoke("--analysis", "AT-seen-go"), 1)
        subjects = self.table("subjects")
        self.assertEqual(subjects.status.value_counts().to_dict(),
                         {"excluded": 2, "error": 1, "assessed": 1})
        self.assertIn("do not reproduce", subjects.query("status == 'error'").iloc[0].reason)
        self.assertEqual(subjects.query("status == 'assessed'").iloc[0].evc_voxels, 0)
        self.assertEqual(set(self.table("thresholds").seed), {"LOC"})
        self.assertTrue(self.table("runs").query("seed == 'FFA'").flagged.isna().all())

    def test_parallel_matches_serial(self):
        self.fit("AT-seen-go", "sub-A", True)
        self.fit("AT-seen-go", "sub-B", False)
        serial = self.bids / "serial"
        self.assertEqual(self.invoke("--analysis", "AT-seen-go", "--n-jobs", "1",
                                     "--out-dir", str(serial)), 0)
        self.assertEqual(self.invoke("--analysis", "AT-seen-go", "--n-jobs", "2"), 0)
        for name in ("subjects", "runs", "sensitivity", "thresholds", "by_trial_count"):
            left = pd.read_csv(serial / f"{name}.tsv", sep="\t")
            right = self.table(name)
            pd.testing.assert_frame_equal(left, right, check_dtype=False)


if __name__ == "__main__":
    unittest.main()
