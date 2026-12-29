"""Synthetic PPPI masks for the participant coverage report."""
from contextlib import redirect_stdout
from io import StringIO
import json
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np

if __package__:
    from . import report_gppi_coverage as coverage
else:
    import report_gppi_coverage as coverage


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value), encoding="utf-8")


def save_mask(path, mask):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(mask, dtype=np.uint8), np.eye(4)), path)


class Coverage(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.bids = Path(tmp.name)
        self.root = self.bids / "derivatives/spm_gppi"
        self.out = self.bids / "qc"

    def fit(self, analysis, subject, masks, *, status="complete", excluded=None):
        folder = self.root / analysis / subject
        work = folder / "attempt-current"
        images = {}
        for seed, mask in masks.items():
            save_mask(work / "glm" / f"PPI_{seed}_gPPI_300" / "mask.nii", mask)
            export = work / seed / "face_minus_object_con.nii.gz"
            save_mask(export, mask)
            images[seed] = str(export)
        write_json(work / "inputs.json", dict(subject=subject, analysis=analysis, runs=[{"number": 1}]))
        write_json(folder / "current.json", dict(
            status=status, work=str(work), images=images, excluded=excluded or {}))

    def invoke(self, *args):
        with redirect_stdout(StringIO()) as stdout:
            code = coverage.main(["--bids-root", str(self.bids), "--out-dir", str(self.out), *args])
        return code, stdout.getvalue()

    def table(self, name):
        with (self.out / f"{name}.tsv").open(encoding="utf-8") as fh:
            return list(csv_rows(fh))

    def test_preflight_blocks_old_masks_from_coverage(self):
        analysis = "AT-seen-no-go"
        preflight = self.root / analysis / "preflight"
        for sub in ("sub-A", "sub-B", "sub-C", "sub-D"):
            mask = np.array([1, int(sub != "sub-A")]).reshape(2, 1, 1)
            self.fit(analysis, sub, {"FFA": mask, "LOC": mask})
        write_json(preflight / "sub-A.json", dict(subject="sub-A", analysis=analysis, runs=[{"number": 1}]))
        write_json(preflight / "sub-B.json", dict(subject="sub-B", runs=[]))
        write_json(preflight / "sub-C.json", dict(subject="sub-C", runs=[{"number": 1}], seeds={}))
        write_json(preflight / "sub-D.json", dict(subject="sub-D", analysis=analysis, runs=[{"number": 3}]))

        code, _ = self.invoke("--analysis", analysis)
        self.assertEqual(code, 1)
        for row in self.table("summary"):
            self.assertEqual((row["assessed"], row["excluded"], row["errors"]), ("1", "2", "1"))
            self.assertEqual(row["union_voxels"], "1")
        rows = self.table("participants")
        self.assertEqual([r["status"] for r in rows if r["subject"] == "sub-B"], ["excluded"] * 2)
        self.assertEqual([r["reason"] for r in rows if r["subject"] == "sub-C"], ["No usable seeds"] * 2)
        self.assertEqual([r["status"] for r in rows if r["subject"] == "sub-D"], ["error"] * 2)

    def test_percent_union_and_unique_loss(self):
        # 4-voxel volume. Union = 3 voxels. Intersection = 1 voxel.
        # A covers all 3 union voxels. B misses voxel 2 only. C misses voxel 3 only.
        full = np.array([1, 1, 1, 0], dtype=np.uint8).reshape(4, 1, 1)
        miss_b = np.array([1, 0, 1, 0], dtype=np.uint8).reshape(4, 1, 1)
        miss_c = np.array([1, 1, 0, 0], dtype=np.uint8).reshape(4, 1, 1)
        for subject, ffa in (("sub-A", full), ("sub-B", miss_b), ("sub-C", miss_c)):
            self.fit("dAT-seen", subject, {"FFA": ffa, "LOC": full})
        code, text = self.invoke("--analysis", "dAT-seen")
        self.assertEqual(code, 0)
        self.assertIn("sub-B", text)
        rows = [r for r in self.table("participants") if r["seed"] == "FFA" and r["status"] == "assessed"]
        by_sub = {r["subject"]: r for r in rows}
        self.assertEqual(by_sub["sub-A"]["mask_voxels"], "3")
        self.assertEqual(by_sub["sub-A"]["percent_union"], "100.0000")
        self.assertEqual(by_sub["sub-A"]["unique_loss"], "0")
        self.assertEqual(by_sub["sub-B"]["mask_voxels"], "2")
        self.assertEqual(by_sub["sub-B"]["percent_union"], "66.6667")
        self.assertEqual(by_sub["sub-B"]["unique_loss"], "1")
        self.assertEqual(by_sub["sub-C"]["unique_loss"], "1")
        self.assertEqual(by_sub["sub-B"]["percent_intersection"], "100.0000")
        summary = self.table("summary")[0]
        self.assertEqual(summary["union_voxels"], "3")
        self.assertEqual(summary["intersection_voxels"], "1")
        loc = [r for r in self.table("participants") if r["seed"] == "LOC"]
        self.assertTrue(all(r["percent_union"] == "100.0000" for r in loc))

    def test_exclusions_and_errors_stay_visible(self):
        mask = np.ones((2, 1, 1), dtype=np.uint8)
        self.fit("AT-seen-go", "sub-A", {"FFA": mask, "LOC": mask})
        self.fit("AT-seen-go", "sub-B", {"FFA": mask}, excluded={"LOC": "empty seed overlap"})
        write_json(self.root / "AT-seen-go/preflight/sub-C.json",
                   dict(subject="sub-C", runs=[], excluded={"1": "missing events"}))
        folder = self.root / "AT-seen-go/sub-D"
        work = folder / "attempt-current"
        write_json(work / "inputs.json", dict(subject="sub-D", runs=[{"number": 1}]))
        write_json(folder / "current.json", dict(status="complete", work=str(work),
                                                images={"FFA": "x", "LOC": "y"}))
        code, _ = self.invoke("--analysis", "AT-seen-go")
        self.assertEqual(code, 1)
        rows = self.table("participants")
        status = {(r["subject"], r["seed"]): r["status"] for r in rows}
        self.assertEqual(status[("sub-A", "FFA")], "assessed")
        self.assertEqual(status[("sub-B", "LOC")], "excluded")
        self.assertEqual(status[("sub-C", "FFA")], "excluded")
        self.assertEqual(status[("sub-D", "FFA")], "error")
        self.assertIn("PPPI mask", next(r["reason"] for r in rows if r["subject"] == "sub-D"))


def csv_rows(fh):
    import csv
    return csv.DictReader(fh, delimiter="\t")


if __name__ == "__main__":
    unittest.main()
