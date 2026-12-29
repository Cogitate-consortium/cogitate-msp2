"""Synthetic checks for SPM/PPPI EVC averaging. No participant data required."""
import csv
import json
from pathlib import Path
import tempfile
import unittest

import nibabel as nib
import numpy as np

import average_gppi_in_evc as evc


def save(path, array, affine=None):
    path.parent.mkdir(parents=True, exist_ok=True)
    nib.save(nib.Nifti1Image(np.asarray(array, dtype=np.float32),
                             np.eye(4) if affine is None else affine), path)


def write_fit(root, code, *, ffa, loc, status="complete", seeds=("FFA", "LOC")):
    work = root / "derivatives/spm_gppi/dAT-seen" / f"sub-{code}" / "attempt"
    images = {}
    for seed, values in (("FFA", ffa), ("LOC", loc)):
        if seed not in seeds:
            continue
        model = work / "glm" / f"PPI_{seed}_gPPI_300"
        contrast = model / "con.nii"
        save(contrast, values)
        export = work / seed / "face_minus_object_con.nii.gz"
        save(export, np.nan_to_num(values))
        (work / seed / "qc.json").write_text(
            json.dumps({"face_object": {"file": str(contrast)}}), encoding="utf-8")
        images[seed] = str(export)
    current = work.parent / "current.json"
    current.write_text(json.dumps({
        "status": status, "work": str(work), "images": images,
        "excluded": {seed: "missing seed" for seed in ("FFA", "LOC") if seed not in seeds},
    }), encoding="utf-8")


class Average(unittest.TestCase):
    def test_preflight_overrides_completed_fit(self):
        with tempfile.TemporaryDirectory() as tmp:
            bids = Path(tmp)
            folder = bids / "derivatives/spm_gppi/dAT-seen"
            masks = bids / "derivatives/evc_rois"
            volume = np.ones((2, 2, 2))
            write_fit(bids, "SC191", ffa=volume, loc=volume)
            save(masks / "sub-SC191/sub-SC191_evc_300_V1V2.nii.gz", volume)
            preflight = folder / "preflight/sub-SC191.json"
            preflight.parent.mkdir()
            record = dict(subject="sub-SC191", runs=[{"number": 2}], seeds={"FFA": {}, "LOC": {}})
            inputs = folder / "sub-SC191/attempt/inputs.json"
            inputs.write_text(json.dumps(dict(record, scan_root="/dev/shm/old")), encoding="utf-8")

            def result(**changes):
                preflight.write_text(json.dumps(dict(record, **changes)), encoding="utf-8")
                return evc.process_subject("SC191", analysis_root=folder, evc_root=masks)

            self.assertEqual(result().status, "ok")
            self.assertIn("Stale fit", result(runs=[{"number": 3}]).reason)
            row = result(runs=[])
            self.assertEqual((row.status, row.reason), ("excluded", "No usable runs"))
            self.assertEqual((row.ffa_mean, row.loc_mean), ("", ""))
            inputs.unlink()
            self.assertEqual(result().status, "excluded")

    def test_preferred_signs_and_exclusions(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            bids = root / "bids"
            csv_path = root / "subjects.csv"
            csv_path.write_text(
                "sub_code;SYNCHRONY_min_seen\n"
                "SC001;TRUE\nSC002;TRUE\nSC003;TRUE\nSC004;FALSE\n",
                encoding="utf-8")

            ffa = np.full((3, 3, 3), np.nan)
            loc = np.full((3, 3, 3), np.nan)
            mask = np.zeros((3, 3, 3))
            mask[1, 1, 1] = 1
            mask[1, 1, 2] = 1
            ffa[1, 1, 1] = 2
            ffa[1, 1, 2] = 4
            loc[1, 1, 1] = -1
            loc[1, 1, 2] = -5
            write_fit(bids, "SC001", ffa=ffa, loc=loc)
            save(bids / "derivatives/evc_rois/sub-SC001/sub-SC001_evc_300_V1V2.nii.gz", mask)

            write_fit(bids, "SC002", ffa=ffa, loc=loc, seeds=("FFA",))
            save(bids / "derivatives/evc_rois/sub-SC002/sub-SC002_evc_300_V1V2.nii.gz", mask)

            write_fit(bids, "SC003", ffa=ffa, loc=loc)
            shifted = np.eye(4)
            shifted[0, 3] = 4
            save(bids / "derivatives/evc_rois/sub-SC003/sub-SC003_evc_300_V1V2.nii.gz",
                 mask, affine=shifted)

            out = root / "out"
            import sys
            from unittest.mock import patch
            argv = ["average_gppi_in_evc.py", "--analysis", "dAT-seen",
                    "--bids-root", str(bids), "--subject-csv", str(csv_path),
                    "--out-dir", str(out)]
            with patch.object(sys, "argv", argv):
                self.assertEqual(evc.main(), 0)

            table = out / "gppi_dAT-seen_evc_roi_means_con_SYNCHRONY_min_seen.csv"
            with table.open(encoding="utf-8", newline="") as fh:
                rows = list(csv.DictReader(fh, delimiter=";"))
            self.assertEqual(len(rows), 1)
            self.assertEqual(rows[0]["sub_code"], "SC001")
            self.assertEqual(float(rows[0]["FFA_con"]), 3.0)
            self.assertEqual(float(rows[0]["LOC_con"]), 3.0)

            report = (out / "gppi_dAT-seen_evc_averaging_inclusion_report.txt").read_text(
                encoding="utf-8")
            self.assertIn("sub-SC001\tFFA_con=3\tLOC_con=3\tFFA_voxels=2\tLOC_voxels=2", report)
            self.assertIn("sub-SC002\tneed both seed contrasts", report)
            self.assertIn("sub-SC003\tFFA contrast grid differs from EVC mask", report)
            self.assertNotIn("SC004", report)


if __name__ == "__main__":
    unittest.main()
