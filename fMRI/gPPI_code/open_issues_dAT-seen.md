# dAT-seen gPPI: open issues

Review date: 1 December 2026. Scope: `gPPI_code/dAT-seen` (task-VG, runs 1–8), evaluated against `gPPI_code/AT-seen-go` and `gPPI_code/AT-seen-no-go` as the reference implementation (commit `dd1698a`).

How this was checked: every script and FSF template in `dAT-seen` was read and diffed against its `AT-seen-go` counterpart. One import was executed locally (issue 1). Nothing was run on the cluster and no derivatives were inspected, so statements about what FEAT does at run time are from the code and FSL's documented behaviour, not from observed output. No code was edited.

**Alignment pass (1 December 2026):** each item below was re-checked against the current AT pipelines. Where AT and dAT conflicted, dAT was changed to match AT (VG names, 8 runs, `gPPI_dAT-seen` namespace). Notes are under each heading. Re-run dAT from `00_reset_for_rerun.sh --with-timecourses --execute` before 01–11; old `fslFeat/gPPI/` trees are not the current model.

Summary (original): the dAT-seen pipeline still has the pre-fix job handling that was removed from the AT pipelines, two defects that stop the 3rd level from producing usable cluster maps, and a 1st-level model that is structurally different from the AT model.

## A. Defects that block the pipeline or can give wrong results

### 1. The 3rd-level preflight cannot import its helper, so step 10 submits nothing

`inspect_2nd_level_for_3rd.py` looks for the `glm` folder one level too high. It was not updated when the code moved into `dAT-seen/`.

`dAT-seen/inspect_2nd_level_for_3rd.py`, lines 34–40:

```python
_REPO_ROOT = Path(__file__).resolve().parent.parent
_GLM_DIR = str(_REPO_ROOT / "glm")
...
from report_3rd_level_submission import subjects_from_fsf
```

- `parent.parent` is `gPPI_code/`, and `gPPI_code/glm` does not exist. The AT version uses `parents[2]`.
- `10_run_PPI_3rd_level.sh` (line 42) and `inspect_2nd_level_for_3rd.sh` (line 50) put only `dAT-seen` on `PYTHONPATH`; the AT version of step 10 also adds `${CODE_PATH}/glm`.
- Confirmed: with `PYTHONPATH` set as the scripts set it, the dAT script fails with `ModuleNotFoundError: No module named 'report_3rd_level_submission'`, while the AT-seen-go script loads.
- Effect: in step 10 the `validate-fsf` call fails for every analysis, each is recorded as `preflight_strict_failed`, and no 3rd-level job is submitted. It only works if `glm` happens to be on `PYTHONPATH` in the calling shell.

**Resolution:** Real. `inspect_2nd_level_for_3rd.py` now uses `parents[2]` (fMRI root → `glm/`). Step 10 `PYTHONPATH` includes `${CODE_PATH}/glm`. `inspect_2nd_level_for_3rd.sh` still only prepends `dAT-seen`, matching AT; the Python file adds `glm` itself.

### 2. The 3rd-level template has post-stats switched off

`dAT-seen/fsf_templates/NXX_ses-V2_task-VG_analysis-3rdGLM_ANALYSISXX-MNI152NLin2009cAsym_desc-copeXX.fsf`, line 164:

```tcl
set fmri(poststats_yn) 0
```

- With this flag at 0, FEAT estimates the group model but does not threshold it, so no `thresh_zstat1.nii.gz` or cluster table is written.
- The preregistered cluster inference (z ≥ 3.1, cluster p < 0.05) is therefore not produced for dAT-seen.
- `gPPI_conjunction_analysis/gppi_conjunction.py` needs `cope1.feat/thresh_zstat1.nii.gz` (or `cluster_mask_zstat1.nii.gz`); it will print `SKIP` for dAT-seen and the three-condition conjunction cannot be formed.
- The AT template was changed to `poststats_yn 1` in commit `7047acf`; the dAT template was not.
- The BF step (12) is unaffected, since it only needs `tstat1`, `dof` and `mask`.

**Resolution:** Real. The 3rd-level template now matches AT: `poststats_yn 1`, cluster thresholding on.

### 3. FEAT failures are recorded as `FEAT_OK` at all three levels

The job templates read the exit status of `tee`, not of `feat`.

`dAT-seen/slurm_templates/PPI_1st_lvl.sh`, lines 53–54 (same pattern at line 60 of `PPI_2nd_lvl.sh` and line 97 of `PPI_3rd_lvl.sh`):

```bash
feat "${FSF_FILE}" 2>&1 | tee -a "${FEAT_LOG}"
exit_feat=$?
```

- A crashed FEAT is written to the marker as `status=FEAT_OK` and the Slurm job exits 0.
- The AT templates use `exit_feat=${PIPESTATUS[0]}`. The dAT timecourse template already does this correctly.

**Resolution:** Real. `PPI_1st_lvl.sh`, `PPI_2nd_lvl.sh`, and `PPI_3rd_lvl.sh` now use `exit_feat=${PIPESTATUS[0]}`.

### 4. Runs without seen faces or without seen objects are not excluded

The psychological EV is a single regressor coded face +1 / object −1 (or the reverse). Nothing checks that both categories actually occurred in the run.

- **`01_create_ev_files.sh` (lines 71–89):** concatenates the left/right files with `cat`, so the upstream `0 0 0` placeholder rows are kept. The AT version drops them with `awk '$3+0 != 0'`.
- **`03_make_fsf_files.sh`:** has no equivalent of the AT `ev_has_events` guard, so an FSF is written for every run.
- **One category missing:** the EV has one sign only. The interaction uses "centre" zeroing (`interactionsd3.1 1`), which then places zero at half the peak instead of at baseline. The PPI regressor becomes largely a negative copy of the seed regressor, and what it estimates is category-versus-baseline, not preferred-versus-non-preferred.
- **Both categories missing:** EV 1 and both PPI EVs are all zero. The run yields a flat cope 3 / cope 4, which then enters the fixed-effects 2nd level.
- **`09_make_fsf_files_3rdlevel.sh`:** does not have the AT `ZERO_OR_FLAT_INNER_COPE1` check, so a subject with a flat 2nd-level cope is still built into the group FSF. (Step 10's strict inspection would catch it, but see issue 1.)

To size the problem, count runs per subject where `*_probedSeenFace{Left,Right}_EV.txt` or `*_probedSeenObject{Left,Right}_EV.txt` contain only the placeholder row.

**Resolution:** Real. 01 concatenates with `awk '$3+0 != 0'` and `require_ev`. 03 skips a run unless both `probedSeenFace.txt` and `probedSeenObject.txt` have real events. 09 excludes `ZERO_OR_FLAT_INNER_COPE1`. The one-vs-two psych-EV bias is gone after issues 6–8 (two category EVs, same as AT).

### 5. Old outputs can survive a re-run and be pooled

- Commit `97b18ae` added the dummy-volume trim to step 02 and the row-count check to step 03. Any 1st-level `.feat` produced before that used a seed shifted by 3 volumes (4.5 s) against the data. I cannot see the cluster, so I cannot tell whether such outputs exist.
- There is no `00_reset_for_rerun.sh` in `dAT-seen`. The header of `02_make_timecourse_files.sh` asks the user to delete markers and timecourse files by hand.
- Steps 02, 04, 07 and 10 skip whenever a marker file exists, so without manual deletion nothing is recomputed.
- FEAT does not overwrite an existing output directory, so deleting markers alone is not enough either.
- `07_run_PPI_2nd_level_VG.sh` pools any `.feat` on disk with a clean `report.html` and identity reg. It lacks the two AT checks: that a current step-03 FSF exists for the run, and that `stats/cope1–4.nii.gz` exist. A run that step 03 now rejects (seed row mismatch) is still pooled if an old `.feat` is present.

**Resolution:** Real. Added `00_reset_for_rerun.sh` (namespaced `gPPI_dAT-seen` plus legacy `fslFeat/gPPI/`, `bf/{FFA,LOC}`, `gppi/2nd_lvl`). 07 requires a current 03 FSF, identity reg, report.html, and cope1–4. Failed markers are retried (issue 11). `--with-timecourses` only deletes this pipeline’s VG txt files (dAT is the only VG writer).

## B. Model differences from the AT pipelines (1st level and group)

These are design choices rather than coding errors, but they mean dAT-seen is not the same analysis as AT-seen-go / AT-seen-no-go, which matters for the conjunction and for the "gPPI (McLaren et al., 2012)" wording in the preregistration.

### 6. The model is a contrast-coded PPI, not a generalized PPI

| | dAT-seen | AT-seen-go / no-go |
| -- | -- | -- |
| Psychological EVs | one, face − object (`prefer_Face.txt` / `prefer_Object.txt`) | two, one per category |
| PPI EVs per seed | one | two, one per category |
| Contrast sent to group | the PPI EV itself (cope 3 or 4) | PPI preferred − PPI non-preferred (cope 4) |

- **Unmodelled main effect:** the average evoked response to seen faces and seen objects has no regressor. It goes to the residual and to whatever correlates with it, including the seed regressors.
- **Unmodelled common PPI:** connectivity change common to both seen categories is also absent from the model. With unequal numbers of seen faces and objects in a run, this biases the difference term. Separating the two is the point of the generalized form.
- **Scale:** the dAT cope estimates half of the AT contrast for the same underlying effect, because the regressor is the difference of the two AT PPI regressors. Z-statistics are comparable; the cope values in the EVC ROI tables are not.

**Resolution:** Real; treated as a defect relative to AT. 1st-level is now two psych EVs (`probedSeenFace`, `probedSeenObject`) + one seed + two PPI EVs; group contrast is cope 4 `ppi_pref_gt_nonpref` for both seeds. Conjunction and README updated.

### 7. Both seeds are in every model, and the two models are the same model

- Each dAT model contains `FFA_ts`, `LOC_ts` and a PPI term for each. The reported FFA effect is therefore the part not shared with LOC, and vice versa. The AT models contain one seed each.
- `prefer_Object.txt` is `prefer_Face.txt` with the signs flipped, so `PPI_LOC` is `PPI_FFA` with EV 1 and both PPI EVs negated. The only other difference between the two templates is the filter flag in issue 8.
- Consequence: every run is fitted twice for no gain. Cope 4 of `PPI_LOC` is the negative of cope 4 of `PPI_FFA`, up to the filter difference.

**Resolution:** Real. Each analysis now contains only its own seed (`PPI_FFA` → FFA_ts; `PPI_LOC` → LOC_ts), matching AT.

### 8. Seed regressors are not consistently high-pass filtered

`set fmri(tempfilt_ynN)` for the two seed EVs:

| Template | `FFA_ts` (EV 2) | `LOC_ts` (EV 4) |
| -- | -- | -- |
| `PPI_FFA` | 0 | 1 |
| `PPI_LOC` | 0 | 0 |
| AT (single seed) | 1 | 1 |

The seed is extracted from unfiltered fMRIPrep BOLD while FEAT filters the data at 128 s, so the AT setting (filter the seed) is the consistent one. In dAT the seed of interest is unfiltered in both models.

**Resolution:** Real. The single seed EV is EV 3 with `tempfilt_yn3 1` in both templates.

### 9. Trial types missing from the nuisance set

- `probedUnseenFace{Left,Right}` is not modelled, although `probedUnseenObject{Left,Right}` is. The standard VG GLM template (`glm/fsf_templates/1st_level/`) models both.
- `probedCorrectrejectNone{Left,Right}` is not modelled. This matches the AT pipelines, which also leave correct rejections of blanks as implicit baseline, but differs from the standard VG GLM.

**Resolution:** Unseen-face omission was real; those L/R files are now nuisance EVs. Leaving `probedCorrectrejectNone` unmodelled is **not** a bug: AT does the same for blank correct rejections.

### 10. The group model tests the positive tail only

The dAT 3rd-level template has one contrast (`ncon_real 1`, group mean). The AT template has two (group mean and group mean negative), and the README describes both tails for AT. Decreases in coupling are not tested for dAT-seen.

**Resolution:** Real. 3rd-level template now has `ncon_real 2` (group mean and group mean negative), `featwatcher_yn 0`, matching AT.

## C. Robustness and bookkeeping gaps relative to AT

### 11. Failed jobs are never retried

`dAT-seen` has no `gppi_job_markers.sh`. Steps 02 (line 95), 04 (line 92), 07 and 10 test only `[ -f "$run_marker" ]`. A marker ending in `SBATCH_FAILED`, `PREFLIGHT_FAILED`, `TIMECOURSE_FAILED` or `FEAT_FAILED` blocks resubmission until it is deleted by hand.

**Resolution:** Real. Added `gppi_job_markers.sh`; 02, 04, 07, and 10 skip only OK / in-flight markers and retry failures.

### 12. `03_make_fsf_files.sh` writes FSFs it should skip

- If the BOLD file is missing, `fslhd` fails and the FSF is written with an empty `npts`.
- If the seed timecourse is missing, the FSF is still written; only a row-count mismatch removes it (lines 90–99).
- No check that the template exists, no summary of written / skipped files, and no `module load FSL` although it calls `fslhd`.
- These FSFs are caught later by the job preflight, but each one costs a submitted job and leaves a `PREFLIGHT_FAILED` marker (see issue 11).

**Resolution:** Real. 03 now skips missing BOLD, missing seed ts, empty psych EVs, `fslhd` failure, and seed-row mismatch; checks the template; loads FSL; prints written/skipped counts.

### 13. FSF paths ignore `BIDS_ROOT`

- The templates hard-code `/mnt/beegfs/XNAT/COGITATE/fMRI/phase_2/processed/bids`. The AT steps 03, 06 and 09 rewrite this to `${BIDS_ROOT}`; the dAT steps do not.
- In `06_make_fsf_files_2ndlevel.sh` the substitution is a no-op: `LEGACY_FSLFEAT_ROOT` (line 17) is defined as the same string as `FSLFEAT_ROOT`.
- Effect: with any other `BIDS_ROOT` (demo mode, another cluster), FEAT reads and writes at the hard-coded path while steps 05, 07, 08 and 09 look under `${BIDS_ROOT}`.
- `regstandard` is hard-coded to two different FSL installations (`/hpc/shared/EasyBuild/.../6.0.2...` at levels 1–2, `/cluster/apps/FSL/fsl-6.0.7.18/...` at level 3) and is not rewritten from `$FSLDIR` as in AT. It is switched on (`regstandard_yn 1`) at levels 2 and 3.

**Resolution:** Real. 03, 06, and 09 rewrite `TEMPLATE_BIDS_ROOT` → `$BIDS_ROOT` and `fmri(regstandard)` from `$FSLDIR`. 2nd-level templates keep 8-run `feat_files` / `evg1–8` so the patcher can drop runs but cannot invent missing `evg` keys.

### 14. `01_create_ev_files.sh` does not stop on missing inputs

A missing upstream L/R file makes `cat` print an error, but the script continues and writes a partial or empty `probedSeen*.txt` and `prefer_*.txt`. The AT version exits through `require_ev`.

**Resolution:** Real. 01 now uses `require_ev` and no longer writes `prefer_*` files.

### 15. The 2nd-level run-inclusion report loses its content on re-invocation

`07_run_PPI_2nd_level_VG.sh`:

- The report is truncated at every start (lines 43–48).
- For subjects whose marker already exists it writes an empty section (`included_run_ids=`, `n_included=0`), so after a second invocation the record of which runs were pooled is gone. AT rebuilds the section from the marker.
- The status lines use `echo "...\t..."` (lines 199 and 209), which writes a literal backslash-t in bash. AT uses `printf`.

**Resolution:** Real. 07 now rebuilds skipped-marker sections from the `.run` file and uses `printf` for tabs.

### 16. Exclusion reasons can be wrong in the reports

- `09_make_fsf_files_3rdlevel.sh` (lines 139–152): when the `.gfeat` exists but fails a check, the loop falls through to the `.feat` name and appends "missing 2nd-level dir (.feat)". AT stops at the first existing parent.
- `report_3rd_level_inclusion.py`: `excluded_map[code]` is overwritten by each later row, so the reported reason is the last one, which is the misleading `.feat` line above. AT keeps the first.
- The same script checks the `prefer_*` EV only with `is_file()`; it has no equivalent of the AT `ev_has_events` test.

**Resolution:** Real. 09 returns at the first existing parent (with `ZERO_OR_FLAT_INNER_COPE1`). The report keeps the first exclusion reason and uses `ev_has_events` on `probedSeenFace.txt` / `probedSeenObject.txt`.

### 17. `05_create_identity_reg_for_2nd_lvl.sh` trusts the marker

If the marker exists the run is skipped without checking that `reg/` is still there. After a `.feat` is deleted and re-created, the marker says done, the reg is missing, and step 07 drops the run as "missing identity reg". AT re-runs the spot check.

**Resolution:** Real. 05 now re-creates identity reg when the marker is present but `spot_check_identity_reg` fails.

### 18. Two scripts write the same EVC tables in different formats

- `11_average_gppi_in_evc.sh` is still the old bash implementation; `run_average_gppi_in_evc.sh` (the one the README lists) is the Python one. In AT, step 11 is a thin wrapper around the Python script.
- Both write `derivatives/gppi/gppi_dAT-seen_evc_roi_means_{cope,zstat}_SYNCHRONY_min_seen.csv`.
- Headers differ (`FFA_gppi;LOC_gppi` versus `FFA_cope;LOC_cope` / `FFA_zstat;LOC_zstat`), and so does the lookup order (`.feat` then `.gfeat` versus `.gfeat` then `.feat`).

**Resolution:** Real. `11_average_gppi_in_evc.sh` is now a wrapper around `run_average_gppi_in_evc.sh` (Python; `.gfeat` then `.feat`; FFA_cope/LOC_cope headers). Both seeds use cope 4.

### 19. Output locations are not namespaced by condition

| Output | dAT-seen | AT-seen-go |
| -- | -- | -- |
| FEAT | `fslFeat/gPPI/` | `fslFeat/gPPI_AT-seen-go/` |
| BF maps and tables | `derivatives/bf/{FFA,LOC}`, CSVs in `derivatives/bf/` | `derivatives/bf/AT-seen-go/` |
| Copied 2nd-level maps | `derivatives/gppi/2nd_lvl/` | `derivatives/gppi/AT-seen-go/2nd_lvl/` |

Nothing collides today, because the AT outputs moved into their own folders, but the dAT outputs sit at the root that contains them.

**Resolution:** Real. Outputs are now `fslFeat/gPPI_dAT-seen/`, `derivatives/bf/dAT-seen/`, `derivatives/gppi/dAT-seen/2nd_lvl/`. Conjunction looks under `gPPI_dAT-seen/group` and `desc-cope4.gfeat` for both seeds. `00_reset_for_rerun.sh` also deletes the old un-namespaced trees.

### 20. Cosmetic leftovers

- 2nd-level templates: `set fmri(evtitle1) "FaceSeenGo"` and `set fmri(ncon_orig) 21` (with `ncon_real 1`).
- 3rd-level template: `set fmri(featwatcher_yn) 1`, which tries to open a GUI on a compute node.
- `10_run_PPI_3rd_level.sh` and `report_3rd_level_inclusion.py`: messages refer to step "08" where step 09 is meant.
- `01_create_ev_files.sh`: the commented test line `#SUBJECTS=(SC108)` would not work as written, because this script's list carries the `sub-` prefix.
- README §6a lists step-03 output as `dAT-seen/fsf_files/1st_level/*.fsf`; the script writes `dAT-seen/fsf_files/{sub_code}/`.

**Resolution:** Real. 2nd-level `evtitle1` is `dAT-seen`, `ncon_orig 1`. 3rd-level `featwatcher_yn 0`. 10/report now say 08 for identity-reg and 09 for FSF make (same as AT). 01 test comment is `#SUBJECTS=(sub-SC108)`. README §6a matches the scripts.

## Checked and consistent

- **Dummy volumes:** the timecourse job trims 3 volumes and step 03 verifies `npts − 3` rows, as in AT. The AT job template additionally takes a lock and writes through a temporary file, because go and no-go share their timecourse files; dAT-seen is the only writer of the `task-VG` files, so it does not need the lock.
- **Interaction settings:** every `interactionsN.M` key that FEAT needs is present; zeroing is centre for the psychological EV and mean for the seed, as in AT.
- **Cope mapping (after alignment):** `gppi_3rd_level.{sh,py}`, steps 08, 09 and 12, the EVC scripts and the conjunction script all use `PPI_FFA` → cope 4 and `PPI_LOC` → cope 4 (`ppi_pref_gt_nonpref`).
- **2nd level:** fixed effects over up to 8 runs, all four lower-level copes carried forward; run selection reuses `glm/patch_second_level_fsf.py` as in AT. 2nd-level templates keep `feat_files`/`evg` for runs 1–8 (the patcher strips extras but does not insert missing `evg` keys).
- **Shared resources:** dAT timecourses carry `task-VG` in the file name, so they do not collide with the AT `task-Replay` files, and the AT reset scripts do not touch them.
- **Subject selection:** `SYNCHRONY_min_seen == TRUE` at every step, same as AT.
