# dAT-seen gPPI: open issues

Second review: 1 December 2026, against commit `f96700f`. Scope: `gPPI_code/dAT-seen` (task-VG, runs 1–8) and the repo-level scripts that act on its outputs. Reference: `gPPI_code/AT-seen-go` and `gPPI_code/AT-seen-no-go`, taken as correct.

How this was checked:

- Every file in `dAT-seen` was diffed against its `AT-seen-go` counterpart.
- The 1st-level templates were regenerated in memory from `write_1st_level_gppi_fsf.py` and compared with the files on disk.
- `inspect_2nd_level_for_3rd.py` was imported with `PYTHONPATH` set as the scripts set it.
- The two delete helpers were run in dry-run mode on a throwaway directory tree (issue 1 below).
- Nothing was run on the cluster and no derivatives were inspected. No code was edited.

## Status of the first review

All 20 issues from the first review are resolved in `f96700f` and have been removed from this file. The basis for that:

- **Scripts:** steps 00–13, the helpers and the Slurm templates now differ from `AT-seen-go` only in task name (`task-VG`), run count (8), EV names and output namespace (`gPPI_dAT-seen`, `dAT-seen`). The one other difference is intended: the timecourse job writes its files directly, without the lock and temporary file that AT needs because go and no-go share timecourses.
- **1st-level templates:** identical to the generator output. The generator differs from the AT one only in names and in the nuisance list.
- **Higher-level templates:** the 3rd-level template is the AT one with a different output path. The 2nd-level templates are the AT ones with 8 inputs instead of 4.
- **Preflight import:** `inspect_2nd_level_for_3rd.py` now loads.

The old markers and FSFs have the same names as the new ones, so the new model only runs after a reset. The README gives the command: `bash 00_reset_for_rerun.sh --with-timecourses --execute`.

## New open issues in dAT

No new issue was found in the model or in the numbered steps. The four issues below sit around the pipeline: clean-up tools, a report, documentation and leftovers. None of them changes the result of a clean run. They are ordered by how much trouble they can cause.

### 1. The repo-level delete helpers do not know the `gPPI_dAT-seen` folder

The FEAT output folder was renamed from `fslFeat/gPPI/` to `fslFeat/gPPI_dAT-seen/`, but the two clean-up scripts at the repo root were not updated. The old key still points at the dAT code folder, and there is no key for the new name.

`delete_fslfeat_derivatives.py`, lines 60–64 (the same gap is in `JOB_SUBDIRS_BY_ANALYSIS_LEVEL`, lines 86–99, and `EXTRA_DERIV_DIRS_BY_ANALYSIS_LEVEL`, line 165):

```python
CODE_SUBDIR_BY_FSLFEAT_ANALYSIS: dict[str, str] = {
    "activation": "activation",
    "gPPI": "gPPI_code/dAT-seen",
    "gPPI_AT-seen-go": "gPPI_code/AT-seen-go",
    "gPPI_AT-seen-no-go": "gPPI_code/AT-seen-no-go",
```

`delete_identity_reg.py` has the same gap in `IDENTITY_REG_ANALYSES` (lines 55–61) and in `feat_matches_identity_analysis` (line 190).

Observed in dry-run:

| Command | What happens |
| -- | -- |
| `delete_fslfeat_derivatives.py --analysis gPPI_dAT-seen` | FEAT folders are removed, then `WARN: no job_files mapping ... (skipping job_files)`. The job markers stay. |
| `delete_fslfeat_derivatives.py --analysis gPPI`, after the reset | Error: unknown analysis name. |
| The same, while the old `fslFeat/gPPI/` still exists, with `--level 1st` or `all` | Removes the old FEAT folders, and also the current `dAT-seen/job_files/run_PPI_1st_level` and `make_timecourse_files` markers, and the whole `derivatives/gppi_timecourse/` folder. |
| `delete_identity_reg.py --analysis gPPI_dAT-seen` | Rejected: "do not use identity reg in this repo". |
| `delete_identity_reg.py --analysis all` | Runs, but leaves dAT-seen out without saying so. |

- **First row:** this is the command named in the header of `08_create_identity_reg_for_3rd_lvl.sh` (line 15). The markers left behind end in `status=FEAT_OK`, and steps 04, 07 and 10 skip on that status without looking for the output. The deleted outputs are therefore not recomputed until the markers are removed by hand or by `00_reset_for_rerun.sh`.
- **Third row:** `derivatives/gppi_timecourse/` also holds the AT Replay timecourses, so this would force step 02 to be re-run in both AT pipelines.
- **Until this is fixed:** `00_reset_for_rerun.sh` is the only safe way to clear dAT-seen outputs.
- **What closes it:** add `gPPI_dAT-seen` to the three tables in `delete_fslfeat_derivatives.py` and the two lists in `delete_identity_reg.py`, mirroring the AT entries, and remove the `gPPI` key along with its `gppi_timecourse` entry.

**Resolution:** Real. `gPPI_dAT-seen` is now in `CODE_SUBDIR_BY_FSLFEAT_ANALYSIS`, `JOB_SUBDIRS_BY_ANALYSIS_LEVEL`, `IDENTITY_REG_ANALYSES`, and `feat_matches_identity_analysis`. The old `gPPI` key and the `gppi_timecourse` extra-derivative entry are gone, so `--analysis gPPI_dAT-seen` clears FEAT plus this pipeline's job markers, and `--analysis all` no longer wipes shared Replay/VG timecourses. If a leftover `fslFeat/gPPI/` folder is still on disk, `--analysis gPPI` can still delete those FEAT trees (discovered by folder name) but does not map to dAT job files. Use `00_reset_for_rerun.sh` for leftover prefer EVs and old BF CSVs.

### 2. `generate_final_report.py` recommends re-running step 01 for a valid exclusion

`generate_final_report.py`, lines 241–245:

```python
                (
                    r"\[event EV\]|prefer_Face|prefer_Object",
                    "gPPI_code/dAT-seen/01_create_ev_files.sh",
                    "Regenerate gPPI event files, then rerun downstream steps.",
                ),
```

- `report_3rd_level_inclusion.py` (line 398) now writes `[event EV] no real events in probedSeenFace.txt` for a run that has no seen faces. That line matches `\[event EV\]`, so the final report tells the user to re-run step 01.
- A run without seen faces or without seen objects is excluded by design. Re-running step 01 changes nothing.
- `prefer_Face` and `prefer_Object` no longer exist; those two alternatives are dead text.

**Resolution:** Real. `infer_rerun_step` now matches `[event EV] no real events` first and points at step 03 with "do not re-run 01". Missing `probedSeenFace`/`probedSeenObject` concatenates still recommend 01. Other missing `[event EV]` lines point at logfile extraction. `prefer_Face` / `prefer_Object` are gone from the rules.

### 3. `gPPI_run.md` still describes the old model

`gPPI_code/gPPI_analyses_description/gPPI_run.md` was not updated. It is git-ignored (`.gitignore`, line 6), so this affects the local copy only.

| Lines | Says | Now |
| -- | -- | -- |
| 15–16, 90–91, 126, 136–140 | `PPI_FFA` uses cope 3, `PPI_LOC` uses cope 4 | both use cope 4 (`ppi_pref_gt_nonpref`) |
| 52–55, 82 | step 01 builds `prefer_Face` / `prefer_Object` EVs | step 01 builds `probedSeenFace.txt` / `probedSeenObject.txt` |
| 106–124 | 15 EVs, both seeds in each model, contrasts `LOC_ts`, `FFA_ts`, `ppi_FFA`, `ppi_LOC` | 17 EVs, one seed per model, contrasts `seed`, `ppi_probedSeenFace`, `ppi_probedSeenObject`, `ppi_pref_gt_nonpref` |
| 64 | unseen objects are nuisance EVs | unseen faces are too |

The README (§6a) is up to date.

**Resolution:** Real for the local copy. `gPPI_run.md` now matches the AT-aligned model (two psych EVs, one seed, two PPI EVs, 17 EVs, cope 4 both seeds, unseen faces as nuisance, namespaced `gPPI_dAT-seen` / `bf/dAT-seen` paths). The file remains git-ignored.

### 4. `00_reset_for_rerun.sh` leaves two kinds of old files

- **Old BF tables:** the previous step 13 wrote `{FFA,LOC}_*_roi_summary.csv` directly into `derivatives/bf/`. The reset removes the old map folders `bf/FFA` and `bf/LOC` but not these tables. They come from the old model and sit next to the new `bf/dAT-seen/` folder.
- **Old EV files:** `*_prefer_Face.txt` and `*_prefer_Object.txt` stay in `derivatives/regressoreventfiles/sub-*/ses-V2/`. Nothing reads them any more.

Neither affects the pipeline. The risk is that someone picks up an old table.

**Resolution:** Real as leftover cleanup, not as a modelling bug. `00_reset_for_rerun.sh` now also deletes `derivatives/bf/{FFA,LOC}_*_roi_summary.csv` (maxdepth 1, so AT tables under `bf/AT-seen-*` are untouched) and `*_prefer_Face.txt` / `*_prefer_Object.txt` under `regressoreventfiles`.

## To watch on the first run

These are not code defects. They are behaviours inherited from AT whose effect on dAT-seen depends on the data, which I cannot see.

- **Runs dropped by the both-categories rule:** a run enters the model only if it has at least one seen face and one seen object. How many runs this removes in dAT-seen is unknown until step 03 runs. Check its `SKIP` lines and `job_files/run_PPI_2nd_level/included_runs_report.txt`.
- **Step 01 stops at the first missing input:** if any selected subject lacks the upstream left/right files for one of the 8 runs, `01_create_ev_files.sh` exits there. Subjects later in the list are then left with the files from the previous version of step 01, or with none. Step 03 tolerates a missing run (it skips on missing BOLD), so confirm that step 01 reaches the last subject.

**Note:** left as watch items, not code defects. The both-categories skip is the same design as AT. Stopping at the first missing `require_ev` input is also how AT step 01 behaves; changing that would diverge from the reference pipeline.

## Checked and consistent

- **Model:** one model per seed with `probedSeenFace`, `probedSeenObject`, the seed timecourse (high-pass filtered), the two PPI terms and 12 nuisance EVs. Cope 4 is preferred minus non-preferred, with the sign reversed for LOC. Same structure and settings as AT.
- **Trial coverage:** checked against the upstream EV writer (`logfiles_and_checks/exp2_fMRI_logfile_extraction_and_checks.py`). Every probed and unprobed VG trial type is modelled except correct rejections of blanks, which AT also leaves as baseline. Apart from that, it is the same set as the standard VG GLM template.
- **Dummy volumes:** the timecourse job trims 3 volumes and step 03 verifies `npts − 3` rows, as in AT.
- **Cope mapping:** `gppi_3rd_level.{sh,py}`, steps 08, 09 and 12, the EVC scripts and the conjunction script all use cope 4 for both seeds.
- **2nd level:** fixed effects over up to 8 runs, all four lower-level copes carried forward. The templates list 8 inputs and `glm/patch_second_level_fsf.py` strips the ones not included.
- **3rd level:** post-stats on, two one-sided contrasts, so `thresh_zstat1` exists for the conjunction.
- **Paths:** steps 03, 06 and 09 rewrite the template BIDS root to `BIDS_ROOT` and take `regstandard` from `FSLDIR`.
- **Job handling:** failed markers are retried in steps 02, 04, 07 and 10; the job templates record the exit status of `feat`, not of `tee`.
- **Output locations:** `fslFeat/gPPI_dAT-seen/`, `derivatives/bf/dAT-seen/`, `derivatives/gppi/dAT-seen/2nd_lvl/`. The conjunction script reads `gPPI_dAT-seen/group` and `desc-cope4`.
- **Shared resources:** dAT-seen is the only writer of `task-VG` timecourses; the AT reset scripts do not touch them, and the dAT reset does not touch the Replay ones.
- **Subject selection:** `SYNCHRONY_min_seen == TRUE` at every step, same as AT.
