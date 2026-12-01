# AT-seen-go / AT-seen-no-go: remaining issues

Review date: 1 December 2026. Scope: `gPPI_code/AT-seen-go` and `gPPI_code/AT-seen-no-go`.

No bug was found that makes the two analyses compute different things: `AT-seen-go` and `AT-seen-no-go` are consistent mirror images of each other. This is from reading the code only; nothing was run and the files were not diffed mechanically. The `no_slurm` clones were not reviewed.

There is one confirmed leftover, and a few places where the two pipelines can diverge or interfere in practice.

## Confirmed issues

### 1. Stale label in the no-go 2nd-level templates (cosmetic)

Both no-go 2nd-level templates (`PPI_FFA` and `PPI_LOC`) still name the EV after the go analysis. It has no effect on the statistics, but it appears in the design and report of every no-go `.gfeat`.

`AT-seen-no-go/fsf_templates/sub-PXX_ses-V2_task-Replay_analysis-2ndGLM_PPI_FFA-MNI152NLin2009cAsym.fsf`, line 307 (same line in the `PPI_LOC` template):

```tcl
set fmri(evtitle1) "AT-seen-go"
```

### 2. The inclusion report checks psych EVs by existence, not content

`01_create_ev_files.sh` now drops the `0 0 0` placeholders, so a psych EV can be a 0-byte file. `03_make_fsf_files.sh` correctly skips those runs, but `report_3rd_level_inclusion.py` (both pipelines) only tests `is_file()`. A run dropped for having no events will therefore not get that reason in the report.

`AT-seen-no-go/report_3rd_level_inclusion.py`, lines 368–371 (same lines in `AT-seen-go`):

```python
    for psych_name in PSYCH_EV:
        psych_path = event_ev_file(bids_root, sub_code, run, psych_name)
        if not psych_path.is_file():
            lines.append(f"  [event EV] missing {psych_name}: {psych_path}")
```

## Where the two pipelines can diverge or interfere

### 3. Run inclusion is behaviour-dependent and differs between go and no-go

Each pipeline drops a run unless both of its psych EVs have real events.

`AT-seen-no-go/03_make_fsf_files.sh`, lines 129–136 (`AT-seen-go` does the same with `HitFace` / `HitObject`):

```bash
            if ! ev_has_events "$cr_face"; then
                skip_1st "no real CorrectrejectFace events ${cr_face}"
                continue
            fi
            if ! ev_has_events "$cr_object"; then
                skip_1st "no real CorrectrejectObject events ${cr_object}"
                continue
            fi
```

- **Different run sets:** the same subject can contribute different runs to go and to no-go, and the group N can differ between them. The conjunction then intersects maps built from different data subsets. Compare the two `job_files/run_PPI_2nd_level/included_runs_report.txt` files and the two 3rd-level `N*` directory names.
- **Block structure:** the guard assumes every Replay run contains both a face-target and an object-target block. This could not be confirmed from the code. If any run has a single target category, it is dropped from both pipelines; the `SKIP … no real …` lines from `03` will show this.

### 4. Stale 1st-level outputs survive unless you reset

`07_run_PPI_2nd_level_Replay.sh` pools whatever `.feat` directories are on disk with a clean `report.html` and four copes. It does not check that a current FSF exists. A run that `03` now skips, but that was run before the fixes, still has a `FEAT_OK` marker and a `.feat` directory, so it is pooled. The README says to reset first; this must be done in both pipelines, or one will mix old and new models.

### 5. Shared seed timecourses

Both `02_make_timecourse_files.sh` scripts write the same files under `derivatives/gppi_timecourse/` with separate markers.

- Run one after the other, this is fine: the second finds the right row count and skips.
- Submitted at the same time, one job can see the other's half-written file, delete it and re-extract, leaving a spurious `TIMECOURSE_FAILED`. Run `02` from one pipeline only, or sequentially.
- `00_reset_for_rerun.sh --with-timecourses` in either pipeline deletes the shared files and the sibling's `02` markers. The sibling's existing FSFs and FEAT outputs are left untouched.

### 6. Each model has PPI terms only for its own two conditions (design note, not a bug)

The go model treats Correctreject trials as left/right-split nuisance EVs with no interaction term, and the no-go model does the same for Hits. Both are fit to the same runs, so the seed regressor absorbs the other condition's connectivity. A single model with all four PPI terms would be the more standard gPPI and would put go and no-go on the same baseline. `CorrectrejectNone` is unmodelled in both.

## Checked and consistent

- **EV files (`01`):** identical logic, distinct output names, so no collisions.
- **1st-level model:** the generator and on-disk templates agree in both pipelines:
  - 19 EVs and `ndelete 3`.
  - Interactions are psych × seed with centre/mean zeroing.
  - Cope 4 is `ppi_pref_gt_nonpref` with the correct sign per seed (FFA face − object, LOC object − face).
- **Cope mapping:** `gppi_3rd_level`, steps `08`–`10`, `12`, the EVC scripts, the conjunction script and the README all use cope 4 for both seeds in both pipelines.
- **Paths:** no go path is left in the no-go scripts or the reverse; FEAT, BF, EVC and copied 2nd-level outputs are all condition-specific.
- **Job handling:** exit codes now use `PIPESTATUS`, and failed jobs are retried through the marker helper at every level.
