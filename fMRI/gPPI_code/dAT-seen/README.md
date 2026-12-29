# dAT-seen gPPI: MSP1-style SPM/PPPI

This pipeline starts with Exp2 fMRIPrep derivatives and ends with separate FFA and LOC group maps. It does not use FEAT time courses or modify [the FSL pipeline](../FSL_implementation/dAT-seen/). Both launchers use the same Python and MATLAB workers, output tree and participant locks. Use one launcher at a time.

## Required inputs

Set `CODE_PATH` to the checkout's `fMRI` directory, `BIDS_ROOT` to the BIDS dataset, and optionally `SUBJECT_CSV` to override the selection file. [demo_paths.sh](../../demo_paths.sh) and [demo_paths.py](../../demo_paths.py) support `DEMO=1` after demo setup. The demo also needs the individual seed masks. Use absolute paths accessible on compute nodes.

For each `SYNCHRONY_min_seen=TRUE` participant, [preflight](dat_inputs.py) checks ses-V2, task-VG runs 1–8, using the exact participant and run identifiers:

- Unsmoothed 4D `space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz` in `derivatives/fmriprep/sub-*/ses-V2/func`.
- [Extracted event files](../../logfiles_and_checks/exp2_fMRI_logfile_extraction_and_checks.py) under `derivatives/regressoreventfiles/sub-*/ses-V2/`: both `Left_EV.txt` and `Right_EV.txt` for every trial family below. No need to run FSL step 01. A zero-weight placeholder means no event; a missing file is a run exclusion. A run is retained only if side-pooled probed seen-face and seen-object each have at least four real events.
- `confound_event_files/*_confounds.txt` from [the shared generator](../../glm/01_create_confound_regressor_ev_file.py): 24 motion terms, CSF and white matter, **no eye regressors**. Verify provenance; the headerless file is checked for 26 finite columns and one row per retained scan, not column identity.
- Bilateral Experiment 1 `face_FFA` and `object_LOC` masks in `derivatives/gppi_seeds/sub-*/`, named `sub-*_rel_irrel_bh_*_n_voxels_300_space-MNI152NLin2009cAsym.nii.gz`. Both 3D masks and MSP1 single-volume 4D masks are accepted. The worker writes a 3D `seed.nii` in each seed's attempt directory without resampling or modifying the original. A missing mask, multiple volumes or a spatial grid mismatch with the BOLD excludes only that seed.

Use Linux, Bash, Python 3.10+ with NumPy, NiBabel, pandas and Nilearn (tested with 0.12.1), and licensed MATLAB with SPM12, SPM8 and PPPIv13. The Python interpreter can be set via `PYTHON_BIN`. Ensure enough disk space for the uncompressed, smoothed time series and fitted models per attempt.

## Wish: one-participant smoke test

Run from the `fMRI` directory. Adjust the BIDS path and activate the Python environment first. The module selects MATLAB; each stage clears inherited MATLAB paths and adds only its required SPM version.

```bash
module load spm/12
export CODE_PATH="$PWD"
export BIDS_ROOT=/wishData/cogitate-data/fMRI/bids
export MATLAB_BIN="$(command -v matlab)"
export SPM12_DIR=/wishData/apps/spm/spm12
export SPM8_DIR="$HOME/matlab/spm8"
export PPPI_DIR="$SPM8_DIR/toolbox/PPPI"
run="$CODE_PATH/gPPI_code/no_slurm/dAT-seen/run_gppi.sh"
out="$BIDS_ROOT/derivatives/spm_gppi/dAT-seen"
```

For an existing failed PPPI pilot, skip the fresh run below and use **Retry PPPI from a fitted GLM**. For a new pilot, preserve the smoothed BOLD images alongside the model for later inspection:

```bash
bash "$run" preflight --subject SC108
bash "$run" subjects --subject SC108 --dry-run
GPPI_SCRATCH_ROOT=work bash "$run" subjects --subject SC108
cat "$out/sub-SC108/current.json"
```

Choose another eligible participant if SC108 lacks usable inputs. Before scaling up:

1. Inspect `preflight/sub-SC108.json` for trial counts, exclusion reasons and both masks. `--dry-run` only prints the input checks; it does not start MATLAB, submit jobs or write a manifest.
2. Follow the `work` path in `current.json`. Confirm `glm.log` reports SPM12, and `FFA.log` and `LOC.log` report SPM8 with the intended PPPI installation. This pilot must demonstrate that the local PPPI build can read the SPM12 model. If `contains.m` shadows MATLAB and `dlmwrite` fails, see the [toolbox compatibility discussion](https://www.nitrc.org/forum/forum.php?forum_id=1970&thread_id=10512). The pipeline does not patch installed software.
3. Check each seed's `requested.mat` and `qc.json` for run order, surviving voxels, fitted columns, rank, residual degrees of freedom, non-estimable terms, actual contrast weights and skipped contrasts. Check the `glm/PPI_*` models against the retained sessions. A completed pilot should have a valid difference image for each usable seed, with opposite signs in the two LOC exports. Review sparse conditions before cohort processing.

## Retry PPPI from a fitted GLM

After fixing the PPPI installation, use the same environment and launcher as the original run. Do this **before** submitting a normal or forced rerun, which would select another attempt.

```bash
bash "$run" subjects --subject SC108 --resume-glm --dry-run && \
  /usr/bin/time -v bash "$run" subjects --subject SC108 --resume-glm
cat "$out/sub-SC108/current.json"
```

`--resume-glm` is single-participant only and cannot be combined with `--force`. The dry run checks the current failed attempt, input manifest, GLM checkpoint, core model files and retained scan files without changing them. Older pilots without a checkpoint must have a successful SPM12 estimation log, matching MATLAB/SPM12 paths and a saved PPPI request. The worker repeats the checks under the participant lock, archives previous seed outputs and logs under `previous-pppi-*/`, and reruns all available seeds in place. MATLAB checks the task model, beta files, session counts and scan paths before PPPI. There is no automatic fallback to a new GLM.

Resume uses the **original** absolute scan paths even if scratch settings change. Legacy `run-*` directories in the permanent attempt are never cleaned. For local scratch, retry on the same node while the files are still present. If the files are gone or the model inputs changed, use `--force` to start a fresh attempt.

## Scratch and retained model files

Only uncompressed, split and smoothed BOLD images use scratch. The permanent attempt retains the task and PPPI models, beta images, masks, residual variance, regressor files produced by PPPI, seed copies, contrasts, logs and QC. `current.json` records `work`, `scan_root`, `glm_ready` and, after success, `scratch_cleaned`.

- `GPPI_SCRATCH_ROOT`: absolute parent directory for private per-attempt scratch. Wish defaults to `/dev/shm`; SLURM uses `SLURM_TMPDIR` if set, otherwise `/tmp`. Use `work` to keep scans permanently in the attempt.
- `GPPI_SCRATCH_RESERVE_GIB`: minimum free headroom in whole GiB (default 50 for `/tmp`, 25 for `/dev/shm`, 0 for other job-local `SLURM_TMPDIR` paths). Before starting SPM12, the worker estimates peak storage from BOLD headers plus 20% and accounts for concurrent GLMs sharing the same user and scratch root. This is an admission check, not a filesystem quota.
- `GPPI_SCRATCH_WAIT_SECONDS`: maximum wait per participant before starting a GLM (Wish: 3600 seconds; SLURM: 0 unless exported). When disk space or RAM is insufficient, retry every 30 seconds or at the deadline, whichever comes first. Waiting holds a worker slot but no space reservation or admission lock. Set `0` to fail immediately. Configuration and mount errors are not retried.
- `GPPI_KEEP_SCRATCH=1` disables cleanup for that execution. By default (`0`), the worker deletes only its own generated scans after both FFA and LOC pass QC and their exported contrasts are recorded. Failures and missing or excluded seeds retain the scans for inspection. Check the recorded paths and disk usage before retrying or scaling up. System cleanup or SLURM job teardown can still remove temporary files.

After cleanup, group inference, design inspection and contrast maps remain available. Operations that read smoothed time series (including new seed extraction) require a fresh fit. Do not move SPM directories or substitute unrelated scans.

### RAM-based scratch

The [Wish launchers](../no_slurm/wish_defaults.sh) apply these defaults automatically for dAT-seen and both AT analyses. Exported values take precedence. If shared-memory use is not permitted, set `export GPPI_SCRATCH_ROOT=/tmp` before launching.

```bash
export GPPI_NJOBS=6
export GPPI_GROUP_NJOBS=8
export GPPI_SCRATCH_ROOT=/dev/shm
export GPPI_SCRATCH_RESERVE_GIB=25
export GPPI_SCRATCH_WAIT_SECONDS=3600
export GPPI_RAM_RESERVE_GIB=50
export GPPI_KEEP_SCRATCH=0
df -h /dev/shm
free -h
```

`/dev/shm` is shared, volatile tmpfs, not extra RAM. The [admission checks](../pppi_scratch.py) require tmpfs and enough room for the estimated scans plus pending claims under **both** limits: leave 25 GiB free on the filesystem and 50 GiB in Linux `MemAvailable` for MATLAB, other users and the OS. The margins are independent, not added together. Each active GLM reserves its estimated peak minus the blocks already allocated to its retained smoothed volumes. Temporary split and decompressed files do not reduce the reservation. Workers never silently fall back to disk. Check site and job memory limits separately: host `MemAvailable` does not account for individual job quotas.

On Wish, run `watch -n 30 -x bash "$run" monitor` in another shell configured with the same paths and cohort. `sub-<code>/admission.json` reports waiting or failed admission without overwriting a prior `current.json`. A wait without an update for more than 90 seconds is marked stale; inspect `logs/sub-<code>.log`. After the original launcher exits, rerun `bash "$run" subjects` without `--force` to retry missing fits. Use the same Git checkout with its history so the worker can verify pre-update signatures. No scratch cleanup is required for attempts that timed out before starting MATLAB.

Keep the same scratch root when [cleaning failed attempts](#clear-failed-scratch). Retained scans consume shared memory until removed or the filesystem is reset; a reboot prevents resume. Changing scratch does not force a refit or relocate existing scans.

## Clear failed scratch

Run on the node holding the scans, with the original `BIDS_ROOT` and scratch root (`/dev/shm` by default on Wish; set `GPPI_SCRATCH_ROOT=/tmp` for older disk attempts). Both launchers run this command locally. Use the launcher for the affected analysis. **Decide whether to retry with `--resume-glm` first.** Cleanup removes the scans needed for that retry. Clean before starting a new attempt: only the failure referenced by `current.json` can be verified.

```bash
bash "$run" cleanup-failed                 # preview candidates and GiB; no deletion
bash "$run" cleanup-failed --subject SC110 --dry-run
# Choose one after reviewing the preview:
bash "$run" cleanup-failed --subject SC110 --execute
# Or all current failures in this analysis on this node:
bash "$run" cleanup-failed --all-failed --execute
```

The [cleanup tool](../cleanup_failed_scratch.py) checks the worker lock, `failed` status, attempt marker and input manifest. It removes only generated BOLD files, including partial GLMs. Unknown files or inconsistent paths block cleanup of that attempt. Running, complete, superseded and permanent `GPPI_SCRATCH_ROOT=work` attempts are never cleaned. A killed job still marked `running` requires manual inspection. The checkpoint remains `failed` with `scratch_cleaned: true`; logs, QC and models remain available. Run `subjects --subject SC110 --force` for a fresh fit.

## Cohort execution

On Wish keep the previous `run` value. Local jobs use GNU `xargs -P` with `GPPI_NJOBS` participants at once (default 6). Reduce this if fewer MATLAB licenses or less memory are available.

Before increasing concurrency for the cohort, follow the [six-participant Wish load test](../no_slurm/dAT-seen/pilot6.md). It uses a separate participant list and the same models and output directories.

On SLURM, set the same environment for the cluster's installations, then use the following launcher instead:

```bash
run="$CODE_PATH/gPPI_code/dAT-seen/run_gppi.sh"
```

The SLURM launcher submits one `sbatch` job per usable participant and a separate job for the group stage. Set `SBATCH_PARTITION` and other site-specific resource overrides as necessary; see [worker.sh](worker.sh). The submission environment must be available on compute nodes.

```bash
bash "$run" preflight
bash "$run" subjects
# Wait for participant jobs to finish and resolve failures before group inference.
bash "$run" group --dry-run
bash "$run" group
```

Permanent products are under `derivatives/spm_gppi/dAT-seen/`. See `logs/` for worker output. Rerunning `subjects` reuses completed participants with matching input and code signatures. `subjects --subject SC108 --force` creates a fresh attempt without deleting earlier files. Use it after replacing the GLM toolbox in place. Group processing rechecks the eligible cohort and refuses stale, incomplete or failed participants. Scientific exclusions are recorded separately. `group/current.json` points to the last successful group attempt.

## Parallel permutations

`GPPI_GROUP_NJOBS` sets the number of Nilearn permutation workers (positive integer, default 8 on Wish and 1 on SLURM). It is independent of `GPPI_NJOBS`, which controls local participant concurrency. One group job processes FFA then LOC, sharing **5,000 permutations per seed** across workers. Eight workers split each seed into eight batches of 625. The dry run reports the requested count and checks coverage without starting permutations.

On Wish, choose a count that fits current CPU and memory availability. SLURM requests that many CPUs for the group job only. At execution, the worker caps the count at the CPUs visible to joblib and at `SLURM_CPUS_PER_TASK` when set. Check `logs/group.log` or the group attempt's `permutations.json` for the requested and effective worker counts, permutations per seed and Nilearn/joblib versions.

Keep the same effective worker count and software versions for reproducibility. Even with random state 0, changing the worker count can change the sampled permutations and corrected p-values. The observed t statistic, analysis mask and correction method are unchanged.

## Group mask and coverage

Group masking follows [MSP1](https://github.com/Cogitate-consortium/cogitate-msp1/blob/e60764df21ab63d39ffa726a0dd38c2b6f1e3e9a/coglib/fmri/gppi/gppi_group_analysis.py#L27-L45). The [group worker](../pppi_group.py) uses the original SPM/PPPI contrast images with their NaN background intact and derives the mask with Nilearn's default procedure: the mean contrast across participants followed by `NiftiMasker`'s background mask. That mask is then supplied to inference, which gives the same result as MSP1's call without a `mask` argument. No anatomical template mask is added.

Because NaNs propagate through the mean, this mask normally retains the voxels estimated in every included participant. `group --dry-run` reports the size of this mask for FFA and LOC before permutations run. For a per-participant list of the percent of the union covered by each fitted mask, run `python3 gPPI_code/report_gppi_coverage.py --bids-root "$BIDS_ROOT" --analysis dAT-seen`.

Keep each attempt's `qc.json`, original contrast and fitted `glm/PPI_<seed>_gPPI_300/mask.nii` (or `mask.img`/`.hdr` or `mask.nii.gz`). The participant masks are used to validate the contrasts and report coverage. A missing, ambiguous, empty or incompatible mask, an invalid in-mask estimate, an empty group mask or a nonfinite estimate inside the group mask stops inference.

Each seed's group directory contains `group_mask.nii.gz` (the mask used for inference), `coverage_count.nii.gz` (number of participants covering each voxel), `coverage_summary.json` (group mask size, intersection, union and whether the group mask equals the intersection) and `included.tsv` with the input paths. Rerun the group stage to apply this masking to existing participant fits. The dAT Wish pilot can reuse completed participant fits when the original `cc920421` revision is available in the checkout and its signature matches.

## Model and interpretation

- [SPM12](dat_glm.m): retain every valid run with at least four seen-face and four seen-object trials. Split retained scans, smooth once at 5 mm FWHM and fit one participant GLM with one session per run. TR 1.5 s, microtime 16/8, canonical HRF without derivatives, high-pass 128 s, AR(1). Discard three BOLD volumes; the event files and confounds are already adjusted. Do not subtract 4.5 s again.
- [SPM8/PPPI](dat_pppi.m): separately extract each seed's first eigenvariate (`P.extract = 'eig'`) without contrast-based adjustment (`P.contrast = 0`), matching [MSP1](https://github.com/Cogitate-consortium/cogitate-msp1/blob/e60764df21ab63d39ffa726a0dd38c2b6f1e3e9a/coglib/fmri/gppi/gppi_analysis_combined.m#L59-L107). Pool sides and fit a main effect and PPI for each observed condition: probed seen face/object, probed unseen face/object, false alarm to a probed blank, unprobed face/object/blank. Correctly rejected probed blanks are implicit baseline. Unlike the fixed MSP1 list, omit absent events per session and allow variable conditions with the leading `'0'` task flag when needed.
- Request unweighted T contrasts for seen face, seen object and **seen face minus seen object for both seeds** with MSP1's `MinEvents = 5`. This is a toolbox contrast setting, separate from the four-trial run filter. [Fit checks](dat_check_fit.m) require equal contributions across retained sessions for the difference. A missing or unexpected primary contrast blocks pooling; a demonstrably non-estimable difference or empty first-level mask overlap is a documented seed exclusion.
- [Group analysis](dat_group.py): one `face_minus_object_con.nii.gz` per participant per seed. Intercept-only, two-sided Nilearn inference with 5,000 permutations, random state 0, cluster-forming p = 0.001 and maximum cluster-size FWE p < 0.05 per seed. Each seed has `included.tsv`, signed t maps, `logp_max_size.nii.gz` (negative log base 10 of corrected p) and a thresholded signed t map. LOC also has `object_minus_face_exp2_*` copies of signed estimates and t maps for Exp2 comparisons. They share the same corrected p-values, not a second test.

Run `python3 gPPI_code/dAT-seen/test_pipeline.py -v` from `fMRI` for synthetic input, dispatch, resume, sign and reduced-permutation tests. These do not replace the MATLAB pilot.
