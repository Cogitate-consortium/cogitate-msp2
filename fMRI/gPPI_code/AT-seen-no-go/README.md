# AT-seen-no-go gPPI: MSP1-style SPM/PPPI

This pipeline starts with Exp2 Replay fMRIPrep derivatives and ends with separate FFA and LOC group maps for **correct rejections**. It does not use FEAT time courses or modify [the FSL pipeline](../FSL_implementation/AT-seen-no-go/). Both launchers use the same Python and MATLAB workers. Use one launcher at a time. Do not run it in the same participant lock as [AT-seen-go](../AT-seen-go/); the two analyses write different output trees.

## Required inputs

Set `CODE_PATH` to the checkout's `fMRI` directory, `BIDS_ROOT` to the BIDS dataset, and optionally `SUBJECT_CSV` to override the selection file. [demo_paths.sh](../../demo_paths.sh) and [demo_paths.py](../../demo_paths.py) support `DEMO=1` after demo setup. The demo also needs the individual seed masks. Use absolute paths accessible on compute nodes.

For each `SYNCHRONY_min_seen=TRUE` participant, [preflight](dat_inputs.py) checks ses-V2, task-Replay runs 1–4:

- Unsmoothed 4D `space-MNI152NLin2009cAsym_desc-preproc_bold.nii.gz` in `derivatives/fmriprep/sub-*/ses-V2/func`.
- [Extracted event files](../../logfiles_and_checks/exp2_fMRI_logfile_extraction_and_checks.py) under `derivatives/regressoreventfiles/sub-*/ses-V2/`: both `Left_EV.txt` and `Right_EV.txt` for every Replay family below. No need to run FSL step 01. A zero-weight placeholder means no event; a missing file is a run exclusion. A run is retained only if side-pooled CorrectrejectFace and CorrectrejectObject each have at least four real events.
- `confound_event_files/*_confounds.txt` from [the shared generator](../../glm/01_create_confound_regressor_ev_file.py): 24 motion terms, CSF and white matter, **no eye regressors**. The headerless file is checked for 26 finite columns and one row per retained scan.
- Bilateral Experiment 1 `face_FFA` and `object_LOC` masks in `derivatives/gppi_seeds/sub-*/`. 3D and MSP1 single-volume 4D masks are accepted without resampling. A missing or mismatched mask excludes only that seed.

Use Linux, Bash, Python 3.10+ with NumPy, NiBabel, pandas and Nilearn (tested with 0.12.1), and licensed MATLAB with SPM12, SPM8 and PPPIv13. Set `PYTHON_BIN` if needed. Wish defaults to [RAM scratch](../dAT-seen/README.md#ram-based-scratch) on `/dev/shm`.

## Wish: one-participant smoke test

Run from the `fMRI` directory. Activate the Python environment first. The module selects MATLAB; each stage clears inherited MATLAB paths and adds only its required SPM version.

```bash
module load spm/12
export CODE_PATH="$PWD"
export BIDS_ROOT=/wishData/cogitate-data/fMRI/bids
export MATLAB_BIN="$(command -v matlab)"
export SPM12_DIR=/wishData/apps/spm/spm12
export SPM8_DIR="$HOME/matlab/spm8"
export PPPI_DIR="$SPM8_DIR/toolbox/PPPI"
run="$CODE_PATH/gPPI_code/no_slurm/AT-seen-no-go/run_gppi.sh"
out="$BIDS_ROOT/derivatives/spm_gppi/AT-seen-no-go"
bash "$run" preflight --subject SC108
bash "$run" subjects --subject SC108 --dry-run
GPPI_SCRATCH_ROOT=work bash "$run" subjects --subject SC108
cat "$out/sub-SC108/current.json"
```

Choose another eligible participant if SC108 lacks Replay correct rejections of both categories in at least one run. Inspect `preflight/sub-SC108.json` for trial counts and both seeds. Confirm `glm.log` reports SPM12 and the seed logs report SPM8. Check `qc.json` for equal session weights on CorrectrejectFace minus CorrectrejectObject. Retry a failed PPPI after a successful GLM with `--resume-glm` as in [dAT-seen](../dAT-seen/README.md). Scratch variables are the same (`GPPI_SCRATCH_ROOT`, `GPPI_KEEP_SCRATCH`, `GPPI_SCRATCH_RESERVE_GIB`).

To [clear failed scratch](../dAT-seen/README.md#clear-failed-scratch), preview with `bash "$run" cleanup-failed` on the original node. After cleanup, the affected participant needs a fresh fit instead of `--resume-glm`.

## Cohort execution

On Wish keep the previous `run` value. The [Wish defaults](../no_slurm/wish_defaults.sh) are six concurrent participants and eight permutation workers per seed. On SLURM:

```bash
run="$CODE_PATH/gPPI_code/AT-seen-no-go/run_gppi.sh"
bash "$run" preflight
bash "$run" subjects
# Wait for all participant jobs to finish.
export GPPI_GROUP_NJOBS=8  # optional on SLURM, where the default is 1
bash "$run" group --dry-run
bash "$run" group
```

`GPPI_GROUP_NJOBS` controls [parallel permutations](../dAT-seen/README.md#parallel-permutations) independently of participant concurrency. FFA and LOC run sequentially. SLURM requests the matching CPU count for the group job. The group attempt records the effective count in `permutations.json`.

Permanent products are under `derivatives/spm_gppi/AT-seen-no-go/`. Group processing refuses stale, incomplete or failed participants.

`group --dry-run` validates the original fitted PPPI masks and contrasts and reports coverage. As in MSP1, inference uses the original PPPI contrasts and Nilearn's default mask for each seed in this analysis. Keep the fitted `glm/PPI_<seed>_gPPI_300/` directories. Each group test saves `group_mask.nii.gz`, `coverage_count.nii.gz`, `coverage_summary.json` and the input paths in `included.tsv`. See [group mask and coverage](../dAT-seen/README.md#group-mask-and-coverage).

## Model and interpretation

- [SPM12](dat_glm.m): retain every Replay run with at least four face **correct rejections** and four object **correct rejections**. Split retained scans, smooth once at 5 mm FWHM and fit one participant GLM with one session per run. TR 1.5 s, microtime 16/8, canonical HRF without derivatives, high-pass 128 s, AR(1). Discard three BOLD volumes; do not subtract 4.5 s again.
- [SPM8/PPPI](dat_pppi.m): first eigenvariate (`P.extract = 'eig'`) without contrast-based adjustment (`P.contrast = 0`), matching [MSP1](https://github.com/Cogitate-consortium/cogitate-msp1/blob/e60764df21ab63d39ffa726a0dd38c2b6f1e3e9a/coglib/fmri/gppi/gppi_analysis_combined.m#L59-L107). Pool sides and fit a main effect and PPI for each observed Replay family: hit face/object, correct rejection of a face/object, miss face/object, false alarm to a face/object/blank. Omit absent events per session and use the leading `'0'` task flag when conditions vary.
- Request unweighted T contrasts for CorrectrejectFace, CorrectrejectObject and **CorrectrejectFace minus CorrectrejectObject for both seeds** with `MinEvents = 5`. This is a toolbox contrast setting, separate from the four-trial run filter. [Fit checks](dat_check_fit.m) require equal contributions across retained sessions. A missing primary contrast blocks pooling.
- [Group analysis](dat_group.py): one `face_minus_object_con.nii.gz` per participant per seed from the correct-rejection difference. Intercept-only, two-sided Nilearn inference with 5,000 permutations, random state 0, cluster-forming p = 0.001 and maximum cluster-size FWE p < 0.05. LOC also has `object_minus_face_exp2_*` sign-flipped copies, not a second test.

Run `python3 gPPI_code/AT-seen-no-go/test_pipeline.py -v` from `fMRI` for synthetic tests. These do not replace a MATLAB Replay pilot.
