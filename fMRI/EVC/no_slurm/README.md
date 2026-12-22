# EVC localizer — no scheduler (Wish)

Local copy of `EVC/` for hosts **without Slurm**. Science, FSFs, and BIDS **outputs** match the Slurm pipeline (T1w 1st-level FEAT; 300-voxel V1/V2 ROI warped to MNI152NLin2009cAsym with the fMRIPrep T1w→MNI ANTs transform). FEAT and ROI maps still go to:

`{BIDS_ROOT}/derivatives/fslFeat/EVC/`
`{BIDS_ROOT}/derivatives/evc_rois/`

`fsf_files/` and `job_files/` stay in **this** folder. Official `EVC/` and this copy share those BIDS derivatives; do not run both 04/05/06 at once.

## Setup

FSL (`feat`, `flirt`, `fslmaths`, `fslhd`, `fslstats`) must already be on `PATH`. 05 needs FreeSurfer (`bbregister`, `mri_label2vol`). 06 needs ANTs (`antsApplyTransforms`). There is no `module load` inside the job scripts.

```bash
module load cogitate_fmri                            # pandas, numpy, nibabel (01/02/06/07/08)
export BIDS_ROOT=/wishData/cogitate-data/fMRI/bids   # adjust
export CODE_PATH="$HOME/cogitate-msp2/fMRI"          # this clone
export RAW_DIR=/path/to/raw                          # Presentation logs: {sub}/{sub}_MR_V2/RESOURCES/BEHEVCLoc/
# export EVC_NJOBS=8                                  # 04/05/06 default 12; Wish snapshot suggested 6–8 (hpc_no_scheduler.md)
```

Load this **inside tmux** before 01–08. 01 fails immediately if `RAW_DIR` is missing. Load FSL (and set `FSLDIR`) before 03/04; FreeSurfer before 05; ANTs before 06. If you interrupt 04/05/06 after markers are written, delete the `.run` files (or they will be skipped as still queued).

Delete a job’s `.run` marker under `job_files/` to retry a failed step. 06 skips subjects that already have `*_evc_300_V1V2.nii.gz` — remove those MNI masks to rebuild after the T1w→MNI warp fix.

Keep 04/05/06 inside tmux (see `gPPI_code/FSL_implementation/no_slurm/keep_jobs_after_ssh.md`).

## Reset

Default is dry-run. FEAT will not overwrite `.feat` dirs; 06 skips existing `*_evc_300_V1V2.nii.gz`. Official `EVC/` and this folder share those BIDS outputs — the reset also clears the sibling’s `fsf_files/` and `job_files/`. Do not run it while 04/05/06 are still going.

```bash
bash 00_reset_for_rerun.sh                         # dry-run
bash 00_reset_for_rerun.sh --execute               # keep 01 events + 02 EVs
bash 00_reset_for_rerun.sh --with-regressors --execute
bash 00_reset_for_rerun.sh --with-events --execute # full 01–08
```

## Run order

```bash
cd "${CODE_PATH}/EVC/no_slurm"

bash 00_reset_for_rerun.sh            # optional; dry-run unless --execute
bash 01_create_events_tsv.sh
bash 02_create_regressor_txt_files.sh
bash 03_make_fsf_files.sh
bash 04_run_EVC_1st_level.sh
bash check_1st_level_status.sh      # counts + ETA (uses EVC_NJOBS); --queue lists waiting jobs
bash 05_make_anat_masks.sh          # can overlap with 04
bash 06_make_evc_roi.sh
bash 07_review_EVC.sh
bash 08_average_evc_rois.sh    # group overlap volume (fsleyes)
```

04 / 05 / 06 run jobs in parallel with `xargs -P "$EVC_NJOBS"` (`FSLPARALLEL=0` so FEAT does not call `fsl_sub`).
