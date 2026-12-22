# dAT-seen — no scheduler (Wish)

Local copy of `gPPI_code/FSL_implementation/dAT-seen/` for hosts **without Slurm**. Gitignored job files; do not commit `job_files/`.

Science, EVs, FSF templates, and BIDS **outputs** match the Slurm pipeline (FSL gPPI: probedSeenFace / probedSeenObject / seed / two PPI EVs; group cope 4). 3rd-level tests both tails as one-sided contrasts at the same z ≥ 3.1 / cluster *p* < 0.05 (`thresh_zstat1` positive, `thresh_zstat2` negative). FEAT maps still go to:

`{BIDS_ROOT}/derivatives/fslFeat/gPPI_dAT-seen/`

`fsf_files/` and `job_files/` stay in **this** folder.

Reset previous outputs before 04/07/10 (FEAT will not overwrite completed directories). Seed timecourses must be regenerated (`--with-timecourses`): 02 drops the same 3 dummy volumes as `fmri(ndelete)` before `fslmeants`. Official and no_slurm dAT-seen share `derivatives/gppi_timecourse/` task-VG files; 02 flock-serializes overlapping jobs. A run is included only if both probedSeenFace and probedSeenObject have real events; 07 ignores a leftover `.feat` unless 03 still has a current FSF. After reset, run 01 then 02–14:

```bash
bash 00_reset_for_rerun.sh            # dry-run
bash 00_reset_for_rerun.sh --with-timecourses --execute
```

## Setup

FSL (`feat`, `fslmeants`, `fslroi`, `fslnvols`, `fslhd`, `fslstats`) must already be on `PATH`. There is no `module load` requirement.

```bash
export BIDS_ROOT=/wishData/cogitate-data/fMRI/bids   # adjust
export CODE_PATH="$HOME/cogitate-msp2/fMRI"          # this clone
# export GPPI_NJOBS=8                                 # 02/04/07/10 default 12; Wish snapshot suggested 6–8 (hpc_no_scheduler.md)
```

Delete a job’s `.run` marker under `job_files/` to retry that step.

## Run order

```bash
cd "${CODE_PATH}/gPPI_code/FSL_implementation/no_slurm/dAT-seen"

bash 00_reset_for_rerun.sh            # optional; dry-run unless --execute
bash 01_create_ev_files.sh
bash 02_make_timecourse_files.sh
bash 03_make_fsf_files.sh
bash 04_run_PPI_1st_level.sh
bash 05_create_identity_reg_for_2nd_lvl.sh
bash 06_make_fsf_files_2ndlevel.sh
bash 07_run_PPI_2nd_level_VG.sh
bash 08_create_identity_reg_for_3rd_lvl.sh
bash 09_make_fsf_files_3rdlevel.sh
bash 10_run_PPI_3rd_level.sh
bash 11_average_gppi_in_evc.sh      # wrapper → derivatives/gppi/gppi_dAT-seen_evc_*
bash run_stats_evc_table.sh         # one-sample FFA, LOC, and (FFA+LOC)/2 EVC zstat vs 0
python3 12_gppi_group_analysis_BF.py
python3 13_gppi_group_level_tables_BF.py
python3 14_gppi_group_level_tables_freq.py  # cluster-corrected voxel counts; needs 10, not 12

bash make_3rd_level_inclusion_report.sh
bash inspect_2nd_level_for_3rd.sh
bash run_copy_gppi_2nd_lvl_for_evc.sh
```

02 / 04 / 07 / 10 run jobs in parallel with `xargs -P "$GPPI_NJOBS"` (`FSLPARALLEL=0` so FEAT does not call `fsl_sub`).
