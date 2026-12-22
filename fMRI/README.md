# fMRI Experiment 2 — Analysis Pipeline

Code for COGITATE fMRI Experiment 2 (ses-V2): logfile → BIDS events, **fMRIPrep** preprocessing, GLM/FEAT analyses (activation, gPPI, FIR), EVC localizer ROIs, and decoding.

Run pipelines **in the order listed under [Analysis Pipeline](#analysis-pipeline)**. Later steps depend on outputs from earlier ones: create BIDS **`events.tsv`** from behavioural logs ([§1](#1-logfiles-and-checks-logfiles_and_checks)), then run **fMRIPrep** ([§2](#2-preprocessing-fmriprep)) before any FEAT analysis.

---

## System requirements

### Operating systems

- **Linux** (bash + SLURM job scripts). Analyses were developed and run on an HPC Linux cluster (CentOS-compatible module environment). macOS/Windows are not supported for the FEAT pipelines. Hosts without a scheduler (e.g. Wish) use the `no_slurm/` copies under `gPPI_code/FSL_implementation/` and `EVC/` (`xargs -P`, not `sbatch`).

### Software dependencies

| Component | Role | Version / notes |
| --------- | ---- | --------------- |
| **SLURM** | Job submission (`sbatch`, job arrays) | Official pipelines; skip if using `no_slurm/` copies |
| **Bash** | Pipeline wrapper scripts | Standard Linux bash |
| **Python** | Most analysis scripts | **≥ 3.7** |
| **FSL** | FEAT / `fslmeants` / `fslstats` / `fslmaths` | **6.x** (see tested versions) |
| **fMRIPrep** | BOLD/anat preprocessing (required before FEAT) | **20.2.3** (see Analysis Pipeline §2) |
| **FreeSurfer** | License for fMRIPrep; CLI tools for EVC masks (§3) | **6.x** (see Installation) |
| **ANTs** | EVC ROI construction (§3) | **2.3.x** |
| **Singularity** | Decoding beta-series container runtime (§8) | Required for nibetaseries jobs |
| **nibetaseries** | Trial-level beta-series (§8) | **≥ 0.6.0** |

**Python packages (core pipelines):** `numpy`, `pandas`

**Python packages (gPPI follow-up, §6):** `scipy` (`run_stats_evc_table.sh`); `nibabel`; `pingouin` (step 12 only)

**Python packages (decoding, §8):** `scikit-learn`, `scipy`, `nilearn`, `mne`, `matplotlib` — see [decoding/readme.md](decoding/readme.md)

### Versions the software has been tested on

Cluster modules used in the SLURM templates / job scripts:

- **fMRIPrep** `20.2.3` (`module load fmriprep/20.2.3`)
- **FSL** `6.0.2` (e.g. `FSL/6.0.2-foss-2019a-Python-3.7.2`, or generic `module load FSL`); Wish: `fsl/6.0.7.23`
- **FreeSurfer** `6.0.1` (`FreeSurfer/6.0.1-centos6_x86_64`)
- **ANTs** `2.3.2` (`ANTs/2.3.2-foss-2019a-Python-3.7.2`)
- **SciPy-bundle** `2024.05-gfbf-2024a` (numpy / scipy / pandas stack for job scripts); Wish: `cogitate_fmri` (numpy / pandas / nibabel / scipy)
- **nibetaseries** `0.6.0` (`module load nibetaseries/0.6.0`)

### Hardware

- **No specialized hardware** (e.g. GPU) is required.
- A **multi-core Linux HPC with SLURM** is the intended environment for cohort-scale FEAT and decoding. Hosts without a scheduler use the `no_slurm/` copies (`xargs -P`; default 12 concurrent FEATs — see `hpc_no_scheduler.md`). Individual steps can run on a standard multi-core Linux workstation, but full-pipeline / multi-subject jobs need cluster CPU and memory (e.g. nibetaseries jobs request many cores and tens of GB RAM).

---

## Installation guide

This repository is analysis code only (no compiled package). Install the external tools below, and clone the repo onto your cluster.

1. **Clone the repository** (a few minutes):
   ```bash
   git clone https://github.com/Cogitate-consortium/cogitate-msp2.git
   # sync or place the fMRI/ tree at ${BIDS_ROOT}/code (or set CODE_PATH)
   ```
2. **fMRIPrep** (required, Analysis Pipeline §2) — [fMRIPrep documentation](https://fmriprep.org); use **20.2.3**. On HPC often `module load fmriprep/20.2.3`. Optional helper: [fmriprep_sub](https://github.com/marcelzwiers/fmriprep_sub). Container installs bundle FreeSurfer; you still need a free [FreeSurfer license](https://surfer.nmr.mgh.harvard.edu/registration.html) (`--fs-license-file` / `$FS_LICENSE`). Bare-metal fMRIPrep requires FreeSurfer on `$PATH` (see [fMRIPrep installation](https://fmriprep.org/en/stable/installation.html)).
3. **FSL** — follow [FSL installation](https://fsl.fmrib.ox.ac.uk/fsl/docs/#/install/index); then e.g. `module load FSL` on HPC.
4. **FreeSurfer** (EVC §3 only, after fMRIPrep) — `recon-all` and subject surfaces are produced under `{BIDS_ROOT}/derivatives/freesurfer` by fMRIPrep; you do **not** re-run FreeSurfer reconstruction for that. EVC mask scripts still call FreeSurfer binaries (e.g. `mri_label2vol`), so install or `module load` FreeSurfer **6.x** on the host for those steps: [Download and install](https://surfer.nmr.mgh.harvard.edu/fswiki/DownloadAndInstall).
5. **ANTs** (EVC only) — [ANTsX/ANTs](https://github.com/ANTsX/ANTs).
6. **Python packages** (core + optional BF / decoding):
   ```bash
   pip install numpy pandas scipy nibabel pingouin
   # decoding (see decoding/readme.md for full list):
   # pip install scikit-learn scipy nilearn mne matplotlib
   ```
7. **Decoding / nibetaseries** — [nibetaseries docs](https://nibetaseries.readthedocs.io/en/stable/) and [Singularity](https://docs.sylabs.io/guides/latest/user-guide/); on HPC often `module load nibetaseries/0.6.0`.

**Typical install time on a normal desktop:** cloning the repo and installing the Python packages above usually takes **about 5–15 minutes**. Installing fMRIPrep (plus a FreeSurfer license), FSL, FreeSurfer tools for EVC, and/or ANTs from scratch is longer (often **30 minutes to a few hours**, depending on download speed); follow the linked guides.

---

## Upstream data (not produced by this repo)


| Resource                   | Default path                                            |
| -------------------------- | ------------------------------------------------------- |
| BIDS dataset               | `/mnt/beegfs/XNAT/COGITATE/fMRI/phase_2/processed/bids` |
| Raw behavioural log files  | `{RAW_DIR}` (see logfiles script)                       |
| FFA/LOC seed masks (Exp 1) | `{BIDS_ROOT}/derivatives/gppi_seeds/sub-{code}/`        |
| Theory ROI masks (gPPI 13/14 and conjunction) | `{BIDS_ROOT}/derivatives/masks/ICBM2009c_asym_nlin` (override with `$MASKS_PATH`) |




## Path variables

Most scripts accept overrides via environment:

```bash
export BIDS_ROOT=/path/to/bids
export CODE_PATH="${BIDS_ROOT}/code"
```

Clone or sync this repository to `{CODE_PATH}` on your cluster.

For the sample-data demo, prefer:

```bash
cd /path/to/cogitate-msp2/fMRI
source demo_setup.sh   # sets DEMO=1, BIDS_ROOT, CODE_PATH, SUBJECT_CSV
```

See **Sample data and demo** below.

## Shared outputs


| Location                                       | Contents                                              |
| ---------------------------------------------- | ----------------------------------------------------- |
| `{BIDS_ROOT}/derivatives/fmriprep/`            | Preprocessed BOLD/anat (Analysis Pipeline §2)         |
| `{BIDS_ROOT}/derivatives/freesurfer/`          | FreeSurfer reconstructions from fMRIPrep (§2)         |
| `{BIDS_ROOT}/derivatives/regressoreventfiles/` | FSL 3-column event files and confounds                |
| `{BIDS_ROOT}/derivatives/fslFeat/`             | FEAT outputs (`activation/`, `gPPI_*/`, `FIR/`, `EVC/`) |
| `{BIDS_ROOT}/derivatives/bf/`                  | gPPI group Bayes Factor maps and ROI summary CSVs     |
| `{BIDS_ROOT}/derivatives/gppi/`                | EVC ROI means, frequentist 3rd-level ROI voxel counts |
| `{CODE_PATH}/<pipeline>/fsf_files/`            | Generated FSF design files                            |
| `{CODE_PATH}/<pipeline>/job_files/`            | SLURM submission markers and logs                     |




## QC utilities (optional, after FEAT)

```bash
cd glm
bash submit_check_FSLFeat.sh              # check all FEAT folders
bash submit_check_FSLFeat.sh --level 1st  # 1st level only
```

From the repo root:

```bash
python generate_final_report.py
```

Aggregates 3rd-level inclusion/failure reports for activation, FIR, and gPPI.

---



## Analysis Pipeline

### 1. Logfiles and checks (`logfiles_and_checks/`)

**Purpose:** From raw Exp 2 behavioural logs, write BIDS **`events.tsv`** sidecars and FSL 3-column event files; run log QC.

Do this **before fMRIPrep (§2)** when you start from raw logs, so the BIDS tree includes trial timing for later GLM / decoding. (fMRIPrep itself does not require `events.tsv` to preprocess BOLD, but later pipeline steps do.)

**Extra dependencies:** Raw Exp 2 log files under `RAW_DIR`; subject list in `ses-v2-analysis-subs-fmri.csv`. After imaging is BIDS-converted, set `BIDS_ROOT` / `RAW_DIR` (or use `demo_paths` defaults).

```bash
cd "${CODE_PATH}/logfiles_and_checks"

# All subjects (SLURM): input = raw logs, SUBJECT_CSV
# Output = BIDS events.tsv, regressoreventfiles/*_EV.txt, logfilechecks QC CSVs
bash 01_submit_01_exp2_fMRI_logfile_extraction_and_checks.sh

# Single subject
python3 exp2_fMRI_logfile_extraction_and_checks.py --sub-code SC108
```

**Main outputs:**

- `{BIDS_ROOT}/sub-{code}/ses-V2/func/sub-{code}_ses-V2_task-{VG|VGR}_run-{N}_events.tsv`
- `{BIDS_ROOT}/derivatives/regressoreventfiles/sub-{code}/ses-V2/*_EV.txt`
- `{BIDS_ROOT}/derivatives/logfilechecks/ses-V2/sub-{code}_ses-mri02_errorFlags.csv`

---

### 2. Preprocessing (fMRIPrep)

**fMRIPrep is a required step of this pipeline** (full dataset and demo). All FEAT analyses (EVC, activation, gPPI, FIR) and decoding assume preprocessed BOLD (and FreeSurfer derivatives) under `{BIDS_ROOT}/derivatives/fmriprep` and `{BIDS_ROOT}/derivatives/freesurfer`.

Run fMRIPrep on your BIDS root **after BIDS conversion** of imaging data. Prefer running **§1 first** so `events.tsv` already sit next to the BOLD files. Example using [fmriprep_sub](https://github.com/marcelzwiers/fmriprep_sub) / fMRIPrep **20.2.3** (same settings as COGITATE MSP1):

```bash
module purge
module load fmriprep/20.2.3
cd /path/to/parent_of_bids   # directory that contains your BIDS root
fmriprep_sub.py /path/to/bids -w ./scratch/fmriprep_workdir --time 80 --mem_mb 30000 -n 6 \
  -a " --ignore sbref slicetiming --output-spaces T1w MNI152NLin2009cAsym"
```

See also [fMRIPrep documentation](https://fmriprep.org). Typical runtime is on the order of **~1–2 days per subject** (subjects can run in parallel). FreeSurfer reconstructions used by EVC are produced as part of the fMRIPrep anatomical workflow.

---

### 3. EVC localizer (`EVC/`)

**Purpose:** 1st-level FEAT on the EVC localizer; build subject-specific V1/V2 (300-voxel) ROIs in MNI space.

**Extra dependencies:** EVC localizer log files; fMRIPrep BOLD/T1w; FreeSurfer labels. Subjects filtered on `SYNCHRONY_min_seen == TRUE` (`evc_config.sh`).

```bash
cd "${CODE_PATH}/EVC"

# Optional: dry-run then delete previous EVC FEAT/ROIs/FSFs/job markers
# bash 00_reset_for_rerun.sh
# bash 00_reset_for_rerun.sh --execute

# 1. Input: EVC localizer logs → Output: BIDS events TSV per subject
python3 01_create_events_tsv.py

# 2. Input: events TSV, fMRIPrep confounds → Output: FSL EV txt + confounds
python3 02_create_regressor_txt_files.py

# 3. Input: templates, regressors → Output: EVC/fsf_files/1st_level/*.fsf
bash 03_make_fsf_files.sh

# 4. Input: FSF, fMRIPrep BOLD → Output: fslFeat/EVC/sub-{code}/*.feat
bash 04_run_EVC_1st_level.sh
# bash check_1st_level_status.sh   # counts + ETA; --queue lists waiting jobs (Wish: EVC/no_slurm/)

# 5. Input: FreeSurfer V1/V2 labels, T1w → Output: evc_rois/sub-{code}/anat/*_V1V2.nii.gz
#    (can run in parallel with step 4)
bash 05_make_anat_masks.sh

# 6. Input: 1st-level FEAT + anat masks → Output: MNI152NLin2009cAsym evc_rois/sub-{code}/*_evc_300_V1V2.nii.gz (fMRIPrep T1w→MNI ANTs warp)
bash 06_make_evc_roi.sh

# 7. Input: above outputs → Output: EVC/inclusion report/evc_roi_inclusion_report.txt
bash 07_review_EVC.sh

# 8. Mean overlap of 06 MNI ROIs → evc_rois/group/evc_300_V1V2_{mean,n}.nii.gz
bash 08_average_evc_rois.sh
```

On a host without Slurm (Wish), use `EVC/no_slurm/` instead: same BIDS outputs, local `xargs -P` for 04/05/06. See `EVC/no_slurm/README.md`.

---



### 4. GLM — shared 1st level (`glm/`)

**Purpose:** Run session-V2 VG **1st-level GLM** FEAT (MNI space, registration off). These runs feed the **activation** 2nd-level pipeline.

**Extra dependencies:** Event files from §1; fMRIPrep preprocessed BOLD (§2). Confound EVs default to **24 motion + CSF + WM** (`24motion_CSF_WM` in `01_create_confound_regressor_ev_file.py`; EVC §3 uses the same set).

```bash
cd "${CODE_PATH}/glm"

# 1. Input: fMRIPrep *_desc-confounds_timeseries.tsv
#    Output: regressoreventfiles/.../confound_event_files/*_confounds.txt
python3 01_create_confound_regressor_ev_file.py

# 2. Input: glm/fsf_templates/1st_level/, BOLD, EV + confound files
#    Output: glm/fsf_files/1st_level/*.fsf
#            fslFeat/activation/sub-{code}/..._analysis-1stGLM_space-MNI152NLin2009cAsym.feat
module load FSL
python3 02_run_fsf_feat_analyses.py
```

Set `submit_jobs = False` in `02_run_fsf_feat_analyses.py` to generate FSFs only.

**Shared helper:** `glm/identity_reg_for_2nd_lvl.sh` — creates dummy `reg/` in 1st-level `.feat` dirs (used by activation, gPPI, and FIR before 2nd level).

---



### 5. Activation (`activation/`)

**Purpose:** 2nd- and 3rd-level FEAT for **seen face vs unseen face** and **seen object vs unseen object** contrasts.

**Extra dependencies:** Completed 1st-level GLM from §4; subject flags `ACTIVATION_min_sf_uf` / `ACTIVATION_min_so_uo` in `ses-v2-analysis-subs-fmri.csv`.

```bash
cd "${CODE_PATH}/activation"

# 1. Input: 1st-level .feat under fslFeat/activation/ → Output: dummy reg/ per run
bash 02_create_identity_reg_for_2nd_lvl.sh

# 2. Input: 1st-level FEAT → Output: activation/fsf_files/2nd_level/*.fsf
bash 03_make_fsf_files.sh

# 3. Input: 2nd-level FSFs → Output: fslFeat/activation/sub-{code}/*_analysis-2ndGLM_*.gfeat
bash 04_run_2nd_level.sh

# 4. Input: 2nd-level .gfeat → Output: dummy reg/ at each .gfeat root (needed for 3rd-level inputtype 1)
bash 05_create_identity_reg_for_3rd_lvl.sh

# 5. Input: 2nd-level .gfeat (cope1=face, cope2=object)
#    Output: activation/fsf_files/group/*.fsf, inclusion report
bash 06_make_fsf_files_3rdlevel.sh

# 6. Input: 3rd-level FSFs → Output: fslFeat/activation/group/seen_vs_unseen_{F,O}.gfeat
bash 07_run_3rd_level.sh

# 7. Input: group threshold maps → Output: activation/results/overlap_O_and_F
bash 08_overlap.sh

# Optional: 3rd-level inclusion report → activation/3rd level report/
bash make_3rd_level_inclusion_report.sh
```

---



### 6. gPPI (`gPPI_code/FSL_implementation/`)

**Purpose:** Generalized psychophysiological interaction (gPPI) with **FFA** and **LOC** seeds. dAT-seen, AT-seen-go, and AT-seen-no-go all send **cope 4** (`ppi_pref_gt_nonpref`) to the group level for both seeds. Implemented model: `gPPI_code/FSL_implementation/gPPI_analyses_description/gPPI_run.md`. Preregistration snapshot (not rewritten to match the code): `gPPI_planned.md`.

Pipelines are organized by task condition under `gPPI_code/FSL_implementation/`: **dAT-seen** (task-VG), **AT-seen-go** (task-Replay Hits), **AT-seen-no-go** (task-Replay Correctrejects), plus a cross-condition **conjunction** (§6d).

**Extra dependencies:** Event files from §1; seed masks in `gppi_seeds/` (Experiment 1); fMRIPrep MNI BOLD (§2); EVC ROIs from §3 (optional follow-up only). Subjects: `SYNCHRONY_min_seen == TRUE`.

#### 6a. dAT-seen (`gPPI_code/FSL_implementation/dAT-seen/`)

FSL gPPI for **dAT-seen** (task-VG, runs 1–8): one 1st-level model per seed with `probedSeenFace`, `probedSeenObject`, the seed timecourse, `ppi_probedSeenFace`, `ppi_probedSeenObject`, and remaining trial types as nuisances (including `probedUnseenFace`; `probedCorrectrejectNone` is implicit baseline). Group maps are **cope 4** (`ppi_pref_gt_nonpref`: FFA = face−object PPI; LOC = object−face PPI). 3rd-level FEAT tests both tails as separate one-sided contrasts at the same cluster-forming z ≥ 3.1 and cluster *p* < 0.05 (`thresh_zstat1` = positive group mean; `thresh_zstat2` = negative). FEAT outputs go under `fslFeat/gPPI_dAT-seen/`.

A run is included only if both psych EVs have real events. 07 will not pool a leftover `.feat` unless 03 still has a current 1st-level FSF for that run.

Reset with `00_reset_for_rerun.sh` before a full re-run, then 01–14 (include 02 if you passed `--with-timecourses`). FEAT will not overwrite completed directories. Seed timecourses must be regenerated (`--with-timecourses`): 02 drops the same 3 dummy volumes as `fmri(ndelete)` before `fslmeants`. Official `gPPI_code/FSL_implementation/dAT-seen/` and `gPPI_code/FSL_implementation/no_slurm/dAT-seen/` write the same `task-VG` files under `derivatives/gppi_timecourse/`; 02 flock-serializes overlapping jobs. Do not run `00_reset_for_rerun.sh --with-timecourses` in one copy while the other is still extracting.

```bash
cd "${CODE_PATH}/gPPI_code/FSL_implementation/dAT-seen"

bash 00_reset_for_rerun.sh            # dry-run
bash 00_reset_for_rerun.sh --with-timecourses --execute
bash 01_create_ev_files.sh          # L/R probed-seen → *_probedSeenFace.txt, *_probedSeenObject.txt
bash 02_make_timecourse_files.sh    # VG-run seed timecourses (npts − 3 rows)
bash 03_make_fsf_files.sh           # → dAT-seen/fsf_files/{sub_code}/*.fsf
bash 04_run_PPI_1st_level.sh        # → fslFeat/gPPI_dAT-seen/sub-{code}/*.feat
bash 05_create_identity_reg_for_2nd_lvl.sh
bash 06_make_fsf_files_2ndlevel.sh
bash 07_run_PPI_2nd_level_VG.sh     # → fslFeat/gPPI_dAT-seen/sub-{code}/*_analysis-2ndGLM_*.gfeat
bash 08_create_identity_reg_for_3rd_lvl.sh
bash 09_make_fsf_files_3rdlevel.sh  # 2nd-level cope 4 (both seeds)
bash 10_run_PPI_3rd_level.sh        # → fslFeat/gPPI_dAT-seen/group/*.gfeat
bash 11_average_gppi_in_evc.sh      # wrapper → derivatives/gppi/gppi_dAT-seen_evc_*
bash run_stats_evc_table.sh         # one-sample FFA, LOC, and (FFA+LOC)/2 EVC zstat vs 0
python3 12_gppi_group_analysis_BF.py   # → derivatives/bf/dAT-seen/ (desc-cope4.gfeat)
python3 13_gppi_group_level_tables_BF.py
python3 14_gppi_group_level_tables_freq.py  # cluster-corrected voxel counts → derivatives/gppi/dAT-seen/

bash make_3rd_level_inclusion_report.sh
bash inspect_2nd_level_for_3rd.sh
bash run_copy_gppi_2nd_lvl_for_evc.sh   # → derivatives/gppi/dAT-seen/2nd_lvl/
```

Steps **12–13** convert group FEAT one-sample t-maps to JZS Bayes Factors (Pingouin) and summarize `% voxels with BF > 3` per theory ROI (GNW / IIT). Step **14** counts cluster-corrected 3rd-level voxels (`thresh_zstat1` / `thresh_zstat2`) in the same ROIs (needs 10, not 12). Override paths with `$BIDS_ROOT` / `$MASKS_PATH` if needed.

#### 6b. AT-seen-go (`gPPI_code/FSL_implementation/AT-seen-go/`)

FSL gPPI for **AT-seen-go** (task-Replay Hits, runs 1–4): one 1st-level model per seed with `HitFace`, `HitObject`, the seed timecourse, `ppi_HitFace`, `ppi_HitObject`, and remaining trial types as nuisances. Group maps are **cope 4** (`ppi_pref_gt_nonpref`: FFA = face−object PPI; LOC = object−face PPI). 3rd-level FEAT tests both tails as separate one-sided contrasts at the same cluster-forming z ≥ 3.1 and cluster *p* < 0.05 (`thresh_zstat1` = positive group mean; `thresh_zstat2` = negative). FEAT outputs go under `fslFeat/gPPI_AT-seen-go/`.

A run is included only if both psych EVs have real events, so go and no-go can drop different runs and have different group N. Compare each pipeline’s `job_files/run_PPI_2nd_level/included_runs_report.txt`. 07 will not pool a leftover `.feat` unless 03 still has a current 1st-level FSF for that run.

Reset with `00_reset_for_rerun.sh` before a full re-run, then 01–14 (include 02 if you passed `--with-timecourses`). FEAT will not overwrite completed directories. Seed timecourses must be regenerated (`--with-timecourses`): 02 drops the same 3 dummy volumes as `fmri(ndelete)` before `fslmeants` (fMRIPrep keeps those volumes in `desc-preproc_bold`). Replay go and no-go write the same files under `derivatives/gppi_timecourse/`; 02 flock-serializes overlapping jobs. Do not run `00_reset_for_rerun.sh --with-timecourses` in one pipeline while the other is still extracting.

```bash
cd "${CODE_PATH}/gPPI_code/FSL_implementation/AT-seen-go"

bash 00_reset_for_rerun.sh            # dry-run
bash 00_reset_for_rerun.sh --with-timecourses --execute
bash 01_create_ev_files.sh          # L/R Hits → *_HitFace.txt, *_HitObject.txt
bash 02_make_timecourse_files.sh    # Replay-run seed timecourses (npts − 3 rows)
bash 03_make_fsf_files.sh
bash 04_run_PPI_1st_level.sh
bash 05_create_identity_reg_for_2nd_lvl.sh
bash 06_make_fsf_files_2ndlevel.sh
bash 07_run_PPI_2nd_level_Replay.sh
bash 08_create_identity_reg_for_3rd_lvl.sh
bash 09_make_fsf_files_3rdlevel.sh
bash 10_run_PPI_3rd_level.sh
bash 11_average_gppi_in_evc.sh      # wrapper → derivatives/gppi/gppi_AT-seen-go_evc_*
bash run_stats_evc_table.sh         # one-sample FFA, LOC, and (FFA+LOC)/2 EVC zstat vs 0
python3 12_gppi_group_analysis_BF.py   # → derivatives/bf/AT-seen-go/ (desc-cope4.gfeat)
python3 13_gppi_group_level_tables_BF.py
python3 14_gppi_group_level_tables_freq.py  # cluster-corrected voxel counts → derivatives/gppi/AT-seen-go/

bash make_3rd_level_inclusion_report.sh
bash inspect_2nd_level_for_3rd.sh
bash run_copy_gppi_2nd_lvl_for_evc.sh
```

#### 6c. AT-seen-no-go (`gPPI_code/FSL_implementation/AT-seen-no-go/`)

Same FSL gPPI as §6b, for **AT-seen-no-go** (task-Replay Correctrejects, runs 1–4): one 1st-level model per seed with `CorrectrejectFace`, `CorrectrejectObject`, the seed timecourse, `ppi_CorrectrejectFace`, `ppi_CorrectrejectObject`, and remaining trial types (including Hits) as nuisances. Group maps are **cope 4** (`ppi_pref_gt_nonpref`: FFA = face−object PPI; LOC = object−face PPI). 3rd-level FEAT tests both tails as separate one-sided contrasts at the same cluster-forming z ≥ 3.1 and cluster *p* < 0.05 (`thresh_zstat1` = positive group mean; `thresh_zstat2` = negative). FEAT outputs go under `fslFeat/gPPI_AT-seen-no-go/`.

A run is included only if both psych EVs have real events, so go and no-go can drop different runs and have different group N. Compare each pipeline’s `job_files/run_PPI_2nd_level/included_runs_report.txt`. 07 will not pool a leftover `.feat` unless 03 still has a current 1st-level FSF for that run. The §6d conjunction intersects cluster maps from those (possibly different) subject/run subsets.

Reset with `00_reset_for_rerun.sh` before a full re-run, then 01–14 (include 02 if you passed `--with-timecourses`). FEAT will not overwrite completed directories. Replay seed timecourses are shared with AT-seen-go (`derivatives/gppi_timecourse`); pass `--with-timecourses` so 02 re-extracts after dropping dummy volumes. 02 flock-serializes overlapping jobs. Do not run `00_reset_for_rerun.sh --with-timecourses` while the other pipeline’s 02 is still extracting.

```bash
cd "${CODE_PATH}/gPPI_code/FSL_implementation/AT-seen-no-go"

bash 00_reset_for_rerun.sh            # dry-run
bash 00_reset_for_rerun.sh --execute  # keep shared Replay timecourses unless --with-timecourses
bash 01_create_ev_files.sh          # L/R Correctrejects → *_CorrectrejectFace.txt, *_CorrectrejectObject.txt
bash 02_make_timecourse_files.sh    # Replay-run seed timecourses (npts − 3; shared with AT-seen-go)
bash 03_make_fsf_files.sh
bash 04_run_PPI_1st_level.sh
bash 05_create_identity_reg_for_2nd_lvl.sh
bash 06_make_fsf_files_2ndlevel.sh
bash 07_run_PPI_2nd_level_Replay.sh
bash 08_create_identity_reg_for_3rd_lvl.sh
bash 09_make_fsf_files_3rdlevel.sh
bash 10_run_PPI_3rd_level.sh
bash 11_average_gppi_in_evc.sh      # wrapper → derivatives/gppi/gppi_AT-seen-no-go_evc_*
bash run_stats_evc_table.sh         # one-sample FFA, LOC, and (FFA+LOC)/2 EVC zstat vs 0
python3 12_gppi_group_analysis_BF.py   # → derivatives/bf/AT-seen-no-go/ (desc-cope4.gfeat)
python3 13_gppi_group_level_tables_BF.py
python3 14_gppi_group_level_tables_freq.py  # cluster-corrected voxel counts → derivatives/gppi/AT-seen-no-go/

bash make_3rd_level_inclusion_report.sh
bash inspect_2nd_level_for_3rd.sh
bash run_copy_gppi_2nd_lvl_for_evc.sh
```

#### 6d. Conjunction (`gPPI_code/FSL_implementation/gPPI_conjunction_analysis/`)

**Descriptive conjunction** of cluster-thresholded group PPI maps across **dAT-seen ∩ AT-seen-go ∩ AT-seen-no-go** (prereg: similar regions across all three seen conditions; FFA and LOC seeds separately). Inputs are each pipeline’s 3rd-level `thresh_zstat1.nii.gz` (GRF: forming z ≥ 3.1, cluster *p* < 0.05).

```bash
cd "${CODE_PATH}/gPPI_code/FSL_implementation/gPPI_conjunction_analysis"

# After 3rd-level FEAT for all three conditions:
bash run_gPPI_conjunction.sh
# → derivatives/gppi/conjunction/gppi_conjunction_{FFA,LOC}_dAT-seen_AT-seen-go_AT-seen-no-go.nii.gz
# → derivatives/gppi/conjunction/gppi_conjunction_{FFA,LOC}_overlap_count.nii.gz
# → derivatives/gppi/conjunction/gppi_conjunction_{FFA,LOC}_summary.csv
```

---



### 7. FIR (`FIR/`)

**Purpose:** Finite impulse response (FIR) models for seen vs unseen probes; 2nd/3rd-level FEAT and ROI averaging in FFA/LOC.

**Extra dependencies:** Event files from §1; FFA/LOC seed masks (`gppi_seeds/`). Subjects: `BASELINE_min_seen_unseen == TRUE`.

```bash
cd "${CODE_PATH}/FIR"

# 1. Input: per-trial EV files → Output: FIR/*_probed{Seen,Unseen}_Shifted.txt
bash 01_create_ev_files.sh

# 2. Input: FIR templates, shifted EVs → Output: FIR/fsf_files/1st_level/*.fsf
bash 02_make_fsf_files.sh

# 3. Input: 1st-level FSFs → Output: fslFeat/FIR/sub-{code}/*_analysis-1stGLM_FIR*.feat
bash 03_run_FIR_1st_level.sh

# 4. Input: 1st-level .feat → Output: dummy reg/ per run
bash 04_create_identity_reg_for_2nd_lvl.sh

# 5. Input: 1st-level FEAT → Output: FIR/fsf_files/2nd_level/*.fsf
bash 05_make_fsf_files_2nd_lvl.sh

# 6. Input: 2nd-level FSFs → Output: fslFeat/FIR/sub-{code}/*_analysis-2ndGLM_FIR.gfeat
bash 06_run_FIR_2nd_level_VG.sh

# 7. Input: 2nd-level .gfeat → Output: dummy reg/ at 2nd-level roots (3rd-level inputtype 1)
bash 07_create_identity_reg_for_3rd_lvl.sh

# 8. Input: 2nd-level copes 1–42 → Output: FIR/fsf_files/group/*.fsf
bash 08_make_fsf_files_3rdlevel.sh

# 9. Input: 3rd-level FSFs → Output: fslFeat/FIR/group/*.gfeat
bash 09_run_FIR_3rd_level.sh

# 10. Input: 2nd-level .gfeat, seed masks → Output: derivatives/fir/*.csv
#     (can run after step 6; 3rd level not required)
bash 10_average_FIR_in_FFA_and_LOC.sh
```

**Optional reports**

```bash
bash make_fir_roi_inclusion_report.sh
bash make_fir_3rd_level_inclusion_report.sh
```

---



### 8. Decoding (`decoding/`)

**Purpose:** Trial-level beta-series extraction (nibetaseries), ROI and searchlight decoding, group inference, RSA, and plotting.

**Extra dependencies:** fMRIPrep derivatives (§2); nibetaseries (≥ 0.6), Nilearn, MNE-Python, scikit-learn, Singularity; BIDS events from §1; ROI definitions.

```bash
cd "${CODE_PATH}/decoding"

# 1. Beta-series extraction
#    Input: fMRIPrep BOLD, events → Output: derivatives/nibetaseries/
sbatch exp2_nibetaseries_eye_noSD193.sh   # with eye-tracking (excl. SD193)
sbatch exp2_nibetaseries_no_eye.sh        # subjects without eye-tracking

# 2. ROI decoding (subject-level; examples)
sbatch Exp2_roi_category.sh --condition=seen-seen --vg_or_replay=VG-Replay
sbatch Exp2_roi_location.sh --condition=seen-seen --vg_or_replay=VG-Replay
sbatch Exp2_roi_location_subsample.sh --condition=seen

# 3. ROI group-level stats
python Exp2_roi_generalization_group.py
python Exp2_roi_subsample_group.py
python Exp2_roi_subsampleDiff_group.py

# 4. Searchlight decoding (subject-level; examples)
python Exp2_searchlight_category_callSlurm.py --condition seen --vg_or_replay Replay
python Exp2_searchlight_location_subsample_callSlurm.py --condition seen

# 5. Searchlight group-level (examples)
sbatch Exp2_searchlight_group.sh --decoding_problem=category --condition=seen --vg_or_replay=Replay
sbatch Exp2_searchlight_subsample_group.sh --decoding_problem=location --condition=unseen

# 6. RSA — Replay (examples)
python Exp2_searchlight_RSA_Replay_category_callSlurm.py
sbatch Exp2_searchlight_RSA_Replay_group.sh --decoding_problem=category

# 7. Visualization
python Exp2_roi_plots.py
python Exp2_roi_plots_subsample.py
python Exp2_searchlight_plots.py
```

**Full script list, parameters, and additional example commands:** see [decoding/readme.md](decoding/readme.md).

---



## Sample data and demo

Four subjects (two per site) are available as a BIDS sample dataset so you can try the FEAT-side pipelines (§3–§7) without the full cohort. **Decoding (§8) is not part of this demo.**

### 1. Download and place the data

1. Download the Exp 2 fMRI sample data from [https://www.arc-cogitate.com/data-user](https://www.arc-cogitate.com/data-user) (data-user agreement required).
2. Extract it as `{this repo}/fMRI/data_demo/` (gitignored). You should see `participants.tsv`, `sub-CC102/`, `sub-CC202/`, `sub-CD101/`, `sub-CD199/`, with session folders named `ses-2`.

### 2. Activate demo mode

```bash
cd /path/to/cogitate-msp2/fMRI
source demo_setup.sh
```

This sets `DEMO=1`, `BIDS_ROOT` → `./data_demo`, `CODE_PATH` → this `fMRI/` tree, and `SUBJECT_CSV` → `ses-v2-analysis-subs-fmri_demo.csv` (built from `participants.tsv`, all inclusion flags `TRUE`). It also creates **`ses-V2` filename aliases** (symlinks) for each subject’s `ses-2` tree so existing pipeline paths that expect `ses-V2` keep working. Re-run `demo_setup.sh` after fMRIPrep so derivative `ses-2` trees are aliased as well.

### 3. Preprocessing (fMRIPrep)

The demo pack is BIDS-converted raw data (including `events.tsv`). **fMRIPrep is required for the full pipeline as well as the demo** — see [2. Preprocessing (fMRIPrep)](#2-preprocessing-fmriprep) in the Analysis Pipeline. Point the same command at `${BIDS_ROOT}` (after `source demo_setup.sh`):

```bash
module purge
module load fmriprep/20.2.3
cd "${BIDS_ROOT}/.."   # parent of the bids root (here: fMRI/)
fmriprep_sub.py "${BIDS_ROOT}" -w ./scratch/fmriprep_workdir --time 80 --mem_mb 30000 -n 6 \
  -a " --ignore sbref slicetiming --output-spaces T1w MNI152NLin2009cAsym"
```

Then refresh demo session aliases for the new derivatives:

```bash
source demo_setup.sh   # refresh ses-V2 aliases for fmriprep/freesurfer outputs
```

### 4. Event files and confounds (skip Analysis Pipeline §1)

Demo `events.tsv` files are already present, so you can **skip** raw-log extraction (§1). Do **not** require `RAW_DIR` behavioural logs for the demo:

```bash
python3 demo_make_ev_from_bids.py
python3 glm/01_create_confound_regressor_ev_file.py
```

For EVC localizer EVs/confounds you can also use `EVC/02_create_regressor_txt_files.py` after fMRIPrep (events already in BIDS).

### 5. Run analysis steps §3–§7

With demo mode still active in your shell, follow the same commands as in Analysis Pipeline sections **3–7** above (EVC, glm 1st-level, activation, gPPI, FIR). Subject filters use the demo CSV, so all four sample subjects are included.

**Notes / gaps**

- **gPPI seeds** (`derivatives/gppi_seeds/`) come from Experiment 1 and are not in the raw demo pack. Supply FFA/LOC seed masks in the expected layout, or skip seed-dependent gPPI steps.
- Optional MRIQC is not required for the demo walkthrough.
- Group-level (3rd-level) FEAT with N=4 is for pipeline testing only, not scientific inference.

---



## Repository layout

```
fMRI/
├── README.md                # This file
├── hpc_commands.md          # SLURM cheat sheet
├── hpc_no_scheduler.md      # Wish / fat-node FEAT concurrency
├── demo_setup.sh            # Sample-data demo: DEMO=1, paths, ses-V2 aliases
├── demo_paths.sh            # Shared BIDS_ROOT / CODE_PATH defaults (shell)
├── demo_paths.py            # Same for Python scripts
├── demo_make_ev_from_bids.py
├── ses-v2-analysis-subs-fmri.csv
├── ses-v2-analysis-subs-fmri_demo.csv
├── logfiles_and_checks/     # Behavioural log extraction and QC
├── EVC/                     # EVC localizer → V1/V2 ROIs (no_slurm/ for Wish)
├── glm/                     # Shared VG 1st-level GLM + FEAT QC
├── activation/              # Seen vs unseen face/object GLM
├── gPPI_code/               # FFA/LOC psychophysiological interaction
│   ├── stats_evc_table.py   # one-sample tests of EVC ROI mean z-stats
│   └── FSL_implementation/
│       ├── dAT-seen/        # dAT-seen (task-VG) gPPI pipeline
│       ├── AT-seen-go/      # AT-seen-go (task-Replay Hits) gPPI pipeline
│       ├── AT-seen-no-go/   # AT-seen-no-go (task-Replay Correctreject) gPPI
│       ├── no_slurm/        # Wish copies (same BIDS outputs; local xargs)
│       ├── gPPI_conjunction_analysis/  # descriptive 3-condition conjunction
│       └── gPPI_analyses_description/  # local notes (gitignored)
├── FIR/                     # FIR timecourse models
├── decoding/                # nibetaseries decoding (see decoding/readme.md)
├── MNI_standard_space/      # Reference templates
├── generate_final_report.py
├── delete_identity_reg.py
└── delete_fslfeat_derivatives.py
```

---



## Notes

- Scripts use **absolute cluster paths** by default; override with `BIDS_ROOT` and `CODE_PATH`, or `source demo_setup.sh` for the sample-data demo.
- SLURM submission scripts skip work when a `.run` marker already exists; use `--force` where supported to resubmit.
- Subject inclusion differs by analysis (`SYNCHRONY_min_seen`, `BASELINE_min_seen_unseen`, `ACTIVATION_min_*`, etc.) — see `ses-v2-analysis-subs-fmri.csv` and each pipeline’s filter column. Demo mode uses `ses-v2-analysis-subs-fmri_demo.csv`.

