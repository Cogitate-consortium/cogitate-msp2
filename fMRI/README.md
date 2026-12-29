# fMRI Experiment 2 — Analysis Pipeline

Code for COGITATE fMRI Experiment 2 (ses-V2): logfile → BIDS events, **fMRIPrep** preprocessing, FEAT analyses (activation and FIR), [SPM/PPPI gPPI](#6-gppi), EVC localizer ROIs, and decoding.

Run pipelines **in the order listed under [Analysis Pipeline](#analysis-pipeline)**. Later steps depend on outputs from earlier ones: create BIDS **`events.tsv`** from behavioural logs ([§1](#1-logfiles-and-checks-logfiles_and_checks)), then run **fMRIPrep** ([§2](#2-preprocessing-fmriprep)) before any FEAT analysis.

---

## System requirements

### Operating systems

- **Linux** (Bash, with or without SLURM). On hosts without a scheduler such as Wish, use `gPPI_code/no_slurm/` for SPM/PPPI and `EVC/no_slurm/` for EVC.

### Software dependencies

| Component | Role | Version / notes |
| --------- | ---- | --------------- |
| **SLURM** | Job submission (`sbatch`, job arrays) | Official pipelines; skip if using `no_slurm/` copies |
| **Bash** | Pipeline wrapper scripts | Standard Linux bash |
| **Python** | Most analysis scripts | **≥ 3.7**; **≥ 3.10** for SPM/PPPI gPPI |
| **MATLAB** | gPPI participant models (§6) | Licensed MATLAB, SPM12 for the task GLM, SPM8 with PPPIv13 for gPPI |
| **FSL** | FEAT / `fslmeants` / `fslstats` / `fslmaths` | **6.x** (see tested versions) |
| **fMRIPrep** | BOLD/anat preprocessing (required before FEAT) | **20.2.3** (see Analysis Pipeline §2) |
| **FreeSurfer** | License for fMRIPrep; CLI tools for EVC masks (§3) | **6.x** (see Installation) |
| **ANTs** | EVC ROI construction (§3) | **2.3.x** |
| **Singularity** | Decoding beta-series container runtime (§8) | Required for nibetaseries jobs |
| **nibetaseries** | Trial-level beta-series (§8) | **≥ 0.6.0** |

**Python packages (core pipelines):** `numpy`, `pandas`

**Python packages (gPPI, §6):** `numpy`, `pandas`, `scipy`, `nibabel`, `nilearn` (tested with 0.12.1), `joblib`.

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
- A **multi-core Linux HPC with SLURM** is the intended environment for cohort-scale FEAT and decoding. For SPM/PPPI on Wish, check available memory, scratch space and MATLAB licenses before running [§6](#6-gppi). The local launcher defaults to six concurrent participants.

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
6. **Python packages** (core, gPPI and decoding):
   ```bash
   python3 -m pip install numpy pandas scipy nibabel
   # Additional packages for SPM/PPPI gPPI (Python 3.10+):
   python3 -m pip install nilearn==0.12.1 joblib
   # decoding (see decoding/readme.md for full list):
   # pip install scikit-learn scipy nilearn mne matplotlib
   ```
7. **Decoding / nibetaseries** — [nibetaseries docs](https://nibetaseries.readthedocs.io/en/stable/) and [Singularity](https://docs.sylabs.io/guides/latest/user-guide/); on HPC often `module load nibetaseries/0.6.0`.
8. **SPM/PPPI gPPI** — install SPM12 and SPM8 in separate directories. Set `PPPI_DIR` to the directory containing `createVec.m`, `defContrasts.m` and `PPPIv13/PPPI.m`. Each stage starts a fresh MATLAB process with the required SPM version. See [§6](#6-gppi) for paths and commands.

**Typical install time on a normal desktop:** cloning the repo and installing the Python packages above usually takes **about 5–15 minutes**. Installing fMRIPrep (plus a FreeSurfer license), FSL, FreeSurfer tools for EVC, and/or ANTs from scratch is longer (often **30 minutes to a few hours**, depending on download speed); follow the linked guides.

---

## Upstream data (not produced by this repo)


| Resource                   | Default path                                            |
| -------------------------- | ------------------------------------------------------- |
| BIDS dataset               | `/mnt/beegfs/XNAT/COGITATE/fMRI/phase_2/processed/bids` |
| Raw behavioural log files  | `{RAW_DIR}` (see logfiles script)                       |
| FFA/LOC seed masks (Exp 1) | `{BIDS_ROOT}/derivatives/gppi_seeds/sub-{code}/`        |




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
| `{BIDS_ROOT}/derivatives/spm_gppi/<analysis>/` | SPM/PPPI preflight, participant fits, QC, logs, Nilearn group maps and optional EVC tables |
| `{BIDS_ROOT}/derivatives/fslFeat/`             | FEAT outputs (`activation/`, `FIR/`, `EVC/`) |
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

Aggregates 3rd-level FEAT inclusion and failure reports. For SPM/PPPI, use the participant checkpoints and group dry run in [§6](#6-gppi).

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

- `{BIDS_ROOT}/sub-{code}/ses-V2/func/sub-{code}_ses-V2_task-{VG|Replay}_run-{N}_events.tsv`
- `{BIDS_ROOT}/derivatives/regressoreventfiles/sub-{code}/ses-V2/*_EV.txt`
- `{BIDS_ROOT}/derivatives/exclude/new/logfilechecks/ses-V2/sub-{code}_ses-mri02_errorFlags.csv` (when warnings are present)

---

### 2. Preprocessing (fMRIPrep)

**fMRIPrep is a required step of this pipeline** (full dataset and demo). SPM/PPPI gPPI, FEAT analyses and decoding use preprocessed BOLD under `{BIDS_ROOT}/derivatives/fmriprep`. Analyses requiring FreeSurfer derivatives expect them under `{BIDS_ROOT}/derivatives/freesurfer`.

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

**Shared helper:** `glm/identity_reg_for_2nd_lvl.sh` — creates dummy `reg/` in 1st-level `.feat` dirs for activation and FIR before 2nd level. SPM/PPPI gPPI requires only the confound-generation step above.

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



### 6. gPPI

Use **SPM12 → SPM8/PPPIv13 → Nilearn** for the three FFA and LOC analyses. Choose one analysis at a time. The commands below are identical apart from the analysis name:

- [dAT-seen](gPPI_code/dAT-seen/README.md): VG runs 1–8, probed seen faces vs objects.
- [AT-seen-go](gPPI_code/AT-seen-go/README.md): Replay runs 1–4, face vs object hits.
- [AT-seen-no-go](gPPI_code/AT-seen-no-go/README.md): Replay runs 1–4, face vs object correct rejections.

The primary contrast is **face minus object for both seeds**. LOC also has sign-reversed `object_minus_face_exp2_*` files for comparison, not a second statistical test.

#### Required inputs

The launcher selects `SYNCHRONY_min_seen=TRUE` from [ses-v2-analysis-subs-fmri.csv](ses-v2-analysis-subs-fmri.csv). For each participant it needs:

- Unsmoothed fMRIPrep BOLD in `MNI152NLin2009cAsym` (§2) and matching bilateral Experiment 1 FFA and LOC masks under `derivatives/gppi_seeds/sub-<code>/`. See [exact filenames and grid requirements](gPPI_code/dAT-seen/README.md#required-inputs).
- Left and right `*_EV.txt` files from §1 for each modeled condition, and `confound_event_files/*_confounds.txt` from [§4 step 1](glm/01_create_confound_regressor_ev_file.py) with 24 motion terms, CSF and white matter. These files already account for the first three volumes. Do not shift onsets or trim confounds again.

#### Choose a launcher and configure the environment

**Wish (no scheduler):** start a persistent shell with `tmux new -s gppi` if needed. Inside that shell, activate the Python environment and set the paths. This example uses the full cohort, not the demo or pilot CSV.

```bash
cd ~/cogitate-msp2/fMRI
module load cogitate_fmri
module load spm/12
export CODE_PATH="$PWD"
export BIDS_ROOT=/wishData/cogitate-data/fMRI/bids
export MATLAB_BIN="$(command -v matlab)"
export SPM12_DIR=/wishData/apps/spm/spm12
export SPM8_DIR="$HOME/matlab/spm8"
export PPPI_DIR="$SPM8_DIR/toolbox/PPPI"
export SUBJECT_CSV="$CODE_PATH/ses-v2-analysis-subs-fmri.csv"

analysis=dAT-seen  # or AT-seen-go or AT-seen-no-go
run="$CODE_PATH/gPPI_code/no_slurm/$analysis/run_gppi.sh"
out="$BIDS_ROOT/derivatives/spm_gppi/$analysis"
df -h /dev/shm "$BIDS_ROOT"
free -h
```

The [Wish defaults](gPPI_code/no_slurm/wish_defaults.sh) are `GPPI_NJOBS=6` participants, `GPPI_GROUP_NJOBS=8` permutation workers, `GPPI_SCRATCH_ROOT=/dev/shm`, `GPPI_SCRATCH_RESERVE_GIB=25`, `GPPI_RAM_RESERVE_GIB=50` and `GPPI_KEEP_SCRATCH=0`. Exported values override them. [RAM scratch](gPPI_code/dAT-seen/README.md#ram-based-scratch) uses shared memory for temporary BOLD volumes only. If not permitted, set `export GPPI_SCRATCH_ROOT=/tmp` before launching. Models and QC stay on permanent storage.

When scratch space or RAM is temporarily insufficient, each Wish worker waits and retries every 30 seconds for up to one hour (`GPPI_SCRATCH_WAIT_SECONDS=3600`). Set this to `0` to fail immediately.

**SLURM:** set the same analysis, cohort and tool paths for your cluster, then use `run="$CODE_PATH/gPPI_code/$analysis/run_gppi.sh"` instead. Do not source the Wish defaults. SLURM submits one job per usable participant and a separate group job; `GPPI_GROUP_NJOBS` defaults to 1 and sets the group CPU request. Scratch defaults to `SLURM_TMPDIR` when available, otherwise `/tmp`. Do not run both launchers against the same analysis concurrently.

#### Preflight and participant fits

Run each block separately. For a new installation, first complete the [single-participant smoke test](gPPI_code/dAT-seen/README.md#wish-one-participant-smoke-test). The [six-participant Wish pilot](gPPI_code/no_slurm/dAT-seen/pilot6.md) is optional.

```bash
set -o pipefail
bash "$run" preflight | tee "$HOME/gppi_${analysis}_preflight.log"
```

Review `preflight/sub-*.json` under the analysis output directory for retained runs, trial counts, excluded runs and seed errors. Each retained run needs at least four trials in both target categories and valid timing. Missing or incompatible masks exclude the affected seed. Participants with no usable runs or no usable seeds are not queued. The number of preflight records is **not** the group sample size.

```bash
bash "$run" subjects
```

On Wish this runs in the foreground. On SLURM wait for the submitted jobs to finish. To monitor the full cohort from another Wish terminal, activate the same Python environment and select the same analysis and paths:

```bash
cd ~/cogitate-msp2/fMRI
export BIDS_ROOT=/wishData/cogitate-data/fMRI/bids
export SUBJECT_CSV="$PWD/ses-v2-analysis-subs-fmri.csv"
analysis=dAT-seen  # or AT-seen-go or AT-seen-no-go
watch -n 30 -x bash "gPPI_code/no_slurm/$analysis/run_gppi.sh" monitor
```

The monitor separates pending participants, workers waiting for scratch, active fits and failures. It reads preflight records, `admission.json` and `current.json`; it does not verify fit signatures or reconstruct earlier errors from logs. Ctrl+C stops the monitor only. For individual progress inspect `logs/sub-<code>.log` and the `work` directory in `sub-<code>/current.json` (`glm.log`, `FFA.log`, `LOC.log`, and each seed's `qc.json`).

Rerunning `subjects` reuses matching completed fits. For a failed PPPI stage, [check whether the fitted GLM can be resumed](gPPI_code/dAT-seen/README.md#retry-pppi-from-a-fitted-glm) **before** starting a new attempt or [clearing failed scratch](gPPI_code/dAT-seen/README.md#clear-failed-scratch). `bash "$run" cleanup-failed` previews only. Successful fits with both seeds release temporary scans by default.

#### Inspect participant stability and trial counts

After participant fitting, run [the stability audit](gPPI_code/inspect_gppi_stability.py) from `fMRI`. It scans all three analyses, or use `--analysis dAT-seen` for one. No group results, MATLAB, or temporary BOLD scans are needed. Participant fits are inspected with 10 parallel workers; override with `--n-jobs`.

```bash
python3 gPPI_code/inspect_gppi_stability.py --bids-root "$BIDS_ROOT"
```

Reports are in `derivatives/spm_gppi/stability_qc/all/` (or the analysis name instead of `all`; override with `--out-dir`). The audit uses the current `preflight/sub-*.json` record when it exists. Participants with no usable runs or seeds stay excluded even if an older `current.json` remains. A completed fit is assessed only when its `inputs.json` matches that preflight record; otherwise the status is an error. Preflight records supply counts for participants without a fit. Review `status` in `subjects.tsv` first: errors are reported separately from scientific exclusions and cause a nonzero exit. Only assessed fits enter the summaries.

- `subjects.tsv`: one row per analysis, participant and seed. Check `flagged`, its three `high_` indicators, and the run and category with the largest variance inflation factor (VIF).
- `runs.tsv`: original run numbers, trial counts, exclusion reasons, and per-run face and object PPI estimates summarized by absolute 99th percentiles, VIFs and variance factors. Blank counts mean unavailable, not zero. `min_trials` is the smaller target count: probed seen faces/objects for dAT, hits for go, correct rejections for no-go.
- `by_trial_count.tsv`: how often runs are flagged at each observed `min_trials`, by analysis and seed. Runs within a participant are not independent.
- `sensitivity.tsv`: simulated participant contrasts for minimums of 1–10 trials **in each target category per run** (`--max-min-trials`). The audit verifies the original contrast image and variance factor, then averages the retained session differences with equal weights and recomputes the variance factor using the fitted SPM covariance. No remaining runs means no estimate.
- `thresholds.tsv`: compare `flagged`, `cleared` (still retained), `flagged_lost` (no runs left), `newly_flagged`, and participant and run losses. `under_five_total` counts retained participants below five total trials in either category; this is a warning, not a simulation of PPPI's `MinEvents` checks.

`flagged` is a **review flag**, not an exclusion rule. Defaults are a target PPI VIF ≥ 100 in any retained run (`--vif-limit`), a contrast variance factor ≥ 100 times the baseline median, or a 99th percentile of absolute face-minus-object estimates inside the fitted mask ≥ 10 times the baseline median. `--fold` sets the magnitude multiplier (default 10) and its square sets the variance multiplier. VIF uses the filtered, whitened design; variance factors use `SPM.xX.Bcov` without the voxel residual variance. Medians are separate for each analysis, seed and level (runs vs participant fits) and stay fixed across minimums. `settings.json` records the options.

When an individual EVC mask is available, `evc_mean` uses the preferred-category sign within its overlap with the fitted mask. `high_abs_evc` compares the absolute mean to the same fold multiplier times its baseline median; it does not drive `flagged`. Check `evc_voxels` and `evc_note` for missing coverage.

Compare the smallest minimums that reduce instability while preserving enough participants and runs. These are sensitivity estimates from an unchanged model, not a refit or proof that sparse trials caused every outlier. Confirm a chosen rule by refitting before inference. The audit does not change the pipeline's inclusion rules.

#### Report participant mask coverage

After participant fitting, list how much of each seed's analysis volume every current PPPI mask covers:

```bash
python3 gPPI_code/report_gppi_coverage.py --bids-root "$BIDS_ROOT"
```

Use `--analysis dAT-seen` for one analysis. Reports go to `derivatives/spm_gppi/coverage_qc/all/` (or the analysis name; override with `--out-dir`). The script uses the current preflight record and the matching fitted `glm/PPI_<seed>_gPPI_300/mask.*`. Participants who are no longer eligible stay excluded even if an older `current.json` remains. A fit whose `inputs.json` differs from preflight is an error.

`percent_union` is 100 × this participant's mask voxels / voxels covered by at least one assessed participant for that analysis and seed. The printed list is sorted from the smallest coverage. `unique_loss` is the number of union voxels that only this participant fails to cover; dropping that participant would add those voxels to the intersection. `percent_intersection` is 100 when the participant contains the current intersection. Review `status` in `participants.tsv` first: errors cause a nonzero exit. `summary.tsv` has the union, intersection and intersection percent of the union for each analysis and seed.

This report does not change inclusion or group masking.

#### Group validation and inference

Return to the original shell after all participant jobs finish. Keep the same CSV, code and tool paths.

```bash
bash "$run" group --dry-run
```

Review the sample size and [mask coverage](gPPI_code/dAT-seen/README.md#group-mask-and-coverage) for each seed. As in MSP1, group inference uses the original PPPI contrasts and Nilearn's default mask derived from their mean. The dry run reports the size of that mask. Resolve failed or stale fits before proceeding. No permutations run during this check.

```bash
bash "$run" group
```

FFA and LOC run sequentially. Nilearn performs a two-sided, intercept-only test with 5,000 permutations per seed, cluster-forming p = 0.001 and cluster-size FWE p < 0.05. Keep the [effective permutation worker count](gPPI_code/dAT-seen/README.md#parallel-permutations) fixed for reproducibility.

`group/current.json` points to the last completed group attempt. Review `excluded.json` and `permutations.json` there. Each seed directory contains `included.tsv`, `group_mask.nii.gz`, `coverage_count.nii.gz`, `coverage_summary.json`, `face_minus_object_t.nii.gz`, `logp_max_size.nii.gz` and `face_minus_object_t_cluster_fwe05.nii.gz`.

Optional EVC table, after the participant fits and the EVC masks from §3:

```bash
python3 "$CODE_PATH/gPPI_code/average_gppi_in_evc.py" --analysis "$analysis" --bids-root "$BIDS_ROOT" --subject-csv "$SUBJECT_CSV"
```

This writes `gppi_<analysis>_evc_roi_means_con_SYNCHRONY_min_seen.csv` and an inclusion report under `derivatives/spm_gppi/<analysis>/`. FFA uses face minus object. LOC uses object minus face, matching the old preferred-category table. Rerun preflight after an inclusion change: participants with no usable runs or seeds, or with a fit that no longer matches preflight, are excluded from the table.

```bash
python3 "$CODE_PATH/gPPI_code/stats_evc_table.py" --analysis "$analysis" --bids-root "$BIDS_ROOT"
```

This tests the FFA, LOC and mean EVC contrast against zero and writes `gppi_<analysis>_evc_roi_con_stats_SYNCHRONY_min_seen.txt` beside the table.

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

- **gPPI seeds** (`derivatives/gppi_seeds/`) come from Experiment 1 and are not in the raw demo pack. Supply FFA/LOC seed masks in the expected layout, or skip gPPI. For §6 keep the demo `BIDS_ROOT`, `CODE_PATH` and `SUBJECT_CSV`; do not replace them with the production paths. Use the demo for pipeline testing only.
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
│   ├── dAT-seen/            # SPM/PPPI VG, shared workers and SLURM launcher
│   ├── AT-seen-go/          # SPM/PPPI Replay hits
│   ├── AT-seen-no-go/       # SPM/PPPI Replay correct rejections
│   ├── no_slurm/            # Wish launchers, defaults and optional dAT pilot
│   ├── pppi_group.py        # MSP1-style group mask and permutation settings
│   ├── pppi_scratch.py      # Scratch space and RAM checks
│   ├── inspect_gppi_stability.py  # Participant and run QC, trial minimums
│   ├── report_gppi_coverage.py    # Per-participant PPPI mask coverage
│   ├── cleanup_failed_scratch.py  # Verified failed-attempt cleanup
│   └── average_gppi_in_evc.py     # SPM/PPPI contrast means inside EVC masks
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

