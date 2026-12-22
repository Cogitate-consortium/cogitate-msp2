# Six-participant dAT-seen load test on Wish

Use this after the [single-participant smoke test](../../dAT-seen/README.md). The pilot runs six new participants concurrently with the normal dAT-seen workers. The full analysis can reuse successful fits if the inputs, code and tool paths still match. The pilot does not change the cohort CSV, rerun SC108 or run group permutations.

## 1. Start a persistent session

```bash
tmux new -s gppi_pilot6
```

Inside tmux:

```bash
cd ~/cogitate-msp2/fMRI
conda activate cogitate_fmri
module load spm/12
export CODE_PATH="$PWD"
export BIDS_ROOT=/wishData/cogitate-data/fMRI/bids
export MATLAB_BIN="$(command -v matlab)"
export SPM12_DIR=/wishData/apps/spm/spm12
export SPM8_DIR="$HOME/matlab/spm8"
export PPPI_DIR="$SPM8_DIR/toolbox/PPPI"
export GPPI_SCRATCH_ROOT=/tmp
pilot="$CODE_PATH/gPPI_code/no_slurm/dAT-seen/pilot6.sh"
```

Run [pilot6.sh](pilot6.sh) with `bash`, not `source`. It sets `GPPI_NJOBS=6`, `GPPI_SCRATCH_RESERVE_GIB=50`, `GPPI_KEEP_SCRATCH=0` and `SUBJECT_CSV` only for the pilot. Do not launch a second batch at the same time.

## 2. Select and review before launching

```bash
bash "$pilot" prepare
cat ~/gppi_pilot6.csv
less ~/gppi_pilot6.preflight.log
```

`prepare` does not start MATLAB. The [selector](pilot6.py) checks the production `ses-v2-analysis-subs-fmri.csv` and actual Wish inputs. It requires `SYNCHRONY_min_seen=TRUE`, usable runs and both FFA and LOC masks. It skips SC108 and participants with an existing `current.json`. For **each of SC and SD** it selects three distinct participants:

- **Rich:** eight usable runs, maximizing the smaller of the total seen-face and seen-object counts.
- **Sparse:** eight usable runs, maximizing the number with fewer than five trials in either seen category. Ties favor more runs with no probed blank false alarms.
- **Short:** fewest usable runs among those remaining, breaking ties the same way. If everyone has eight runs, the row says `fallback` and that site will not test variable run counts.

Check the run exclusions in the preflight log, especially for the short cases. Review load, available RAM and free space on `/tmp` and `/wishData`. The script requires the sum of the six estimated scratch peaks plus 50 GiB free. The worker checks reservations again at startup. This does not reserve shared storage for permanent models. Budget roughly 27 GiB there based on SC108, plus headroom.

For planning, estimate 24–35 GiB RAM, 60–66 GiB scratch for six full-length participants and 50–90 minutes elapsed. These are provisional estimates, not six-worker measurements. Use the printed scratch estimate for the actual selection. Confirm that six MATLAB licenses are available.

`prepare` refuses to overwrite a CSV. For a separate pilot, set `export GPPI_PILOT_CSV="$HOME/gppi_pilot6_b.csv"` before preparing and keep it set through `check`. The log filenames use the same stem.

## 3. Run the reviewed selection

```bash
bash "$pilot" run
```

The launcher rechecks the six IDs, both seeds, prior attempts and scratch capacity. It times the normal `subjects` command with `/usr/bin/time -v` and saves the output to `~/gppi_pilot6.log`. Detach with **Ctrl+B**, then **D**. Reattach with `tmux attach -t gppi_pilot6`.

## 4. Monitor from another SSH session

```bash
cd ~/cogitate-msp2/fMRI
bash gPPI_code/no_slurm/dAT-seen/pilot6.sh monitor
```

Every 15 seconds this shows load, memory, storage and your MATLAB processes. Press Ctrl+C to stop monitoring. Look for six overlapping workers, sustained CPU and memory pressure, and whether scratch recovers as jobs finish. The time report's maximum RSS is not the sum of all six workers. For individual progress, see `derivatives/spm_gppi/dAT-seen/logs/sub-<code>.log` and the attempt's `glm.log`, `FFA.log` and `LOC.log`.

## 5. Check results in the original session

```bash
bash "$pilot" check
df -h /tmp /wishData
```

Look for six completed participants, both seeds, `scratch_cleaned=True`, and face-minus-object weight sums near +1 and −1 even for shorter fits. The final `group --dry-run` validates the original contrasts and reports the two [100% coverage intersections](../../dAT-seen/README.md#group-mask-and-coverage) for the pilot CSV only. Check both sample sizes; a dry run can succeed with exclusions.

If a worker fails, inspect its log before starting a new attempt. Use the [normal launcher](README.md) for an individual retry. `pilot6.sh run` refuses to relaunch participants with checkpoints.

```bash
run="$CODE_PATH/gPPI_code/no_slurm/dAT-seen/run_gppi.sh"
read -rp "Failed participant code: " code
# If the task GLM was fitted and the scans are still present:
bash "$run" subjects --subject "$code" --resume-glm --dry-run && \
  bash "$run" subjects --subject "$code" --resume-glm
```

If [resume](../../dAT-seen/README.md#retry-pppi-from-a-fitted-glm) is not possible, preview `bash "$run" cleanup-failed --subject "$code"` and follow the [failed scratch instructions](../../dAT-seen/README.md#clear-failed-scratch) before a fresh attempt. Cleanup prevents resume. Repeat `check` with the same pilot CSV after the retry.
