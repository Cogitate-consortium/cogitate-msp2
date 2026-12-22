# Six-participant dAT-seen load test on Wish

Use this after the [single-participant smoke test](../../dAT-seen/README.md). The pilot runs six new participants concurrently with the normal dAT-seen workers. The full analysis can reuse successful fits if the inputs, code and tool paths still match. The pilot does not change the cohort CSV, rerun SC108 or run group permutations.

## 1. Start a persistent session

```bash
tmux new -s gppi_pilot6
```

Inside tmux:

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
pilot="$CODE_PATH/gPPI_code/no_slurm/dAT-seen/pilot6.sh"
```

Run [pilot6.sh](pilot6.sh) with `bash`, not `source`. It uses the [Wish defaults](../wish_defaults.sh): six concurrent participants, `/dev/shm` scratch, 25 GiB filesystem and 50 GiB RAM reserves, and automatic cleanup. Exported values override these defaults. The pilot sets `SUBJECT_CSV` only for its own commands. Do not launch a second batch at the same time.

For an optional disk baseline, set `export GPPI_SCRATCH_ROOT=/tmp` before `prepare` and `run`, then follow step 6. Skip step 6 if you used the default RAM scratch.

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

Check the run exclusions in the preflight log, especially for the short cases. Review load, available RAM and free space on the selected scratch filesystem and `/wishData`. The script requires the sum of the six estimated scratch peaks plus the filesystem reserve (default 50 GiB on `/tmp`, 25 GiB on `/dev/shm`). RAM scratch also requires separate memory headroom. The worker checks reservations again at startup. This does not reserve shared storage for permanent models. Budget roughly 27 GiB there based on SC108, plus headroom.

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
df -h /tmp /dev/shm /wishData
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

## 6. Repeat the same six with RAM scratch

Wait for the disk pilot to finish and run `check` **before updating the code on Wish**. Keep the original `~/gppi_pilot6.csv` and participant directories. With the updated code, the same setup and permission to use [RAM-based scratch](../../dAT-seen/README.md#ram-based-scratch), run:

```bash
export GPPI_SCRATCH_ROOT=/dev/shm
export GPPI_SCRATCH_RESERVE_GIB=25
export GPPI_RAM_RESERVE_GIB=50
bash "$pilot" rerun-ram --dry-run
```

Review all six baseline paths and the capacity checks. For a 56.8 GiB peak, the defaults require at least 81.8 GiB free on `/dev/shm` and 106.8 GiB of available host RAM. The dry run does not start MATLAB. If the checks pass:

```bash
bash "$pilot" rerun-ram
# Once all six finish:
bash "$pilot" check
```

`rerun-ram` selects `/dev/shm` and uses `subjects --force` only for the six saved IDs. It requires completed two-seed baselines, cleaned scratch and unchanged participant inputs. New attempts replace the `current.json` pointers, not the old model directories. Compare the elapsed times in `~/gppi_pilot6.log` and `~/gppi_pilot6.ram.log`, along with seed QC and coverage. The RAM log includes the original attempt paths. Use `monitor` in a second session to watch `/dev/shm`, available memory and swap.

If you already removed all six previous participant directories, use `bash "$pilot" run` with the same CSV and the exported RAM settings instead. For failed RAM attempts keep `GPPI_SCRATCH_ROOT=/dev/shm` when following step 5.
