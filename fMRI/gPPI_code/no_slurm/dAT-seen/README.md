# dAT-seen SPM/PPPI on Wish

Follow the [shared setup and one-participant pilot](../../dAT-seen/README.md) before running the cohort. The local launcher uses the same model and outputs as SLURM, with `GPPI_NJOBS` controlling concurrent participants. Run in a persistent terminal such as `tmux`.

After the smoke test, use the [six-participant Wish load test](pilot6.md) to select three SC and three SD participants, check scratch capacity, monitor concurrent fits and verify group coverage without permutations.

For a failed PPPI pilot with an estimated task GLM, retry **before** launching a fresh attempt:

```bash
cd "$CODE_PATH/gPPI_code/no_slurm/dAT-seen"
bash run_gppi.sh subjects --subject SC108 --resume-glm --dry-run && \
  bash run_gppi.sh subjects --subject SC108 --resume-glm
```

New attempts default to `/tmp` for BOLD volumes, leaving 50 GiB of headroom. Models and QC stay on permanent storage. Set `GPPI_SCRATCH_ROOT=work` for a fully retained pilot or `GPPI_KEEP_SCRATCH=1` to skip automatic cleanup of temporary scans. Resume never relocates existing scans.

For [RAM-based scratch](../../dAT-seen/README.md#ram-based-scratch), set `export GPPI_SCRATCH_ROOT=/dev/shm` before new fits. See [repeat the six-person pilot](pilot6.md#6-repeat-the-same-six-with-ram-scratch) to compare against disk.

To [clear failed scratch](../../dAT-seen/README.md#clear-failed-scratch), preview with `bash run_gppi.sh cleanup-failed`. If you no longer need `--resume-glm`, run `bash run_gppi.sh cleanup-failed --subject SC110 --execute` before a fresh fit, or replace `--subject SC110` with `--all-failed` for this analysis.

For the cohort after validating the pilot:

```bash
cd "$CODE_PATH/gPPI_code/no_slurm/dAT-seen"
export GPPI_NJOBS=1
bash run_gppi.sh preflight
bash run_gppi.sh subjects
# After successful completion:
export GPPI_GROUP_NJOBS=8  # permutation workers per seed; default 1
bash run_gppi.sh group --dry-run
bash run_gppi.sh group
```

See [parallel permutations](../../dAT-seen/README.md#parallel-permutations) for CPU limits and reproducibility. Check the effective worker count in the group attempt's `permutations.json`.
