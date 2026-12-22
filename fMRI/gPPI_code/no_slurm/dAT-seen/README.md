# dAT-seen SPM/PPPI on Wish

Follow the [shared setup and one-participant pilot](../../dAT-seen/README.md#wish-one-participant-smoke-test) before running the cohort. The local launcher uses the same model and outputs as SLURM, with `GPPI_NJOBS` controlling concurrent participants. Run in a persistent terminal such as `tmux`.

```bash
cd "$CODE_PATH/gPPI_code/no_slurm/dAT-seen"
export GPPI_NJOBS=1
bash run_gppi.sh preflight
bash run_gppi.sh subjects
# After successful completion:
bash run_gppi.sh group --dry-run
bash run_gppi.sh group
```
