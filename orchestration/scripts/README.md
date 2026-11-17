# Slurm scripts

Pipeline steps are submitted by the CLI, not by scripts here:

```bash
river_pollution_brazil data fetch      --source <source> --slurm [source flags...]
river_pollution_brazil data preprocess --source <source> --phase <extract|aggregate> --slurm [source flags...]
river_pollution_brazil data assemble   --dataset <id> --slurm
```

`--slurm` renders and submits an `sbatch` job whose body is the same
command minus `--slurm`. Resource specs (partition/time/mem/cpus/conda env)
live in `orchestration/configs/slurm_jobs.yaml`, keyed by `<source>.<verb>[.<phase>]`;
`--slurm-<field>` overrides one for a run and `--dry-run` prints the job instead of
submitting it. Where the logs go is in `LOGGING.md`.

The one script in this directory is for work outside the CLI:
`execute_notebook.sh` executes analysis notebooks in place
(`sbatch orchestration/scripts/execute_notebook.sh <notebook.ipynb> [...]`).
