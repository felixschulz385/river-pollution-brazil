# Slurm logging

Where Slurm's output goes for each kind of job, relative to the project root (`log/` is
git-ignored). Each job writes one combined log, `slurm-<jobid>.log`.

| Job | Submitted by | Log directory |
|---|---|---|
| Pipeline steps (`--slurm`) | `river_pollution_brazil data <verb> ... --slurm` | `log/data/<source>/`; `log/data/assembly/` for `data assemble` |
| Notebook execution | `sbatch orchestration/scripts/execute_notebook.sh <notebook.ipynb>` | `log/notebooks/` |

The CLI creates its log directory before submitting and runs the job in the project
root, whatever directory it was called from. Submit `execute_notebook.sh` from the
project root.
