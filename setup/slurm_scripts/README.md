# Slurm scripts

The per-source data-pipeline jobs that used to live here as hand-written
`.sh` files (`extract_climate.sh`, `assemble_climate.sh`,
`extract_land_cover.sh`, `assemble_land_cover_adm2.sh`,
`assemble_land_cover_sensor.sh`, `assemble_sensor_data.sh`,
`generate_river_network.sh`) are now submitted directly by the CLI:

```bash
python -m river_pollution_brazil.cli data fetch      --source <source> --slurm [source flags...]
python -m river_pollution_brazil.cli data preprocess --source <source> --phase <extract|aggregate> --slurm [source flags...]
python -m river_pollution_brazil.cli data assemble   --dataset <id> --slurm
```

`--slurm` renders and submits an `sbatch` job whose body is the same
command minus `--slurm`. Resource specs (partition/time/mem/cpus/conda env)
live in `setup/slurm_jobs.yaml`, keyed by `<source>.<verb>[.<phase>]`.

The remaining scripts in this directory are unrelated to `river_pollution_brazil.cli data`:
`execute_notebook.sh` executes analysis notebooks in place
(`sbatch setup/slurm_scripts/execute_notebook.sh <notebook.ipynb> [...]`);
`vscode-server.sh` starts a dev server. `compute_extraction_matrices.sh`,
`compute_reachability_graph.sh`, `extract_drainage_polygons.sh`, and
`fix_drainage_polygons.sh` are orphaned/non-functional legacy scripts, kept
pending a decision on whether to retire them.
