# Land Use Change, River Pollution and Health Externalities in Brazil

Research code for land use, river pollution and health in Brazil, and for the supply of
illegal gold mining (*garimpo*) in the Amazon. The repository builds a river network for
Brazil, processes land-cover, water-quality, health, malaria, mining, enforcement and
related data along it, assembles them into panels, and estimates the analysis in
notebooks.

![Drainage polygon processing](/output/figures/weights_example.png)

## Project Scope

The project has three linked arms:

| Arm | Question | Panel | Write-up |
|---|---|---|---|
| Pollution | Does upstream land-cover change degrade river water quality? | `data/assembly/sensor_panel.parquet` (station × sample date) | `docs/lines/pollution/` |
| Health | Does upstream land-cover change affect health in downstream municipalities? | `data/assembly/adm2_panel.parquet` (municipality × year) | `docs/lines/health/` |
| Garimpo | What drives garimpo supply, who responds, and which policy lever reduces it? | `adm2_panel` and monthly tables of the sources | `docs/lines/garimpo/` |

## Repository Layout

- `src/river_pollution_brazil/cli/`: the command line (`river_pollution_brazil <domain> <verb>`, also `python -m river_pollution_brazil`).
- `src/river_pollution_brazil/data/`: data pipelines.
  - `sources/<source>/`: one package per data source (fetch, preprocess).
  - `assembly/`: joins processed sources into the panels defined in the unified config.
  - `verification/`: checks of each source's outputs.
  - `shared/`: paths, Slurm submission, upstream aggregation, web drivers.
- `src/river_pollution_brazil/config/`: reads the unified config (below).
- `src/river_pollution_brazil/analysis/`: estimators used by the notebooks, in one package per arm
  (`pollution/`, `health/`, `garimpo/`) and `core/` for what the arms share.
- `notebooks/`: analysis notebooks in `pollution/`, `health/` and `garimpo/`.
- `output/figures/`: figures used in this readme.
- `scripts/`: the manual staging steps of the MapBiomas mining layer.
- `orchestration/configs/`: the unified config `river_pollution_brazil.yaml` (the data
  root and the panel definitions) and the Slurm resource specs `slurm_jobs.yaml`.
- `orchestration/scripts/`: Slurm scripts outside the CLI (notebook execution).
- `orchestration/docker/`: a Docker image for Selenium.
- `tests/`: tests mirroring `src/`.
- `data/`, `log/`, `output/analysis/`: data, job logs and analysis tables; not tracked.

The master's-thesis material (replication files in `submission/`, Quarto documents,
presentations and thesis figures) is preserved at the `thesis-archive` tag.

## Documentation

| Document | Content |
|---|---|
| `readme.md` | Setup, the CLI, how to fetch and preprocess each source |
| `docs/data/<source>/README.md` | Each source: what it is, how to run it, its outputs and columns (the ERA5-Land variants in `docs/data/climate/`) |
| `orchestration/scripts/README.md` | Slurm submission and the remaining scripts |
| `notebooks/README.md` | Index of the notebooks and the code behind them |
| `docs/lines/pollution/`, `docs/lines/health/` | Charter and record (model, results, caveats) of each line |
| `docs/lines/garimpo/` | The garimpo line: charter, leads as pre-specs, results (Evidence E1–E17), outline, literature, work plan, data inventory |

## Environment

Python 3.11. `environment.yml` lists the dependencies (Python and the tools from
conda-forge, the scientific and geospatial stack from PyPI wheels), and `conda-lock.yml`
locks them for linux-64 and osx-64. Install from the lock, then the package in editable
mode:

```bash
conda-lock install -n river_pollution_brazil conda-lock.yml
conda activate river_pollution_brazil
pip install -e .
```

After changing `environment.yml`, regenerate the lock in the same commit with the command
at its top. On scicore the results were run in the conda env `311`, which the lock mirrors.

Tests run with `pytest -q -p no:cacheprovider` and lint with `ruff check .`; the GitHub
workflow in `.github/workflows/tests.yml` runs both on every push, the tests in an
environment installed from the lock. A pre-commit hook blocks notebook outputs that must
stay stripped and restricted data; enable it once per clone with `./.githooks/install.sh`
(details in `.githooks/README.md`).

The fetch pipelines that scrape web forms (DATASUS TabNet, the water-quality portal)
need Chrome; `webdriver-manager` fetches the matching chromedriver on first use. A
minimal Selenium image is in `orchestration/docker/Dockerfile`. The population fetch reads from
Google BigQuery and needs Google Cloud credentials.

## Running on the HPC (scicore)

- **Compute nodes have no internet access.** Every `data fetch` and every scraper runs
  on a node with internet: an interactive session with an HTTP proxy
  (`HTTP_PROXY`/`HTTPS_PROXY`) or the transfer node. Fetches resume from their per-batch
  manifests (`data/<source>/raw/<table>/manifest.jsonl`), so long fetches can run in
  the background and be restarted.
- **Everything heavy goes to Slurm:** add `--slurm` to `data preprocess` and
  `data assemble` (resource specs in `orchestration/configs/slurm_jobs.yaml`, keyed
  `<source>.<verb>[.<phase>][.<product>]`), and execute notebooks with
  `sbatch orchestration/scripts/execute_notebook.sh <notebook.ipynb>`.

## Command-Line Interface

```bash
river_pollution_brazil --help
```

`data` exposes a verb-first API, with `--source` picking which pipeline source a verb
applies to:

```bash
river_pollution_brazil data list                          # sources, their steps and prerequisites
river_pollution_brazil data summary                       # pipeline completeness overview
river_pollution_brazil data verify     --source <source>  # verify one source's outputs
river_pollution_brazil data fetch      --source <source> [source flags...]
river_pollution_brazil data preprocess --source <source> [--phase extract|aggregate] [source flags...]
river_pollution_brazil data assemble   --dataset <id>     # join preprocessed sources
```

`--source` and `--phase` must precede any source-specific flags. `--source` is one of
`gadm`, `health`, `climate`, `sensor_data`, `land_cover`, `population`,
`river_network`, `biomes`, `geology`, `malaria`, `commodity_prices`, `mining`,
`enforcement`, `protected_areas`, `nightlights`, `cloud_cover`. `--phase` only applies
to sources whose preprocessing has two stages (`climate`, `land_cover`): `extract`
(raw → per-source processed output) and `aggregate` (roll-up into sensor/ADM2 upstream
panels).

`fetch`/`preprocess`/`assemble` refuse to run if a prerequisite source hasn't been
fetched/preprocessed yet (e.g. `land_cover preprocess` requires `river_network` to be
preprocessed first), printing which prerequisites are missing and how to fix them. Add
`--chain` to run whatever is missing first, in the correct order, or
`--skip-dependency-check` to bypass the check.

Every command reads the unified config, `orchestration/configs/river_pollution_brazil.yaml`
(`--config` points at another). Its `root_dir` is the directory holding `data/`, the
project root by default; set this machine's value in a git-ignored
`river_pollution_brazil.local.yaml` next to it (see the `.example` file), or pass
`--root-dir` for one run. The analysis code reads the same root.

Every verb takes `--log-level` and `--debug`. The command exits with 0 on success and 1
on any error.

Add `--slurm` to `fetch`/`preprocess`/`assemble` to submit the same invocation as a
Slurm job instead of running it locally (see `orchestration/scripts/README.md`).
Prerequisite steps run via `--chain` always run locally; only the requested step is
submitted as a job. `--dry-run` prints the job script instead of submitting it (and only
lists the `--chain` steps), and `--slurm-time`, `--slurm-mem`, `--slurm-cpus`,
`--slurm-qos` and `--slurm-partition` override the spec for one run. Logs go to
`log/data/<source>/` (`orchestration/scripts/LOGGING.md`).

Each source package also has its own entry point, e.g.
`python -m river_pollution_brazil.data.sources.climate --help`; the `river_pollution_brazil` command delegates to these.

The panels are rebuilt with `data assemble --dataset adm2_panel` and
`--dataset sensor_panel`, and checked with `data verify --source assembly`.

## Data Sources

One page per source in [`docs/data/`](docs/data/README.md): what the dataset is, how to fetch
and preprocess it, where its outputs land and their columns.

## Analysis

The analysis runs in notebooks under `notebooks/` (index in
`notebooks/README.md`). The three arms, `pollution`, `health` and `garimpo`,
are named by their outcome, and the same names organise the code
(`src/river_pollution_brazil/analysis/<arm>/`), the tests (`tests/analysis/<arm>/`), the notebooks
(`notebooks/<arm>/`) and the tables (`output/analysis/<arm>/`). A design belongs
to the arm of its outcome: the health effects of gold mining are in `health`.
`src/river_pollution_brazil/analysis/core/` holds what the arms share. Notebooks are executed in place on
Slurm:

```bash
sbatch orchestration/scripts/execute_notebook.sh notebooks/garimpo/06_raids.ipynb
```

Tables go to `output/analysis/<arm>/` (not tracked); the executed notebooks carry them.

An earlier regression pipeline for the sensor panel (`src/river_pollution_brazil/analysis/sensor_data/`, run
as `river_pollution_brazil analysis sensor-data`) is preserved at the
`sensor-analysis-archive` tag.

![Project workflow](/output/figures/data_workflow.png)

## Tests

```bash
python -m pytest -q -p no:cacheprovider
```

Tests mirror `src/`: `tests/data/sources/<source>/`, `tests/data/{assembly,shared,verification}/`
and `tests/analysis/<arm>/`.

## Data Availability

Data are not tracked. Depending on the source, raw data are fetched from web sources
or APIs, read from Google BigQuery, or downloaded by hand where a portal blocks scripted
or foreign access (each source's page says which). Raw data under `data/*/raw/`
are never modified; processed outputs are rebuilt only through `data preprocess` and
`data assemble`.

## License

Unless stated otherwise in individual files or downstream materials, the written project materials are licensed under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0 International License:

https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode
