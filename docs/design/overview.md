---
type: design
state: current
updated: 2026-11-17
summary: "The system at a glance: the data pipeline (sources, assembly, verification), the analysis by line of work, and how they run on scicore"
---

# River pollution in Brazil: overview

## Decision

**Layout.**

- `src/river_pollution_brazil/cli/`: the command line (`river_pollution_brazil <domain> <verb>`,
  also `python -m river_pollution_brazil`).
- `src/river_pollution_brazil/data/`: the data pipeline.
  - `sources/<source>/`: one package per data source, with `constants.py`, `fetch.py`,
    `preprocess.py`, `core.py` and `__main__.py`; `sources/registry.py` lists them.
  - `assembly/`: joins processed sources into the panels the unified config defines.
  - `verification/`: checks of each source's outputs.
  - `shared/`: paths, Slurm submission, upstream aggregation along the river network, web
    drivers.
- `src/river_pollution_brazil/config/`: reads the unified config.
- `src/river_pollution_brazil/analysis/`: one package per line of work (`pollution/`, `health/`,
  `garimpo/`) and `core/` for what they share (data loading, inference, defaults).
- `notebooks/<line>/`: the analysis notebooks, executed in place as the runs of record
  ([`notebooks/README.md`](../../notebooks/README.md)).
- `orchestration/configs/`: the unified config and the Slurm resource specs;
  `orchestration/scripts/`: Slurm scripts outside the CLI; `orchestration/docker/`: a Selenium
  image.
- `scripts/`: the docs tool and the manual staging steps of the MapBiomas mining layer.
- `docs/`: lines of work, data pages, design records ([`README.md`](../README.md)).
- `tests/`: mirrors `src/` (`tests/data/sources/<source>/`, `tests/data/{assembly,shared,verification}/`,
  `tests/analysis/<line>/`, `tests/config/`, `tests/scripts/`, and `tests/test_cli.py`).
- `data/`, `log/`, `output/analysis/`: data, job logs and analysis tables; not tracked.

**Configuration.** Every command reads `orchestration/configs/river_pollution_brazil.yaml`
(`--config` points at another). Its `root_dir` is the directory holding `data/`, the project root
by default; a machine sets its own in the git-ignored `river_pollution_brazil.local.yaml` next to
it (see the `.example` file), or `--root-dir` sets it for one run. Its `datasets` define the
panels `data assemble` builds. The analysis code reads the same root.

**The command line.**

```bash
river_pollution_brazil data list                          # sources, their steps and prerequisites
river_pollution_brazil data summary                       # pipeline completeness overview
river_pollution_brazil data verify     --source <source>  # verify one source's outputs
river_pollution_brazil data fetch      --source <source> [source flags...]
river_pollution_brazil data preprocess --source <source> [--phase extract|aggregate] [source flags...]
river_pollution_brazil data assemble   --dataset <id>     # join preprocessed sources
```

- `--source` and `--phase` precede any source-specific flags, which are passed on to the source
  module (`python -m river_pollution_brazil.data.sources.<source> --help`). `--phase` applies to
  the sources whose preprocessing has two stages (`climate`, `land_cover`): `extract` (raw →
  per-source processed output) and `aggregate` (roll-up into the sensor and ADM2 upstream
  panels).
- `fetch`, `preprocess` and `assemble` refuse to run while a prerequisite is missing and say
  which; `--chain` runs the missing steps first, in order, and `--skip-dependency-check` bypasses
  the check.
- `--slurm` submits the same invocation as a Slurm job (prerequisites run by `--chain` stay
  local). `--dry-run` prints the job script instead; `--slurm-time`, `--slurm-mem`,
  `--slurm-cpus`, `--slurm-qos` and `--slurm-partition` override the spec for one run. Specs are
  in `orchestration/configs/slurm_jobs.yaml`, keyed `<source>.<verb>[.<phase>][.<product>]`;
  logs go to `log/data/<source>/` ([`LOGGING.md`](../../orchestration/scripts/LOGGING.md)).
- Every verb takes `--log-level` and `--debug`, and exits with 0 on success and 1 on any error.
- The panels are rebuilt with `data assemble --dataset adm2_panel` and `--dataset sensor_panel`,
  and checked with `data verify --source assembly`.

**Scrapers and credentials.** The fetches that scrape web forms (DATASUS TabNet, the
water-quality portal) need Chrome; `webdriver-manager` fetches the matching chromedriver on first
use, and a minimal Selenium image is in `orchestration/docker/Dockerfile`. The population fetch
reads from Google BigQuery and needs Google Cloud credentials; the climate fetch needs a CDS key
([`data/climate/`](../data/climate/README.md)).

**Running on scicore.**

- Compute nodes have no internet access. Every `data fetch` and every scraper runs on a node
  with internet: an interactive session with an HTTP proxy (`HTTP_PROXY`/`HTTPS_PROXY`) or the
  transfer node. Fetches resume from their per-batch manifests
  (`data/<source>/raw/<table>/manifest.jsonl`), so long fetches can run in the background and be
  restarted.
- Everything heavy goes to Slurm: `--slurm` on `data preprocess` and `data assemble`, and
  `sbatch orchestration/scripts/execute_notebook.sh <notebook.ipynb>` for notebooks.

**The analysis.** Each line of work is named by its outcome (`pollution`, `health`, `garimpo`),
and a design belongs to the line of its outcome: the health effects of gold mining are in
`health`. The same name organises the code, the tests, the notebooks and the tables
(`output/analysis/<line>/`, not tracked; the executed notebooks carry them).

**Data rules.** Data are not tracked. Raw data under `data/*/raw/` are never modified; processed
outputs are rebuilt only through `data preprocess` and `data assemble`. Each source's page in
[`data/`](../data/README.md) says whether its raw data are fetched, read from BigQuery or placed
by hand.

![Project workflow](../../output/figures/data_workflow.png)

## Reasoning

One package per source, behind one CLI and one config, lets every dataset be fetched, rebuilt and
verified the same way, on a laptop or on the cluster, and lets the lines of work share the
panels. The river network is the spine: every 25 km river stretch is linked to the
municipalities and stations downstream of it, which is what makes upstream exposure measurable.

## Rejected alternatives

- **Standalone scripts per dataset** (the master's-thesis setup, preserved at the
  `thesis-archive` tag): they could not express prerequisites or run the same way locally and on
  Slurm.
- **A regression pipeline in the CLI** (`river_pollution_brazil analysis sensor-data`, preserved
  at the `sensor-analysis-archive` tag): estimation moved to notebooks that import estimators
  from `analysis/`, so every result has an executed run of record.

## Consequences

A new source needs its package, an entry in `sources/registry.py`, a verification adapter
(`data/verification/sources.py`), a Slurm spec, a data page (`python scripts/docs.py new source
<key>`) and tests under `tests/data/sources/<source>/`.
