# AGENTS.md

Working notes for coding agents in this repository (`CLAUDE.md` imports this file). Keep it to
rules and pointers: status lives in the docs (`docs/conventions.md`), and the State table below
is generated from the line charters. Update this file in the same commit as any change to the
layout or rules below.

## State

Generated from the line charters (`docs/lines/<slug>/README.md`) by `python scripts/docs.py
index`; edit a charter, not this table. Each line's next step is in its charter.

<!-- docs:begin lines -->
| Line of work | State | Branch | Updated | Summary |
|---|---|---|---|---|
| [Garimpo](docs/lines/garimpo/) | active | mining-leads | 2026-11-25 | What drives garimpo supply in the Amazon, who responds, and which lever reduces it; every lead has initial evidence and the framing call is open |
| [Health](docs/lines/health/) | complete | master | 2026-11-17 | No measurable health effect of broad upstream land-cover change; the Amazon infant-mortality rise where mining appears upstream is robust but not about gold, and no gold design shows a credible effect |
| [Pollution](docs/lines/pollution/) | complete | master | 2026-11-17 | Upstream land cover moves water quality only a little: agriculture raises COD, pasture raises lead and cadmium violations, mining raises lead violations; mercury is not measured in the Amazon |
<!-- docs:end -->

- **Start of a session:** read the charter of the line you work on, then its record
  (`docs/lines/<slug>/results.md`). The garimpo record holds Evidence E1–E19 and is the
  reference for what has been run and found.
- **New work** starts as a new line: `python scripts/docs.py new line <slug>`, a worktree
  on branch `line/<slug>` from `master` (see below), and a pre-spec (`new prespec <slug> <name>`) before anything
  runs.
- **Datasets:** `docs/data/<source>/README.md`; the panels are `data/assembly/adm2_panel.parquet`
  (municipality × year) and the sensor panel, built from the `datasets` of
  `orchestration/configs/river_pollution_brazil.yaml`.

## Hard rules

- **Pre-specification:** every new analysis step has rules (◇) written before it loads an
  outcome; change them only through the pre-spec's change log, never after seeing a result the
  change could be fitted to. The garimpo leads were written after their results and say so.
- **Data:** never modify raw data (`data/*/raw/`). Processed outputs are rebuilt only through
  the pipeline (`data preprocess`, `data assemble`), never edited by hand. `output/analysis/` is
  git-ignored; the executed notebooks carry the tables.
- **Tests** (`python -m pytest -q -p no:cacheprovider`) and `ruff check .` pass before every
  commit.
- **Commits:** only when asked, in logical units. The message is a summary sentence followed
  directly by "- feat/fix/refactor/docs/test/chore: ..." bullets, in the style of the history.
- **Branches:** never force-push. Branches and worktrees: see the next section.

## Branches and worktrees

- **The main checkout stays on `master` and clean.** Do no work there except documentation.
- **One worktree per active line of work:** `../river-pollution-brazil-<slug>` on `line/<slug>`
  (`git worktree add ../river-pollution-brazil-<slug> -b line/<slug> master`); the line's
  charter names the branch. Claude works there. The sandbox blocks `git worktree add|remove`
  from an agent; run them yourself, bare.
- **A second agent (e.g. Gemini) gets its own worktree per line:**
  `../river-pollution-brazil-<slug>-gemini`, with branches `gemini/<slug>-<task>` cut from
  `line/<slug>`. An agent never switches branches in a worktree it does not own, and never works
  in another agent's tree.
- **Merge** agent branches into `line/<slug>` after review, then `line/<slug>` into `master`.
  Delete merged branches and remove a line's worktrees when the line is merged.
- **The cluster has one checkout.** `hpc sync` pushes the whole local tree, so run it only from
  the worktree whose branch the cluster holds (print it with a small `hpc submit` job running
  `git branch --show-current`). To send a fix from any other tree use `hpc upload <file>`.
  Never sync from a tree with uncommitted files of another line.

## Environment

- **Python:** the `river_pollution_brazil` conda environment, installed from `conda-lock.yml`
  (`environment.yml` is the input; regenerate the lock in the same commit when it changes). On
  scicore the results were run in the conda env `311`, which the lock mirrors.
- **Data root** (git-ignored) is the config's `root_dir`, the project root by default; set it
  per machine in `orchestration/configs/river_pollution_brazil.local.yaml`.
- **Cluster (scicore):**
  - Compute nodes have no internet. Anything that downloads (every `data fetch`, TabNet and
    Selenium scraping, APIs such as BCB or SGB) must not run through Slurm (`--slurm`,
    `sbatch`).
  - The interactive session has internet through an HTTP proxy (`HTTP_PROXY`/`HTTPS_PROXY`, set
    in the environment); run fetches there, long ones in the background with `nohup`. They
    resume from their per-batch manifests (`data/<source>/raw/<table>/manifest.jsonl`).
  - The transfer node (`transfer12.scicore.unibas.ch`) also has internet, for large downloads;
    manual downloads go from a laptop with `rsync` to it.
  - Everything else heavy goes to Slurm: `data preprocess ... --slurm`, `data assemble
    --dataset adm2_panel --slurm`, and `sbatch orchestration/scripts/execute_notebook.sh
    <notebook.ipynb>` (executes in place; log in `log/notebooks/`). Specs are in
    `orchestration/configs/slurm_jobs.yaml`, keyed `<source>.<verb>[.<phase>][.<product>]`.
  - `/scratch` is node-local: a Slurm job cannot see a login node's `/scratch`.
  - The shared filesystem is sometimes slow: reading the panel or running the full test suite
    can take minutes. Run long commands in the background rather than retrying them.
  - TabNet (DATASUS) is slow and flaky (15–25 s per form page). A failed year listing falls
    back to a fixed year range and rewrites the manifest, so check the manifests after a fetch.

## Data pipeline

- Every dataset is a package `src/river_pollution_brazil/data/sources/<source>/` with
  `constants.py`, `fetch.py`, `preprocess.py`, `core.py` and `__main__.py`. A new source also
  needs: the registry (`data/sources/registry.py`), a verification adapter
  (`data/verification/sources.py`), a Slurm spec, a data page (`python scripts/docs.py new
  source <key>`) and tests under `tests/data/sources/<source>/`.
- CLI: `river_pollution_brazil data list`; `data fetch|preprocess --source <key>`;
  `data assemble --dataset <id>`; `data verify --source <key>` (and `--source assembly` after a
  panel rebuild). The layout and flags are in `docs/design/overview.md`.

## Analysis

- **Lines:** `pollution`, `health`, `garimpo`, named by their outcome; a design belongs to the
  line of its outcome. Estimators live in `src/river_pollution_brazil/analysis/<line>/`, shared
  code in `analysis/core/`, tests in `tests/analysis/<line>/`.
- **Notebooks:** `notebooks/<line>/`; they import the estimators, find the project root by
  searching upward for `pyproject.toml`, add a "**Reading the results.**" note after each result,
  and keep their outputs (runs of record). Tables go to `output/analysis/<line>/`.
- **Clustering:** by Otto level-3 basin (`otto_basin_l3`), with the restricted wild-cluster
  bootstrap (`analysis/core/inference.py`).
- **Few treated units:** with few exposed municipalities in few basins and an outcome that is
  zero elsewhere, the wild-cluster bootstrap over-rejects; check it against the cluster SE and
  randomization inference.
- **Gold price × exposure designs:** the BRL gold price trends up and jumps in 2020, so the
  interaction is close to exposure × trend. Use randomization over random-walk price paths
  (`core.inference.random_walk_p`, with `controls` for trend terms), deposit-specific trends and
  an event study. The price-exposure SE of arXiv 2512.10076 is close to clustering by year here
  and over-rejects; report it only for comparison.
- **MapBiomas C11** steps up in 2020 (reclassification), so area-based designs stop in 2019.
- **SIVEP-Malária** has coding breaks (LVC flags, race and schooling before 2011): see the
  garimpo record's E5 and `docs/data/malaria/README.md`.
- **Style:** match the surrounding code: naming, comment density, docstrings.

## Docs conventions

The rules are in [`docs/conventions.md`](docs/conventions.md): docs by line of work, front
matter on every doc, generated tables (`python scripts/docs.py index`), `depends_on` for derived
docs, and `python scripts/docs.py check` in the pre-commit hook and CI. Bump a doc's `updated`
when a change is of substance. Docs describe the current state: no chronological artifacts
("now", "Done:"), dates only for data provenance and status lines.
