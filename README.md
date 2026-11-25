# Land Use Change, River Pollution and Health Externalities in Brazil

Does land-cover change upstream along Brazil's rivers degrade water quality and the health of
the people downstream, and what drives the supply of illegal gold mining (*garimpo*) in the
Amazon, who responds, and which policy lever reduces it? The repository builds a directed river
network for Brazil, processes land-cover, water-quality, health, malaria, mining, enforcement
and related data along it, assembles them into panels, and estimates the analysis in notebooks.

![Drainage polygon processing](output/figures/weights_example.png)

## Lines of work

Generated from each line's charter in [`docs/lines/`](docs/lines/):

<!-- docs:begin lines -->
| Line of work | State | Branch | Updated | Summary |
|---|---|---|---|---|
| [Garimpo](docs/lines/garimpo/) | active | mining-leads | 2026-11-25 | What drives garimpo supply in the Amazon, who responds, and which lever reduces it; every lead has initial evidence and the framing call is open |
| [Health](docs/lines/health/) | complete | master | 2026-11-17 | No measurable health effect of broad upstream land-cover change; the Amazon infant-mortality rise where mining appears upstream is robust but not about gold, and no gold design shows a credible effect |
| [Pollution](docs/lines/pollution/) | complete | master | 2026-11-17 | Upstream land cover moves water quality only a little: agriculture raises COD, pasture raises lead and cadmium violations, mining raises lead violations; mercury is not measured in the Amazon |
<!-- docs:end -->

## Quick start

```bash
conda-lock install -n river_pollution_brazil conda-lock.yml   # or: conda env create -f environment.yml
conda activate river_pollution_brazil && pip install -e .
./.githooks/install.sh                           # notebooks, restricted data, docs
python scripts/docs.py check                     # documentation conventions
river_pollution_brazil data list                 # registered data sources
```

Everything else is in [`docs/`](docs/README.md): the [data sources](docs/data/README.md), the
[system overview](docs/design/overview.md) (layout, configuration, command line, running on
scicore) and the [conventions](docs/conventions.md). Tests run with
`pytest -q -p no:cacheprovider` and lint with `ruff check .`; both run in CI
(`.github/workflows/tests.yml`). After changing `environment.yml`, regenerate `conda-lock.yml`
in the same commit with the command at its top.

Data are not tracked: each source's page says whether its raw data are fetched, read from
Google BigQuery or placed by hand. The master's-thesis material is preserved at the
`thesis-archive` tag. This project follows
[research-project-template](https://github.com/felixschulz385/research-project-template).

## License

Unless stated otherwise in individual files or downstream materials, the written project
materials are licensed under the Creative Commons Attribution-NonCommercial-NoDerivatives 4.0
International License: https://creativecommons.org/licenses/by-nc-nd/4.0/legalcode
