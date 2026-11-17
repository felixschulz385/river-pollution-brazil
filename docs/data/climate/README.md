---
type: source
state: current
updated: 2026-11-17
summary: "ERA5-Land temperature, precipitation, soil moisture, runoff and evaporation, extracted per river trench and aggregated upstream of stations and municipalities"
---

# Climate (ERA5-Land)

**Source key:** `climate`. **Module:** `src/river_pollution_brazil/data/sources/climate/`.
**Steps:** fetch, preprocess (extract, aggregate). **Requires:** [`river_network.preprocess`](../river_network/README.md), [`sensor_data.preprocess`](../sensor_data/README.md).

## What it is and how to run it

ERA5-Land variables (temperature, precipitation, soil moisture, runoff, evaporation),
fetched into a local Zarr store, extracted per river trench and aggregated upstream of
each station and municipality. The fetch variants and their caveats are below.

```bash
river_pollution_brazil data fetch      --source climate --subtype <subtype>
river_pollution_brazil data preprocess --source climate --phase extract --slurm
river_pollution_brazil data preprocess --source climate --phase aggregate --slurm
```

Outputs: `data/climate/processed/extract/climate_era5_land.parquet`,
`data/climate/processed/aggregate/climate_sensor_upstream.parquet` and
`climate_adm2_upstream_yearly.parquet`.

## Fetch variants

Fetches and preprocesses climate variables for the project's Colombia/Brazil
area of interest (`ERA5_AREA = [5.27, -73.99, -33.75, -34.78]`, i.e. N/W/S/E)
into a single local Zarr store:

```
data/climate/raw/era5_land.zarr_nobackup
```

All commands below go through the shared CLI. `--subtype` selects a *fetch*
variant only -- `preprocess` always drains every GRIB-origin variant
(`era5_land_hourly`, `era5_land_daily`) together into the shared store, since
neither is a choice worth splitting on downstream of fetch:

```
river_pollution_brazil data fetch --source climate --subtype <subtype> [--root-dir .]
river_pollution_brazil data preprocess --source climate [--root-dir .]
```

`--root-dir` defaults to the `root_dir` of the unified config (the project root, the
folder containing `data/`).

### Prerequisites

- **CDS account + API key** at `orchestration/secrets/.cdsapi` under the root (git-ignored),
  or at `~/.cdsapirc`:
  ```
  url: https://cds.climate.copernicus.eu/api
  key: <your-personal-access-token>
  ```
  This one key is used for both the classic job-submission API and the ARCO
  Zarr Bearer-token access below - no separate credential needed.
- **Python environment** with, at minimum: `numpy`, `pandas`, `xarray`, `dask`,
  `zarr`, `cdsapi`, `ecmwf-datastores-client`, `earthkit-data`, `eccodes`,
  `cfgrib`, `odc-geo` and `requests`, all in `environment.yml`. The ARCO `https://`
  store is read through `aiohttp` (required by `xarray.open_zarr` for an `https://`
  store), which `environment.yml` does not include: install it for that subtype.

### Data sources

| Subtype | CDS dataset | Variables | Mechanism |
|---|---|---|---|
| `era5_land_hourly` | `reanalysis-era5-land` (GRIB) | `surface_runoff`, `sub_surface_runoff`, `potential_evaporation` | async job submission, polled, downloaded, then aggregated hourly->daily locally |
| `era5_land_daily` | `derived-era5-land-daily-statistics` | `2t`, `2d`, `swvl1`, `swvl2` | async job submission (CDS computes the daily mean itself) - kept temporarily as a cross-check against `era5_land_arco`, see note below |
| `era5_land_arco` | ARCO Zarr (`arco.datastores.ecmwf.int`) | `2t`, `2d`, `swvl1`, `swvl2`, `tp` | reads a live, always-available Zarr store directly - no job queue |

`surface_runoff`/`sub_surface_runoff`/`potential_evaporation` are the only
variables **not** offered by CDS's ARCO product, so they're the only ones
still going through the GRIB path.

### Running each subtype

### ARCO (`era5_land_arco`) - recommended for 2t/2d/swvl1/swvl2/tp

Unlike the GRIB path, there's no separate raw-download step - opening the
live ARCO store, slicing to our area, aggregating hourly -> daily, and
writing into the local store all happen in one place, under `fetch`:

```
river_pollution_brazil data fetch --source climate --subtype era5_land_arco --root-dir .
```

`era5_land_arco` has no separate `preprocess` step - opening the live store,
aggregating, and writing all happen under `fetch` above.

Notes:
- **Long-running.** It iterates the full 1985-2024 range across 3 ARCO
  groups on every call. It has no CLI flags for a narrower range yet - if you
  need one, call `climate.preprocess.era5_land_arco.preprocess_era5_land_arco(root_dir=..., start=..., end=...)`
  directly from Python instead of the CLI.
- **Safely resumable.** Progress is tracked per (ARCO group, year-month) in
  `data/climate/raw/era5_land_arco_progress.json`. Re-running
  the same command skips everything already marked `"processed"`, so it's
  fine to Ctrl-C and restart.
- **ARCO is a beta service.** CDS explicitly reserves the right to throttle or
  close access at any time; if a run starts failing with connection/auth
  errors, check https://cds.climate.copernicus.eu/datasets/reanalysis-era5-land?tab=analysis_ready_data
  before assuming it's a bug here.

### GRIB hourly (`era5_land_hourly`) - for sro/ssro/pev only

Two steps, since this path still goes through CDS's async job queue:

```
river_pollution_brazil data fetch --source climate --subtype era5_land_hourly --root-dir .
river_pollution_brazil data preprocess --source climate --root-dir .
```

`fetch` submits one job per (year, month) batch (480 total), polls CDS, and
downloads each GRIB file as it completes; it loops internally until every
batch is downloaded or no jobs remain active, so it can take a long time on a
first run - it's safe to re-run if interrupted (per-batch manifests in
`data/climate/raw/era5_land_hourly/*.manifest.json` track status). `preprocess`
then processes any downloaded-but-not-yet-processed GRIB files, aggregates
hourly -> daily, writes to the store, and deletes the raw GRIB file.

The 480 monthly manifests under `data/climate/raw/era5_land_hourly/` were
reset (deleted) after the reshape-bug fix below landed, since they previously
all had `"preprocess_status": "processed"` from a full historical run under
the old buggy code - which would otherwise have blocked `fetch` from
resubmitting anything (`_can_submit_from_manifest` skips already-`"processed"`
batches). Running `fetch` now will submit all 480 jobs fresh (only for
`sro`/`ssro`/`pev`, the trimmed variable list) - that's real CDS quota and
likely a very long wall-clock time, since `reanalysis-era5-land` only allows
1 concurrently *running* remote job at a time (see
`DATASET_RUNNING_REMOTE_REQUEST_LIMITS` in `fetch/common.py`). It's safe to
run in the background and resume if interrupted.

### CDS daily-mean (`era5_land_daily`) - temporary cross-check, not required

```
river_pollution_brazil data fetch --source climate --subtype era5_land_daily --root-dir .
river_pollution_brazil data preprocess --source climate --root-dir .
```

This duplicates `2t`/`2d`/`swvl1`/`swvl2` via a second CDS product that
computes the daily mean server-side, kept temporarily so its output can be
diffed against `era5_land_arco`'s as an independent sanity check. Once that's
been done for a few months, this subtype is expected to be retired. Note that
`preprocess` is the same command as for `era5_land_hourly` above - it always
processes whatever GRIB input is ready across both subtypes in one pass.

### Known caveat: historical data needs reprocessing after the reshape-bug fix

`era5_land.zarr_nobackup` currently contains data written by an older version of the
GRIB reader that had a field-ordering bug (cross-contaminated variables -
e.g. `2t_daily_min` pinned near 0 K, `tp`/`sro`/`ssro`/`pev` inflated to
~10^6 mm/day). That bug is fixed now; getting corrected historical values
differs by variable:

- **`2t`, `2d`, `swvl1`, `swvl2`, `tp`:** `era5_land_arco` has never been run
  against the real store (its progress ledger doesn't exist yet), so a normal
  `fetch --subtype era5_land_arco` run will process the full 1985-2024 range
  fresh from ARCO and **overwrite** the old corrupted values for these 5
  variables in place. Just run it.

- **`sro`, `ssro`, `pev`:** their 480 monthly manifests under
  `data/climate/raw/era5_land_hourly/` have already been reset (deleted) so
  that `fetch --subtype era5_land_hourly` will resubmit all 480 CDS jobs
  fresh and reprocess them with the fixed code. This is real CDS quota and
  wall-clock cost (see the note in "Running each subtype" above) - it hasn't
  been run yet as of this writing, so `sro`/`ssro`/`pev` in the store are
  still the old corrupted values until someone runs it.

`era5_land_daily`'s 480 manifests were **not** reset - that subtype only ever
fed `2t`/`2d`/`swvl1`/`swvl2`, already superseded by `era5_land_arco` above,
so there's nothing to gain from re-running it.
## Outputs and columns

### `data/climate/processed/extract/climate_era5_land.parquet`

One row per (`trench_id`, `date`) produced from the processed ERA5-Land store.

Semantics:

- The Zarr store (`data/climate/raw/era5_land.zarr_nobackup`) remains the
  internal daily raster intermediate.
- This parquet is the analysis-facing preprocess output.
- Values are polygon means over drainage areas for each trench and day.

### `data/climate/processed/aggregate/climate_sensor_upstream.parquet`

One row per station-day sensor observation, indexed by (`station_code`, `datetime`).

Semantics:

- Same-day duplicate water-quality rows are collapsed before assembly.
- Includes a single matched `trench_id` per station plus upstream distance-bucket
  climate features.
- Daily and trailing 7/30/90/180/365 day means are computed from the trench/day
  climate table.

### `data/climate/processed/aggregate/climate_adm2_upstream_yearly.parquet`

One row per (`adm2_id`, `year`) produced by upstream aggregation.

Semantics:

- Daily trench climate is first rolled up to trench/year using variable-specific
  annual summaries.
- Upstream aggregation then uses the saved river-network trench matrices.
