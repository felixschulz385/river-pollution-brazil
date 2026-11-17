---
type: source
state: current
updated: 2026-11-17
summary: "MapBiomas Collection 10 land cover and the Collection 11 mining-substances layer, aggregated upstream of stations and municipalities"
---

# Land cover (MapBiomas)

**Source key:** `land_cover`. **Module:** `src/river_pollution_brazil/data/sources/land_cover/`.
**Steps:** fetch, preprocess (extract, aggregate). **Requires:** [`river_network.preprocess`](../river_network/README.md), [`sensor_data.preprocess`](../sensor_data/README.md).

## What it is and how to run it

Land-cover processing is also organized into fetch and preprocess (extract, then aggregate) stages:

```bash
river_pollution_brazil data fetch      --source land_cover
river_pollution_brazil data preprocess --source land_cover --phase extract --river-network-path data/river_network/processed
river_pollution_brazil data preprocess --source land_cover --phase aggregate --river-network-path data/river_network/processed
```

`fetch` downloads the MapBiomas Collection 10 annual coverage GeoTIFFs
(1985–2024) from MapBiomas's public storage into
`data/land_cover/raw/lc_mapbiomas10_30`, skipping years already present. It
needs internet access, so run it on the transfer node.

The aggregate stage builds two output variants, and runs both by default
(`--variant all`); pass `--variant sensor` or `--variant adm2` for just one:

- `sensor`: upstream land cover by monitoring station and year
- `adm2`: upstream land cover by municipality-level administrative unit and year

Outputs:

- `data/land_cover/processed/aggregate/land_cover_sensor_upstream.parquet`
- `data/land_cover/processed/aggregate/land_cover_adm2_upstream.parquet`

`--product mining` builds the MapBiomas Collection 11 mining-substances layer
(mining by garimpo/industrial, substance and phase) through the same two
phases, ADM2 only:

```bash
river_pollution_brazil data preprocess --source land_cover --phase extract   --product mining --slurm
river_pollution_brazil data preprocess --source land_cover --phase aggregate --product mining --slurm
```

Its rasters are not downloadable directly. They are staged in two manual steps:

1. `scripts/gee_export_mapbiomas_mining.js`, pasted into the Earth Engine Code
   Editor, exports the asset as tiles (and a national area table) to Google
   Drive; copy the tiles to `data/land_cover/raw/mapbiomas11_mining_tiles`.
2. `python scripts/prepare_mapbiomas_mining.py` merges the tiles into one
   GeoTIFF per year in `data/land_cover/raw/mapbiomas11_mining`, writes the
   pipeline legend and the national area by class and year.

Outputs: `data/land_cover/processed/extract/land_cover_mining.parquet` and
`data/land_cover/processed/aggregate/land_cover_mining_adm2_upstream.parquet`.

## Outputs and columns

### `data/land_cover/processed/extract/land_cover.parquet`

One row per (`trench_id`, `year`) with `land_cover_class_*` columns.

Both aggregate-stage outputs below are produced together by the default
`data preprocess --source land_cover --phase aggregate` run (`--variant all`);
pass `--variant sensor` or `--variant adm2` to build just one.

### `data/land_cover/processed/aggregate/land_cover_sensor_upstream.parquet`

Long-format, one row per (`station_code`, `year`, `bucket`, `land_cover_class`).
`bucket` is the 25 km-wide upstream distance ring; `n`/`cnt`/`share` are the
reachable-trench count, raw class count, and fractional class share within that
bucket. `land_cover_class` is a row value and `share` is a single fractional
column, not per-class `{class}_shr` columns.

### `data/land_cover/processed/aggregate/land_cover_adm2_upstream.parquet`

Long-format, one row per (`mun_id`, `year`, `bucket`, `land_cover_class`),
produced by `aggregate_along_rivers()`. Same `bucket`/`n`/`cnt`/`share` columns
as the sensor output, plus `bucket_intersects_adm2`.

Semantics:

- Seed trenches come from `river_network_trench_adm2_matches.parquet`.
- If a trench intersects multiple ADM2 regions, it contributes to each of
  them.
- Matrix lookup uses `system_id` and `trench_index` from
  `river_network_trenches.parquet`.

### `data/land_cover/processed/extract/land_cover_mining.parquet`

The MapBiomas Collection 11 mining-substances layer per (`trench_id`, `year`),
1985–2025, built with `data preprocess --source land_cover --phase extract
--product mining` (rasters in `data/land_cover/raw/mapbiomas11_mining`, legend
`data/land_cover/auxiliary/mapbiomas_mining_legend.xlsx`). Same layout as
`land_cover.parquet`, with pixel counts:

- `land_cover_total`: all pixels of the drainage polygon; `land_cover_class_0`
  the pixels without mining;
- `land_cover_class_1` … `_5`: the mining groups of
  `river_pollution_brazil.data.sources.land_cover.mining.MINING_GROUPS` (1 garimpo gold,
  2 garimpo of unknown substance, 3 other garimpo, 4 industrial gold,
  5 other industrial);
- `land_cover_class_<group><phase>`: each group split into phase 1 (active,
  exposed soil) and 2 (revegetation).

Class 0 and the groups add up to the total, and the phases to their group.

### `data/land_cover/processed/aggregate/land_cover_mining_adm2_upstream.parquet`

The ADM2 aggregate of the mining extract (`--phase aggregate --product
mining`), in the layout of `land_cover_adm2_upstream.parquet`:
`land_cover_class` is -1 (bucket total), 0, the group ids and the
group-phase ids. `river_pollution_brazil.analysis.panels.adm2_upstream_mining` and the
`mining_bucketed` assembly sources collapse it into `mining_*` area shares.

### `data/land_cover/processed/extract/mining_substances_area_by_class_year.csv`

National mined pixels and area (km²) by raw ABCC class code and year, written
by `scripts/prepare_mapbiomas_mining.py` when it merges the Earth Engine tiles.
