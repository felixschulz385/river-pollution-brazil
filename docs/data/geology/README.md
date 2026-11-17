---
type: source
state: current
updated: 2026-11-17
summary: "SGB mineral occurrences and gold provinces and districts, counted per municipality and upstream, with those inside barred protected areas (IGD) counted separately"
---

# Geology (SGB)

**Source key:** `geology`. **Module:** `src/river_pollution_brazil/data/sources/geology/`.
**Steps:** fetch, preprocess. **Requires:** [`gadm.preprocess`](../gadm/README.md).

## What it is and how to run it

The Geological Survey of Brazil's mineral occurrences and gold provinces and
districts (`data/geology/raw/sgb_gold.gpkg`), counted per municipality
(`--product adm2`, the default) or upstream along the river network
(`--product upstream`, which needs the river network). Occurrences inside
protected areas that bar mining and were in force by 2012 (lead 1's IGD) are
counted separately, from the `protected_areas` output:

```bash
river_pollution_brazil data fetch      --source geology
river_pollution_brazil data preprocess --source geology --slurm
river_pollution_brazil data preprocess --source geology --product upstream --slurm
```

Outputs: `data/geology/processed/geology_adm2.parquet` and
`data/geology/processed/geology_adm2_upstream.parquet`.

## Outputs and columns

### `data/geology/processed/geology_adm2.parquet`

One row per `mun_id`, produced by `river_pollution_brazil.data.sources.geology` from the
Geological Survey of Brazil's (SGB) Geobank mineral occurrences and its gold
province and district polygons (`data/geology/raw/sgb_gold.gpkg`).

Columns:

- `area_km2`: municipality area (SIRGAS 2000 / Brazil Polyconic).
- `gold_occurrences`: all gold occurrences, split by economic status into
  `gold_occurrences_unexploited`, `_garimpo`, `_mine` and `_undetermined`.
  `gold_occurrences_alluvial` counts those with an alluvial host (alluvium,
  gravel, eluvium, colluvium, detrital sediment).
- `tin_occurrences`, `tin_occurrences_unexploited`: tin (substance "Estanho")
  occurrences, all and never exploited; the other-minerals placebo.
- `gold_occurrences_protected`, `gold_occurrences_unexploited_protected`,
  `tin_occurrences_protected`: occurrences inside protected areas that bar
  mining and were in force by 2012 (`protected_areas`: `mining_barred` and
  `in_force_2012`). The never-exploited gold count is lead 1's IGD.
- `gold_district_share`, `gold_province_share`: share of the municipality's
  area inside any gold district or province.

Semantics:

- Only the never-exploited occurrences are predetermined geology. Garimpo and
  mine occurrences, and the provinces, were largely recorded or drawn where
  mining already was.
- Occurrence positions are accurate to a few km. Points outside every
  municipality are assigned to the nearest one within 5 km, else dropped.
- Municipalities without occurrences have zero counts.

### `data/geology/processed/geology_adm2_upstream.parquet`

One row per `mun_id` (the 5,564 municipalities matched to river trenches),
produced by `python -m river_pollution_brazil.data.sources.geology preprocess --product upstream`
from the same occurrences and the river network. Each occurrence is placed in
the trench whose drainage polygon contains it (the nearest within 5 km for
points just outside every polygon).

Columns:

- `<group>_upstream_<reach>`: occurrences in the trenches upstream of the
  municipality, for groups `gold`, `gold_unexploited`, `gold_garimpo`,
  `gold_mine`, `gold_alluvial` (as in `geology_adm2`), `tin` (substance
  "Estanho"), and `gold_protected`, `gold_unexploited_protected` and
  `tin_protected` (inside protected areas in force by 2012, as in
  `geology_adm2`), and reaches `50` and `200` km and `all` (unlimited).
- `<group>_upstream_otto4`, `<group>_downstream_otto4`: 0/1, any occurrence
  in an Otto level-4 sub-basin upstream (downstream) of a level-4 sub-basin
  the municipality's trenches lie in, for groups `gold`, `gold_unexploited`,
  `tin`, `gold_unexploited_protected` and `tin_protected`. Moreno-Louzada's
  exposure.

Semantics:

- Reaches are measured along the river network on the shifted distance scale
  of the land-cover ADM2 aggregation: 0 is the upstream end of the trenches
  touching the municipality, and occurrences in those trenches themselves
  (the negative buckets) are not upstream. `geology_adm2` counts the
  occurrences inside the municipality.
- "Upstream" in the Otto binaries follows Pfafstetter coding within the
  level-3 parent: a sub-basin is upstream of a main-stem interbasin (odd last
  digit) with a lower last digit, and nothing is upstream of a tributary (even
  last digit). Deposits in the municipality's own sub-basins do not count, and
  nothing upstream across level-3 boundaries does.
- Each trench is counted once per municipality, at its smallest distance.
- `adm2_panel` carries every column, constant across years.
