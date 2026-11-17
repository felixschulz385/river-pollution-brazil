---
type: source
state: current
updated: 2026-11-17
summary: "ANA's BHO 2017 hydrography as a directed network of river trenches, linked to municipalities, stations and Otto basins"
---

# River network

**Source key:** `river_network`. **Module:** `src/river_pollution_brazil/data/sources/river_network/`.
**Steps:** preprocess. **Requires:** [`gadm.preprocess`](../gadm/README.md).

## What it is and how to run it

The river-network workflow has no automated fetch (raw hydrography/GADM files
are placed manually) and is exposed through a single preprocess step:

```bash
river_pollution_brazil data preprocess --source river_network \
  --output-dir data/river_network/processed
```

`--gpkg-path` defaults to `data/river_network/raw/bho_2017_v_01_05_5k.gpkg`
(ANA's "Base Hidrográfica Ourinhos" 2017 v.01.05, 1:5k scale); pass it
explicitly to use a different hydrography geopackage.

Optional arguments allow spatial subsetting and administrative annotation, including:

- bounding box arguments `--min-lon`, `--min-lat`, `--max-lon`, `--max-lat`
- `--gadm-path`
- `--gadm-layer`
- `--gadm-adm2-layer`

Outputs in `data/river_network/processed/` include:

- `river_network_trenches.parquet`
- `river_network_drainage_areas.parquet`
- `river_network_otto_basins.parquet`: Otto Pfafstetter basin codes (levels 1–6) per trench. Rebuild it alone, without the full pipeline, with `python -m river_pollution_brazil.data.sources.river_network otto-basins`.

## Outputs and columns

### `river_network_trenches.parquet`

Main persisted trench table and single source of truth for matrix indexing.

Core columns:

- `trench_id`
- `upstream_node`
- `downstream_node`
- `distance`
- `estuary_distance`
- `system_id`
- `upstream_node_index`
- `downstream_node_index`
- `trench_index`
- `geometry`

### `river_network_drainage_areas.parquet`

One retained drainage polygon per `trench_id`.

Core columns:

- `trench_id`
- `drainage_area`
- `within_brazil`
- `geometry`

### `river_network_trench_adm2_matches.parquet`

Exploded trench-to-ADM2 relation table.

Core columns:

- `trench_id`
- `adm2`

Semantics:

- One row per intersecting trench/ADM2 match.
- This file is only the relation table produced from the spatial join subset.

### `river_network_adm2_dominant_systems.parquet`

One row per ADM2 region, giving its dominant river system.

Core columns:

- `adm2`
- `system_id`

Semantics:

- `system_id` is chosen per ADM2 as the river system with the largest summed
  intersecting trench distance (see `build_adm2_dominant_system_table()`
  below).
- Derived from `river_network_trench_adm2_matches.parquet` joined against
  `river_network_trenches.parquet`'s `system_id`/`distance` columns.

### `river_network_otto_basins.parquet`

One row per `trench_id` with its Otto Pfafstetter basin codes
`otto_basin_l1` ... `otto_basin_l6` (strings), read from the BHO drainage-area
layer's attributes (see `otto_basins.py`).

### `river_network_adm2_otto_basins.parquet`

One row per ADM2 region (`adm2`) with its dominant Otto basin code at each
level (`otto_basin_l1` ... `otto_basin_l6`, strings).

Semantics:

- Per level, the basin with the largest summed `drainage_area` of the ADM2's
  intersecting trenches (from `river_network_trench_adm2_matches.parquet`);
  ties go to the smaller code.
- Levels are resolved independently, so a coarser code need not prefix a finer
  one for regions straddling a basin boundary (0.3% of ADM2 at levels 2/3).
- Written by `write_otto_basin_table()` whenever the trench-ADM2 matches and
  drainage areas exist in the output directory.

### `river_network_system_matrices.pkl`

Python pickle storing sparse graph products keyed by `system_id`.

Top-level keys:

- `node_reachability_matrices`
- `node_distance_matrices`
- `trench_reachability_matrices`
- `trench_distance_matrices`

Matrix order is derived from `river_network_trenches.parquet`.

Semantics:

- Node matrices use the per-system node ordering implied by
  `upstream_node_index` and `downstream_node_index`.
- `node_reachability_matrices[system_id][i, j] == 1` means upstream node `i`
  can reach downstream node `j`.
- `node_distance_matrices[system_id][i, j]` is the along-network distance from
  node `i` to node `j`.
- Trench matrices use `trench_index` within each `system_id`.
- `trench_reachability_matrices[system_id][i, j] == 1` means upstream trench
  `j` drains into downstream trench `i`.
- `trench_distance_matrices[system_id][i, j]` is the along-network distance
  from upstream trench `j` to downstream trench `i`.
- Consumers that want all upstream trenches for a target trench should read the
  row corresponding to that target trench's `trench_index` and map nonzero
  column positions back to trench ids using `river_network_trenches.parquet`.

### `compute_distance_matrices()`

Builds all sparse matrices and writes matrix-index columns back onto
`self.trenches`.

### `build_trench_adm2_table(...)`

Builds `self.trench_adm2_table` as an exploded relation table with columns:

- `trench_id`
- `adm2`

### `build_adm2_dominant_system_table()`

Builds `self.adm2_dominant_system_table` with columns:

- `adm2`
- `system_id`

`system_id` is chosen per ADM2 as the river system with the largest summed
intersecting trench distance.

### `annotate_drainage_areas_with_country_membership(...)`

Adds the `within_brazil` flag to `self.drainage_areas`.
