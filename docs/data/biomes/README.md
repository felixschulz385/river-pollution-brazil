---
type: source
state: current
updated: 2026-11-17
summary: "IBGE biome polygons, mapped to municipalities and monitoring stations"
---

# Biomes

**Source key:** `biomes`. **Module:** `src/river_pollution_brazil/data/sources/biomes/`.
**Steps:** fetch, preprocess. **Requires:** [`sensor_data.fetch`](../sensor_data/README.md), [`gadm.preprocess`](../gadm/README.md).

## What it is and how to run it

IBGE's biome polygons, downloaded by the fetch; the preprocess maps each municipality and
monitoring station to a biome, using the simplified [GADM boundaries](../gadm/README.md).

```bash
river_pollution_brazil data fetch      --source biomes
river_pollution_brazil data preprocess --source biomes
```

Outputs: `data/biomes/processed/biomes_adm2.parquet` and `biomes_sensor.parquet`.

## Outputs and columns

### `data/biomes/processed/biomes_adm2.parquet`

One row per `mun_id` with a `biome` label, produced by `river_pollution_brazil.data.sources.biomes`
intersecting IBGE's terrestrial biome polygons with GADM ADM2 boundaries.

Semantics:

- `biome` is the biome with the largest intersecting area within the
  municipality (dominant biome by area, not a fractional composition).

### `data/biomes/processed/biomes_sensor.parquet`

One row per `station_code` with a `biome` label, produced by a point-in-polygon
join between monitoring-station coordinates and the same biome polygons.

Semantics:

- Stations that fall just outside every polygon (e.g. coastline
  simplification) are assigned the nearest biome instead of a missing value.
