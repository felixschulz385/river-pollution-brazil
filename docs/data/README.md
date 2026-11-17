---
type: index
state: current
updated: 2026-11-17
summary: "Index of the data sources: source keys, modules, outputs, prerequisites"
---

# Data sources

One page per pipeline source (`python scripts/docs.py new source <key>`): what the dataset is,
where its raw and processed data land, its columns and the caveats that matter. Mechanics live
in module docstrings. Facts only a real run can confirm are marked **needs live data**.

| Page | Source key | Module | Output | Requires |
|---|---|---|---|---|
| [GADM boundaries](gadm/README.md) | `gadm` | `sources/gadm/` | `gadm_simplified.gpkg` | — |
| [Health (DATASUS)](health/README.md) | `health` | `sources/health/` | `health_*.parquet` | — |
| [Climate (ERA5-Land)](climate/README.md) | `climate` | `sources/climate/` | `climate_*.parquet` | `river_network.preprocess`, `sensor_data.preprocess` |
| [Water quality](sensor_data/README.md) | `sensor_data` | `sources/sensor_data/` | `sensor_data.parquet` | `river_network.preprocess`, `gadm.preprocess` |
| [Land cover (MapBiomas)](land_cover/README.md) | `land_cover` | `sources/land_cover/` | `land_cover_*_upstream.parquet` | `river_network.preprocess`, `sensor_data.preprocess` |
| [Population](population/README.md) | `population` | `sources/population/` | `population.parquet` | — |
| [River network](river_network/README.md) | `river_network` | `sources/river_network/` | `river_network_*.parquet` | `gadm.preprocess` |
| [Biomes](biomes/README.md) | `biomes` | `sources/biomes/` | `biomes_adm2`, `biomes_sensor` | `sensor_data.fetch`, `gadm.preprocess` |
| [Geology (SGB)](geology/README.md) | `geology` | `sources/geology/` | `geology_adm2*.parquet` | `gadm.preprocess` |
| [Malaria (SIVEP)](malaria/README.md) | `malaria` | `sources/malaria/` | `malaria_*.parquet` | — |
| [Commodity prices](commodity_prices/README.md) | `commodity_prices` | `sources/commodity_prices/` | `gold_price_*.parquet` | — |
| [Mining permits (ANM)](mining/README.md) | `mining` | `sources/mining/` | `mining_*.parquet` | — |
| [Enforcement (IBAMA)](enforcement/README.md) | `enforcement` | `sources/enforcement/` | `ibama_records`, `enforcement_adm2`, `priority_list_adm2` | — |
| [Protected areas](protected_areas/README.md) | `protected_areas` | `sources/protected_areas/` | `protected_areas*.parquet` | — |
| [Night lights (VIIRS)](nightlights/README.md) | `nightlights` | `sources/nightlights/` | `nightlights_adm2.parquet` | — |
| [Cloud cover (DETER)](cloud_cover/README.md) | `cloud_cover` | `sources/cloud_cover/` | `deter_*_adm2*.parquet` | — |
