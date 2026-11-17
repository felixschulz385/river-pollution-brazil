---
type: source
state: current
updated: 2026-11-17
summary: "ANA water-quality samples from the monitoring stations, cleaned and joined to GADM and the river network"
---

# Water quality

**Source key:** `sensor_data`. **Module:** `src/river_pollution_brazil/data/sources/sensor_data/`.
**Steps:** fetch, preprocess. **Requires:** [`river_network.preprocess`](../river_network/README.md), [`gadm.preprocess`](../gadm/README.md).

## What it is and how to run it

Water-quality processing is organized into a fetch stage (scrape raw data,
export it to parquet) and a single preprocess stage (clean the raw parquet,
then join it with GADM/river_network into the final panel):

```bash
river_pollution_brazil data fetch      --source sensor_data --root-dir .
river_pollution_brazil data preprocess --source sensor_data --root-dir .
```

`fetch` has no GADM/river_network dependency; `preprocess` does (it needs
both preprocessed first -- pass `--chain` to run them automatically).

The water-quality fetch pipeline supports additional options for browser execution and partial reruns, including:

- `--headless`
- `--keep-browser-on-error`
- `--single-station`
- `--fetch-mode`
- `--preprocess-workers`
- `--preprocess-backend`

Outputs: `data/sensor_data/processed/aggregate/sensor_data.parquet`, and the
transformation metadata of the cleaning step,
`data/sensor_data/processed/extract/water_quality_cleaning/sensor_data_water_quality_transformations.json`.
