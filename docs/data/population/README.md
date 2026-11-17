---
type: source
state: current
updated: 2026-11-17
summary: "IBGE population by municipality and year, read from BigQuery"
---

# Population

**Source key:** `population`. **Module:** `src/river_pollution_brazil/data/sources/population/`.
**Steps:** fetch, preprocess. **Requires:** —.

## What it is and how to run it

Population data is processed through:

```bash
river_pollution_brazil data fetch      --source population --root-dir .
river_pollution_brazil data preprocess --source population --root-dir .
```

The population fetch step pulls raw data from BigQuery and therefore requires appropriate Google Cloud credentials and access to the configured billing project.

The cleaned output is:

- `data/population/processed/population.parquet`

## Outputs and columns

### `data/population/raw/population_raw.parquet`

Raw BigQuery extract from `basedosdados.br_ms_populacao.municipio` joined to
the municipality directory for names.

### `data/population/processed/population.parquet`

Cleaned municipality population table with columns:

- `mun_id`
- `year`
- `sex`
- `age_group`
- `population`
