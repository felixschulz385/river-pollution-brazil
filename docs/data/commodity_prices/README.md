---
type: source
state: current
updated: 2026-11-17
summary: "World Bank Pink Sheet gold price and the BCB BRL/USD rate, monthly and annual, in USD and BRL"
---

# Commodity prices

**Source key:** `commodity_prices`. **Module:** `src/river_pollution_brazil/data/sources/commodity_prices/`.
**Steps:** fetch, preprocess. **Requires:** —.

## What it is and how to run it

The World Bank Pink Sheet gold price and the Banco Central do Brasil's
BRL/USD rate (SGS series 1), both downloaded on every fetch:

```bash
river_pollution_brazil data fetch      --source commodity_prices
river_pollution_brazil data preprocess --source commodity_prices
```

Outputs: monthly and annual gold prices in USD and BRL, with logs,
`data/commodity_prices/processed/gold_price_{monthly,annual}.parquet`.

## Outputs and columns

Produced by `river_pollution_brazil.data.sources.commodity_prices` from the World Bank's monthly
Commodity Price Data (the Pink Sheet, nominal gold price in USD per troy
ounce, `data/commodity_prices/raw/cmo_historical_data_monthly.xlsx`) and the
Banco Central do Brasil's SGS series 1 (daily PTAX sell rate, BRL per USD,
from 1994-07-01, `bcb_sgs_1_brl_usd_daily.parquet`). Both are re-downloaded
on every fetch, as the Pink Sheet is revised monthly.

### `data/commodity_prices/processed/gold_price_monthly.parquet`

One row per (`year`, `month`) with both series: `gold_usd_oz`, `brl_per_usd`
(mean of the month's daily rates), `gold_brl_oz` (their product),
`log_gold_usd` and `log_gold_brl`.

### `data/commodity_prices/processed/gold_price_annual.parquet`

One row per `year` with all twelve months (1995 onward): the means of the
monthly `gold_usd_oz`, `brl_per_usd` and `gold_brl_oz`, the logs of the
annual means `log_gold_usd` and `log_gold_brl`, and `months`. `adm2_panel`
joins `gold_usd_oz`, `gold_brl_oz`, `log_gold_usd` and `log_gold_brl` by year.
