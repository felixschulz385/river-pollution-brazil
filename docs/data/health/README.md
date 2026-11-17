---
type: source
state: current
updated: 2026-11-17
summary: "DATASUS hospitalizations (SIH), births (SINASC) and deaths (SIM) by municipality and year, scraped from TabNet"
---

# Health (DATASUS)

**Source key:** `health`. **Module:** `src/river_pollution_brazil/data/sources/health/`.
**Steps:** fetch, preprocess. **Requires:** —.

## What it is and how to run it

DATASUS data through TabNet: SIH hospitalizations, SINASC births and SIM deaths, by
municipality and year.

```bash
river_pollution_brazil data fetch      --source health --subtype all
river_pollution_brazil data preprocess --source health --subtype all
```

Supported subtypes are `hospitalization`, `birth` and `mortality`. The fetch scrapes
TabNet with Selenium (add `--headless` to hide the browser) and needs internet: run it
in an interactive session with the HTTP proxy, or on a local machine and copy
`data/health/raw/` back with `rsync` (the raw folders carry the manifests). TabNet is
slow (15–25 s per form page) and flaky:

- A rerun skips every batch marked `completed` in its manifest and present on disk, and
  retries only failed or missing ones. The SINASC and SIM fetchers read the available
  years from the form, so a rerun adds new years.
- `hospitalization` also plans the SIH totals and ICD-chapter requests; a newly complete
  SIH year is fetched for all three.
- If the fetch stops with `DATASUS morbidity-list form ... is missing N of M configured
  values`, the form loaded only partially; rerun it.
- A failed year listing falls back to a fixed year range and rewrites the manifest, so
  check the manifests afterwards:

```bash
grep -c '"pending"\|"failed"' data/health/raw/SIH_*/manifest.jsonl   # expect 0
grep -c '"completed"' data/health/raw/birth_outcome_*/manifest.jsonl data/health/raw/mortality_age_*/manifest.jsonl data/health/raw/infant_deaths_icd10/manifest.jsonl
```

Then preprocess, rebuild `adm2_panel` and re-run `notebooks/health/01_descriptives.ipynb`.

Derived health outputs, in `data/health/processed/`:

- `health_birth_weight.parquet`, `health_gestational_duration.parquet`,
  `health_congenital_anomaly.parquet`, `health_apgar_1.parquet`,
  `health_apgar_5.parquet`: SINASC births by category
- `health_births.parquet`: the births summary (`--subtype birth_summary`)
- `health_mortality.parquet`, `health_infant_deaths.parquet`: SIM deaths by age
  band, and infant deaths by ICD-10 chapter
- `health_hospitalizations.parquet`, `health_hospitalizations_icd10_chapter.parquet`,
  `health_hospitalizations_selected_morbidity_list.parquet`: SIH hospitalizations

## Outputs and columns

Produced by `river_pollution_brazil.data.sources.health` from DATASUS TabNet tables by residence
municipality (`mun_id`, 6-digit IBGE) and year. Municipalities a year's table
does not list stay absent.

### `data/health/processed/health_births.parquet`

SINASC births summary, one row per (`mun_id`, `year`), 1994 onward:

- `births`; `births_low_weight` (< 2,500 g) over `births_weight_known`;
  `births_preterm` (< 37 weeks) over `births_gestation_known`. The `*_known`
  denominators exclude "Ignorado".
- `births_anomaly`: congenital anomaly detected at birth ("Sim"), with
  `births_anomaly_ignored`.
- `births_apgar{1,5}_below_6`, `births_apgar{1,5}_below_8`: APGAR score at 1
  and 5 minutes below 6 and below 8, with `births_apgar{1,5}_ignored`.

Semantics:

- TabNet bins APGAR as 0–2, 3–5, 6–7 and 8–10, so the usual "below 7" cut is
  not available.
- The anomaly and APGAR columns are present only when their tables
  (`health_congenital_anomaly.parquet`, `health_apgar_1.parquet`,
  `health_apgar_5.parquet`) are processed.
- Preterm counts are comparable from 2012: SINASC's gestation coding changes in
  2011.
- Coverage (national, TabNet as of 2026-10-28): the anomaly field starts in 1999,
  with no "Ignorado" category in 1999–2000; its known share is 89–92% in
  2001–05 and at least 95% from 2006. APGAR is known for 58–86% of births in
  1994–98, 89–93% in 1999–2004 and at least 95% from 2009. The anomaly rate
  rises from 6.1 per 1,000 births (2004) to 10.2 (2023), so it carries a
  detection trend.

### `data/health/processed/health_infant_deaths.parquet`

SIM infant deaths (under 1 year, form `inf10br`) by ICD-10 chapter, one row
per (`mun_id`, `year`), 1996 onward: `infant_deaths` (all causes),
`infant_deaths_congenital` (chapter XVII), `infant_deaths_ill_defined`
(XVIII), `infant_deaths_external` (XX, V01–Y98) and
`infant_deaths_nonexternal` (all but XX). A chapter absent from a year's table
counts as zero. TabNet lists only municipality-years with an infant death;
`adm2_panel` carries these columns zero-filled for 1996–2024, and the births
summary's columns as they are.
