---
type: source
state: current
updated: 2026-11-17
summary: "Record-level SIVEP-Malária notifications from 2004, counted by municipality, year and month, with garimpo cases by local, incoming and abroad"
---

# Malaria (SIVEP)

**Source key:** `malaria`. **Module:** `src/river_pollution_brazil/data/sources/malaria/`.
**Steps:** fetch, preprocess. **Requires:** —.

## What it is and how to run it

Record-level SIVEP-Malária notifications 2004–2024 (Zenodo 20706957) and the
preliminary years from 2025 (Zenodo 20706949, updated monthly; each fetch that
finds the record changed adds a dated snapshot), counted by infection,
residence and notification municipality, with garimpo cases split into local
and incoming workers and infections abroad:

```bash
river_pollution_brazil data fetch      --source malaria
river_pollution_brazil data preprocess --source malaria
```

Outputs: `data/malaria/processed/malaria_adm2.parquet`, cases by infection
municipality and notification month `data/malaria/processed/malaria_adm2_monthly.parquet`,
and the garimpo flow table `data/malaria/processed/malaria_garimpo_flows.parquet`.

## Outputs and columns

Produced by `river_pollution_brazil.data.sources.malaria` from the record-level SIVEP-Malária
notifications 2004–2024 (Zenodo 20706957, `data/malaria/raw/`) and the
preliminary years from 2025 (Zenodo 20706949, from LAI requests, updated
monthly; dated snapshots `data/malaria/raw/preliminary_<YYYY-MM-DD>/`, the
newest read). Outputs stop at the last complete month of notifications: the
yearly tables at the last complete year (2025 in the 2026-10-30 snapshot), the
monthly table at the last complete month (2026-04). Preliminary counts can
still rise with late notifications. A case is a
positive exam (`res_exam` filled and not "Negativo") that is not a
cure-verification slide (`id_lvc` or `tipo_lam` = LVC). A garimpo case has
`cod_ocup` = "Garimpagem" (activity in the prior 15 days; "Mineracao" is not
included). Municipality codes are 6-digit IBGE; SIVEP's 5399xx placeholders
and codes without an IBGE match are treated as missing. `year` is the
notification year.

### `data/malaria/processed/malaria_adm2.parquet`

One row per (`mun_id`, `year`) with any record (14,349 rows through 2025);
absent rows have zero cases. `adm2_panel` carries these columns zero-filled for
2004–2024 and missing outside those years; the panel's spine stops in 2024, so
the preliminary 2025 is only in this table.
The same cases are counted from three sites:

- by infection municipality (Brazil-infected only): `inf_cases`,
  `inf_garimpo`, and its split into `inf_garimpo_local` (living in the
  infection municipality) and `inf_garimpo_incoming` (living in another
  Brazilian municipality), with `inf_garimpo_incoming_other_state`;
- by residence municipality: `res_cases`, `res_garimpo`,
  `res_garimpo_elsewhere` (infected in another Brazilian municipality) and
  `res_garimpo_abroad`;
- by notification municipality: `noti_exams` (all exams, LVC dropped) and
  `noti_positives`. Negatives carry almost no infection or residence site from
  2007, so testing can only be measured here.

Semantics:

- Local + incoming is less than `inf_garimpo` by the cases without a valid
  residence (under 0.1%).
- "Local" cannot be verified without a patient identifier: for local cases
  residence, infection and notification site usually coincide.

### `data/malaria/processed/malaria_adm2_monthly.parquet`

Positives by infection municipality (`mun_id`) and `month` (the first day of
the notification month, from `dt_notif`), for timing around dated events such
as IBAMA raids. Only municipality-months with a case are listed.

- `inf_cases`, `inf_garimpo`, `inf_garimpo_local`, `inf_garimpo_incoming`: as
  in `malaria_adm2.parquet` (incoming: living in another Brazilian
  municipality).
- Notifications are dated when notified, typically days after symptoms start
  and up to about two weeks after infection.

### `data/malaria/processed/malaria_garimpo_flows.parquet`

Garimpo cases by `year`, residence municipality `res_mun_id`, infection
municipality `inf_mun_id` (missing when infected abroad) and `inf_country`
("Brasil" or the country of infection), with `cases` ≥ 1. Includes cases
infected where they live, so it can serve as a destination-choice table.

Semantics:

- Only patients with a valid Brazilian residence are included. Garimpo cases
  of foreign residents, mostly Venezuelans infected in Venezuela (5,391 in
  2004–24), have no residence code and are left out, as they are from the
  `res_` counts.
- Brazil-infected cases without a valid infection code are left out (14 in
  2004–24), so per-year `cases` can fall slightly short of `res_garimpo`.
