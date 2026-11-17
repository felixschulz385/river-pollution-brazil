---
type: source
state: current
updated: 2026-11-17
summary: "ANM Cadastro Mineiro microdata: PLG requests, grants and permits in force by municipality, year and month"
---

# Mining permits (ANM)

**Source key:** `mining`. **Module:** `src/river_pollution_brazil/data/sources/mining/`.
**Steps:** preprocess. **Requires:** —.

## What it is and how to run it

The ANM Cadastro Mineiro (SCM) microdata, counted per municipality and year:
PLG (garimpo permit) requests, grants and permits in force, for all
substances, gold and tin. The ANM firewall blocks scripted downloads, so
`microdados-scm.zip` (from `dadosabertos.anm.gov.br/SCM/microdados/`) is
downloaded in a browser and placed in
`data/mining/raw/anm_scm_microdados_<date>/`; the newest snapshot is used.

```bash
river_pollution_brazil data preprocess --source mining --slurm
```

Outputs: `data/mining/processed/mining_permits_adm2.parquet` (municipality × year) and
`data/mining/processed/mining_requests_monthly.parquet` (requests by municipality and protocol month).

## Outputs and columns

Produced by `river_pollution_brazil.data.sources.mining` from the ANM Cadastro Mineiro (SCM)
microdata (`data/mining/raw/anm_scm_microdados_<date>/microdados-scm.zip`, the
newest snapshot; placed by hand, as the ANM firewall blocks scripted
downloads). Tables read: `Processo`, `ProcessoTitulo`, `ProcessoMunicipio`,
`ProcessoSubstancia` and `Municipio`.

### `data/mining/processed/mining_permits_adm2.parquet`

One row per (`mun_id`, `year`) for every municipality in the SCM list and
1985–2026, zero-filled. For each group `<g>` (`all`; `gold`: ouro, minério de
ouro, ouro nativo; `tin`: estanho, minério de estanho, cassiterita, pirita de
estanho):

- `plg_requests_<g>`: requests for a PLG (permissão de lavra garimpeira) by
  protocol year: request types PLG and change of regime to PLG. ANM's
  availability procedures and public offers of free areas are left out.
- `plg_request_area_ha_<g>`: their area in hectares.
- `plg_grants_<g>`: PLGs first granted in the year (publication of the
  process's earliest PLG title).
- `plg_active_<g>`: PLGs in force at some point in the year, from the grant
  year to the latest PLG expiry.
- `plg_active_area_ha_<g>`: their area.

Semantics:

- A process counts in every municipality it lists; its area is split equally
  across them (the microdata have no polygons).
- A process belongs to a substance group if it lists any of the group's
  substances at any time. "Ouro pigmento" (orpiment) is not gold.
- Renewals and extensions are further titles of the same process: they extend
  the span in force but are not grants. A process whose PLG titles carry no
  expiry is in force for five years from the grant (Lei 7.805/1989, art. 7).
- Cancellations and forfeitures are not dated in the title table, so a PLG
  revoked before its expiry still counts as in force.
- Zero or negative process areas are treated as missing (area 0).
- `adm2_panel` joins every column.

### `data/mining/processed/mining_requests_monthly.parquet`

One row per (`mun_id`, `month`) with at least one PLG request, 1985–2026;
months without a request are absent. `month` is the first day of the protocol
month (timestamp).

- `plg_requests_all`, `plg_requests_gold`, `plg_requests_tin`: the requests of
  `mining_permits_adm2`, by protocol month. Summed over a year's months they
  give the yearly table's `plg_requests_<g>`.

Not joined into `adm2_panel`; the quarterly timing analysis of lead 1 reads it
directly (`src/river_pollution_brazil/analysis/garimpo/laundering.py`).
