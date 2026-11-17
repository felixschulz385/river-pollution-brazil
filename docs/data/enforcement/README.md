---
type: source
state: current
updated: 2026-11-17
summary: "IBAMA fines, embargoes, seizures and destruction terms with mining and garimpo flags, and the Priority List of Amazon municipalities"
---

# Enforcement (IBAMA)

**Source key:** `enforcement`. **Module:** `src/river_pollution_brazil/data/sources/enforcement/`.
**Steps:** fetch, preprocess. **Requires:** —.

## What it is and how to run it

IBAMA's Fiscalização open data: fines, embargoes, seizures and destruction
terms, cleaned into one record table (no personal data) with mining and garimpo
flags from the descriptions, and counted per municipality and year. The portal
(`dadosabertos.ibama.gov.br`) blocks requests from outside Brazil, so the files
are downloaded over a Brazilian connection and placed, with their provenance,
schema and checksum files, in `data/enforcement/raw/ibama_<YYYY-MM-DD>/`; the
newest complete snapshot is used.

```bash
river_pollution_brazil data preprocess --source enforcement --slurm
```

Outputs: `data/enforcement/processed/ibama_records.parquet` and
`data/enforcement/processed/enforcement_adm2.parquet`.

The same source carries the Ministry of the Environment's Priority List of
Amazon municipalities for deforestation control, and the monitored list of
those that left it, for 2008–2022 (Zenodo record 8412144, transcribed from the
Diário Oficial), recoded to municipalities against GADM:

```bash
river_pollution_brazil data fetch --source enforcement
river_pollution_brazil data preprocess --source enforcement --product priority_list
```

Output: `data/enforcement/processed/priority_list_adm2.parquet`.

## Outputs and columns

Produced by `river_pollution_brazil.data.sources.enforcement` from IBAMA's Fiscalização open data
(`dadosabertos.ibama.gov.br`), placed by hand in a dated snapshot folder
`data/enforcement/raw/ibama_<YYYY-MM-DD>/` (the portal blocks requests from
outside Brazil). The folder's `PROVENANCE.md` and `SCHEMA.md` document the
download, the formats, the keys and the coverage; the newest complete snapshot
is read. Tables read: fines (`auto_infracao`, one CSV per year), embargoes
(`termo_de_embargo`), seizures (`apreensao`) with their seized items (`bem`),
and destruction terms (`termo_destruicao_inutilizacao`) with their destroyed
items (`bem_destruido`).

### `data/enforcement/processed/ibama_records.parquet`

One row per fine, embargo, seizure or destruction term that is not cancelled,
deleted or replaced (`SIT_CANCELADO`/`ST_CANCELADO` = "N"). Names, CPF/CNPJ,
plates and free text are dropped.

- `action`: `fines`, `embargoes`, `seizures` or `destructions`.
- `record_id`: `seq:<system ID>`, or `code:<printed code>-<series>` for
  records from the AIe app without a system ID. Unique within an action.
- `date`, `year`: the fine, embargo, seizure or destruction date. Dates before
  1977 or after the snapshot (typos such as 2925) are missing.
- `mun_id` (6-digit IBGE), `uf`: where the action took place.
- `lon`, `lat`: the record's point. Pairs outside Brazil's bounding box are
  swapped back if swapped, and missing otherwise (0/0, typos).
- `value_brl`: the fine as set by the agent (fines), or the value of the seized
  or destroyed goods; nominal reais.
- `area_ha`: embargoed area (embargoes). `lifted_date`: date the embargo was
  lifted, if it was.
- `items`: number of seized or destroyed items on the term (seizures and
  destructions).
- `operation`: operation name; `operation_code`, `operation_seq`: the
  enforcement action's code and system ID, which link records of one operation
  (destruction terms rarely reference a fine, as equipment is often destroyed
  with no offender identified).
- `fine_seq`, `fine_code`: the fine a term references (for fines, their own
  IDs). IDs are trimmed, upper-cased and stripped of float formatting.
- `mining`, `garimpo`: mining terms in the description fields (fines: the
  description and the offence text; terms: their description, complementary
  information and justification) or in the type and description of the term's
  items. `garimpo` matches garimp*, ouro, mercúrio or cassiterita; `mining`
  adds lavra, mineração, minério and extraction of minerals. Text is
  lower-cased and accent-folded, and names are removed first: places (Ouro
  Preto, São José do Ouro), farms (Fazenda Estrela de Ouro), the colour, and
  mercury-vapour lamps. Location fields are not searched, as they carry place
  names (Lavras, the Transgarimpeira road). A few watercourse names (Igarapé do
  Ouro) still match. Every garimpo record is a mining record.

### `data/enforcement/processed/enforcement_adm2.parquet`

One row per (`mun_id`, `year`) with at least one located record, up to the
last full year before the snapshot. For each class `<c>` (`all`, `mining`,
`garimpo`):

- `ibama_fines_<c>`, `ibama_fine_value_brl_<c>`: fines and their summed value.
- `ibama_embargoes_<c>`, `ibama_embargo_area_ha_<c>`: embargoes and their
  summed area.
- `ibama_seizures_<c>`: seizure terms.
- `ibama_destructions_<c>`: destruction terms.

Semantics:

- Each action's columns are 0 from the year the action is recorded (fines
  1996, embargoes 2000, seizures 2005, destruction terms 2014) and missing
  before. `adm2_panel` joins every column and fills the same years with 0.
- Seizure records stop when IBAMA's seizure export was last refreshed (2026-05
  in the 2026-10-29 snapshot); the table's last year is complete for every
  action.
- Records count where they took place, by their own municipality code.

### `data/enforcement/processed/priority_list_adm2.parquet`

The Ministry of the Environment's Priority List of Amazon municipalities for
deforestation control (Decreto 6.321/2007; portarias from MMA 28/2008), and the
list of municipalities that left it with deforestation "monitored and under
control". Read from `data/enforcement/raw/priority_list/priority_list.csv`,
Zenodo record 8412144 (v1.0.0, MIT license; `record.json` holds the record's
metadata), which transcribes the lists in force each year 2008–2022 from the
Diário Oficial. Fetched with `data fetch --source enforcement`.

One row per (`mun_id`, `year`) for the 75 municipalities on either list in any
year, every year 2008–2022.

- `priority_list`: 1 if on the Priority List that year, else 0.
- `priority_monitored`: 1 if on the monitored list that year, else 0. Never
  both.

Semantics:

- The record's IBGE codes come from a join on names alone (Buritis RO also gets
  Buritis MG's code; Rio Branco AC a code in MT). Rows are recoded from the
  state and the accent-folded name against GADM's municipalities; Rorainópolis,
  listed under RO, is in RR. An unmatched row stops the preprocess.
- The record's `portaria` column is not used (some dates are wrong).
- The Cerrado list is left out. The lists from 2023 (Portaria MMA 834/2023,
  70 municipalities; GM/MMA 1.202/2024, 81) are not in the record.
- `adm2_panel` joins both columns and fills 2008–2022 with 0.
