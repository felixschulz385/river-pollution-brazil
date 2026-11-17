---
type: source
state: current
updated: 2026-11-17
summary: "FUNAI Indigenous lands with their stages and CNUC conservation units, with mining bars and shares per municipality and river trench"
---

# Protected areas

**Source key:** `protected_areas`. **Module:** `src/river_pollution_brazil/data/sources/protected_areas/`.
**Steps:** fetch, preprocess. **Requires:** —.

## What it is and how to run it

Indigenous lands from FUNAI, with the date of each stage, and conservation units
(CNUC) from INPE TerraBrasilis, one polygon per area, with whether mining is
barred there, since when, and whether the area was in force by 2012, and their
area shares per municipality. Geology needs the merged areas, so this source
runs first. The fetch downloads the conservation units. FUNAI's GeoServer does
not answer from the HPC, so its `tis_poligonais_portarias` layer is downloaded
by hand over a Brazilian VPN into `data/protected_areas/raw/funai_<date>/`.

```bash
river_pollution_brazil data fetch      --source protected_areas
river_pollution_brazil data preprocess --source protected_areas --slurm
river_pollution_brazil data preprocess --source protected_areas --slurm --product trenches
```

Outputs: `data/protected_areas/processed/protected_areas.parquet`,
`data/protected_areas/processed/protected_areas_adm2.parquet` and, with
`--product trenches`, the share of each river trench inside each area
(`protected_areas_trenches.parquet`).

## Outputs and columns

Produced by `river_pollution_brazil.data.sources.protected_areas` from two inputs:

- **Indigenous lands:** FUNAI's `tis_poligonais_portarias` layer, placed by
  hand in `data/protected_areas/raw/funai_<date>/` (the newest snapshot holding
  `tis_poligonais_portarias.zip`; provenance in its `PROVENANCE.md`). One
  polygon per land with its current stage, modality and the date and act of
  each stage.
- **Conservation units:** the CNUC polygons from INPE TerraBrasilis
  (`terrabrasilis.dpi.inpe.br/geoserver`, WFS), clipped to the Legal Amazon and
  to each biome (`data/protected_areas/raw/terrabrasilis_protected_areas.gpkg`,
  one layer per WFS layer), with each unit's creation year. The layers include
  units created up to about 2020.

### `data/protected_areas/processed/protected_areas.parquet`

GeoParquet (EPSG:4326), one row per area:

- `area_id`: `ti:<FUNAI code>` or `uc:<n>` (units sorted by name).
- `kind`: `indigenous_land` or `conservation_unit`.
- `name`, `category` (units: the CNUC category; Indigenous lands: the
  modality, e.g. Tradicionalmente ocupada, Reserva Indígena), `group` (`PI`
  integral protection, `US` sustainable use), `sphere` (federal, state,
  municipal), `stage` (Indigenous lands: Em Estudo, Delimitada, Declarada,
  Homologada, Encaminhada RI, Regularizada), `year_created` (conservation
  units: the first year in `ano_cria`).
- `date_declared`, `date_homologated`: Indigenous lands' declaratory ordinance
  and homologation decree, where FUNAI records them.
- `year_barred`: the year mining became barred. Units: the creation year.
  Indigenous lands: the year of the first declaration, homologation or registry
  date (many older lands were homologated without a declaratory ordinance).
  Missing when the area is not barred or the land has none of these dates.
- `mining_barred`: mining has no legal option. Indigenous lands from the
  declaration onward (by stage, or by a declaration, homologation or registry
  date where FUNAI's stage lags its dates); integral-protection units and extractive reserves (SNUC,
  art. 18 §6). APAs, national forests (where mining is licensed), RDS, ARIEs
  and RPPNs do not count.
- `in_force_2012`: in force by the end of 2012, before the 2013 good-faith
  rule. Units created by 2012; barred Indigenous lands with `year_barred` up to
  2012. Barred lands without dates count when homologated or regularised (old
  reserves and three old Mato Grosso lands), not when a reserve is still being
  acquired (Encaminhada RI).

Semantics:

- A unit's pieces (one per region layer) are merged by name, category, sphere
  and year. Stray lines and degenerate rings are dropped and the polygons
  repaired.
- FUNAI's polygons overlap where a land under revision covers its original;
  the shares below take the union, so overlaps count once.

### `data/protected_areas/processed/protected_areas_adm2.parquet`

One row per `mun_id`, the share of the municipality's area in areas that bar
mining:

- `indigenous_land_share`: Indigenous lands.
- `conservation_barred_share`: integral-protection units and extractive reserves.
- `protected_share`: either (the union, so overlaps count once).
- `protected_2012_share`: those in force by 2012.

`adm2_panel` carries every column, constant across years. The deposits inside
these areas (lead 1's IGD) are counted in the geology outputs.

### `data/protected_areas/processed/protected_areas_trenches.parquet`

Written by `data preprocess --source protected_areas --product trenches` (after
the areas, with `river_network`'s drainage polygons). One row per (`area_id`,
`trench_id`) for every Indigenous land at any stage (pending ones included) and
every conservation unit that bars mining:

- `trench_share`: the share of the trench's drainage polygon inside the area
  (pairs below 10⁻⁶ dropped).

A trench table's counts (e.g. C11 mining pixels in `land_cover_mining.parquet`)
times `trench_share`, summed by area, give the measure inside each area. This
assumes the counts are spread evenly within a trench.
