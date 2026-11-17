---
type: note
state: current
updated: 2026-11-16
line: garimpo
summary: "Every dataset the garimpo line uses or plans, its source, use and status, and how each is accessed"
---

# Garimpo: data inventory

**Purpose.** The datasets the line uses or plans, with their status in the pipeline, and how
each source is reached.

| Data | Source | Use | Status |
|---|---|---|---|
| River network, reachability and distance matrices | project (BHO/ANA) | directed links, spread test, travel distances | in pipeline (`river_network`) |
| Water quality, CONAMA violations | ANA monitoring stations | pollution outcomes | in pipeline (`sensor_data`) |
| Hospitalizations, births, deaths by municipality | DATASUS (SIH, SINASC, SIM) | health outcomes | in pipeline (`health`), including SINASC anomalies and APGAR and SIM infant deaths by ICD-10 chapter |
| Land cover incl. a single mining class | MapBiomas Collection 10 | land-cover exposures | in pipeline (`land_cover`); mapping step in 2020 |
| Mining substances (garimpo vs. industrial, by ore) | MapBiomas Collection 11 | garimpo area | in pipeline (`land_cover` with the mining legend); step in 2020 in every group |
| Malaria cases with occupation, infection site, residence | SIVEP-Malária (Saldanha, Zenodo 20706957 and preliminary 20706949, CC BY) | garimpo workers by group; flows; monthly timing | in pipeline (`malaria`: yearly to 2025, monthly to the last complete month, flows; preliminary releases in dated snapshots) |
| Gold occurrences, gold provinces and districts | Geological Survey of Brazil (SGB) | deposit quality, IGD, geology control | in pipeline (`geology`); stream-sediment assays not fetched |
| Mining permits with type, ore, dates, flags | ANM Cadastro Mineiro microdata; MapBiomas Monitor da Mineração | laundering exposure, ghost permits, anticipation | in pipeline (`mining`: PLG requests, grants, PLGs in force); events and the Monitor layer to add |
| Royalty payments (CFEM) | ANM | declared output | not usable for garimpo (E7) |
| Fines, embargoes, seizures, destruction terms | IBAMA Fiscalização open data | enforcement shocks, relapse timing | in pipeline (`enforcement`: records and municipality × year counts, mining and garimpo classes); seizures stop in 2026-05 in the current snapshot |
| Priority List and monitored list | Ministry of the Environment, from the Diário Oficial (Zenodo 8412144, MIT) | E12 control, deterrence spillovers | in pipeline (`enforcement`: municipality × year, 2008–2022); lists from 2023 to add |
| Indigenous lands with stage and dates | FUNAI GeoServer (`tis_poligonais_portarias`), by hand over a Brazilian VPN | IGD, lead 4 | in pipeline (`protected_areas`: boundaries, current stage, the date and act of each stage, and the share of each river trench inside each land; snapshot 2026-10-29) |
| Protected areas with creation dates | CNUC, via INPE TerraBrasilis | IGD, lead 4 | in pipeline (`protected_areas`: boundaries, category, creation year; units up to about 2020) |
| Gold price | World Bank Pink Sheet × BCB BRL/USD rate | price shock | in pipeline (`commodity_prices`) |
| Gold-buying points (DTVM/PCO) | ANM, Central Bank | laundering exposure by site | to add |
| Registered fishers, closed-season payments | fisheries registry, federal transparency portal | fishing dependence | to add |
| Bolsa Família payments | federal transparency portal | residents' transfer income | to add |
| Roads and airstrips | OSM/DNIT; published mappings of clandestine airstrips | access cost | to add |
| Garimpeiro occupation; formal mining employment | Census 2010/2022; RAIS | wage proxy | to add |
| River stage | ANA HidroWeb gauges | drought | optional |
| Mining alerts | INPE DETER | re-entry within a year | optional |
| Night lights | EOG VIIRS annual composites (VNL v2.1, v2.2) | garimpo activity, lit dredges and camps | in pipeline (`nightlights`: municipality × year, 2012–2025, whole municipality, near gold, barred areas); fails the measurement check (E13) |

## Sources and access

- **HPC access.** sciCORE compute nodes have no internet, but the transfer node
  `transfer12.scicore.unibas.ch` does. Anything with a direct URL is fetched there;
  manual downloads go from the laptop with `rsync` to transfer12.
- **MapBiomas mining substances (C11).**
  - *Asset:*
    `projects/mapbiomas-public/assets/brazil/lulc/collection11/mapbiomas_brazil_collection11_mining_substances_v1`.
  - *Bands:* `classification_1985` … `classification_2025` (41 bands), EPSG:4326 on the
    MapBiomas grid.
  - *Codes ABCC:* A = 1 garimpo, 2 industrial; B = 1 exposed soil, 2 revegetation; CC =
    substance (15 gold, 14 tin, 09 copper, 24 precious stones, 58 atypical, 59 no
    substance).
  - *Legend:* the CSV in `data/land_cover/auxiliary/`, from MapBiomas's legend-code page.
  - *Export:* platform downloads fail and the Earth Engine Python login is blocked for
    this account. The export therefore runs from the Code Editor
    (`scripts/gee_export_mapbiomas_mining.js`) as uint16 tiles to Google Drive.
    - The tiles in `data/land_cover/raw/mapbiomas11_mining_tiles/` are 61 non-empty
      tiles (Drive zip md5 `1796088b…`).
    - Their 2025 band reproduces the Earth Engine Console's Itaituba class counts to
      within 0.2%.
  - *Pipeline:*
    - `scripts/prepare_mapbiomas_mining.py` merges the tiles into one GeoTIFF per year
      (`data/land_cover/raw/mapbiomas11_mining/`, 0 = no mining). It also writes the
      pipeline legend and the national area by class and year.
    - The legend (`src/river_pollution_brazil/data/sources/land_cover/mining.py`) groups codes into garimpo
      gold, garimpo of unknown substance (58/59), other garimpo, industrial gold and
      other industrial, each split into active and revegetating.
    - The land-cover extract and ADM2 aggregation run unchanged on it, producing
      `land_cover_mining.parquet` and `land_cover_mining_adm2_upstream.parquet`.
    - `panels.adm2_upstream_mining` gives kernel-weighted upstream shares per
      municipality-year.
- **SIVEP-Malária** (Saldanha, CC BY): 2004–2024 from Zenodo 20706957 in
  `data/malaria/raw/`; the preliminary years from 2025 (from LAI requests, updated
  monthly) from Zenodo 20706949, in dated snapshots `data/malaria/raw/preliminary_<date>/`
  (2025 complete, 2026 to 25 May in the 2026-10-30 snapshot).
  - *Contents:* record-level notifications with activity in the prior 15 days
    (`cod_ocup`, "Garimpagem"), municipality of residence, probable municipality and
    locality of infection, and country of infection.
  - *Coding:* coded fields are stored as labels, and municipality codes are 6-digit IBGE
    (5399xx are placeholders). There is no patient identifier (`id_pacie` is age).
    Negative exams are included.
  - *Pipeline:* the `malaria` source.
    - `data fetch` downloads and md5-verifies the yearly files, and adds a preliminary
      snapshot when the record has changed.
    - `data preprocess` writes `malaria_adm2.parquet` (sparse: zero-fill against the
      panel), `malaria_adm2_monthly.parquet` (by notification month) and
      `malaria_garimpo_flows.parquet` (Brazilian residents only). Outputs stop at the
      last complete month, the yearly tables at the last complete year.
    - Formats are in the source pages in [`docs/data/`](../../../data/README.md).
- **SGB gold geology** (fetched 2026-10-27), in `data/geology/raw/sgb_gold.gpkg`.
  - *Source:* the SGB geoportal's ArcGIS REST services:
    - all 36,484 Geobank mineral occurrences (4,478 gold);
    - 20 gold provinces and 94 gold districts, apparently from the Informe de Recursos
      Minerais *Províncias e Distritos Auríferos do Brasil* (Série Ouro 18, 2022).
  - *Gold occurrences by economic status:* 1,103 garimpo, 332 mine, 1,073 never
    exploited, 1,970 undetermined; 686 alluvial by host material.
  - *Accuracy:* positions are mostly digitized from 1:250,000 and 1:100,000 sheets, so
    they are accurate to a few km. `DATA_CADASTRO` is the database entry date (2000–06),
    not the discovery date.
  - *Pipeline:* the `geology` source writes `geology_adm2.parquet`: counts by status,
    alluvial counts, and district and province area shares. With `--product upstream`
    it writes `geology_adm2_upstream.parquet`: counts upstream along the river network
    within 50 km, 200 km and without limit, and the Otto-4 upstream and downstream
    binaries.
  - *Not fetched:* SGB stream-sediment gold assays (`geoquimica_ouro`): 71,621 samples
    since 2012 and 25,428 / 13,096 earlier samples in the ppm / ppb layers, which may
    overlap. The table also has Hg.
- **Monitor da Mineração process layer** (snapshot 2026-10-26), in
  `data/mining/raw/mapbiomas_monitor_processos_2026-10-26/geoserver.zip`.
  - *Contents:* 270,877 ANM processes; 21,836 garimpo, 15,461 of them gold.
  - *Caveats:*
    - It is a current snapshot, so expired processes are probably missing.
    - `ano` is the process-number year.
    - The municipality, Indigenous-land and protected-area ID fields are broken by the
      export; recompute them spatially.
  - *Flags defined in MapBiomas's factsheet:*
    - transbordo (`transborda`, mining beyond the permit limits);
    - temporal inconsistency (mining before the authorization's validity);
    - CFEM "quitado" (any CFEM payment in the last six months);
    - restricted areas (`em_area_re`, including all strict-protection conservation
      units);
    - MEND, "Mineração Esperada Não Detectada" (mining expected but not detected).

    The mapping of `mend` and `permissao_` to columns is unconfirmed, and there is no
    attribute dictionary. The contact is contato@mapbiomas.org.
- **ANM Cadastro Mineiro microdata** (extract of 2026-10-25), in
  `data/mining/raw/anm_scm_microdados_2026-10-26/` (checksums verified).
  - *Source:* `dadosabertos.anm.gov.br/SCM/microdados/microdados-scm.zip` (181 MB,
    updated daily, 1934 onward), joined to SIGMINE on `DSProcesso`.
  - *Access:* the firewall returns 403 to scripted downloads, including from transfer12.
    Download it in a browser and rsync it.
  - *`ProcessoEvento.txt`* (about 1.1 GB, `;`-separated, CP-1252): process, event ID,
    event date, note, and the Diário Oficial extract. `Evento.txt` describes about 2,900
    event codes: PLG filed = 333; rejections = 334, 335, 337, 388; PLG grant published =
    513; PLG renewal = 523.
  - *`ProcessoTitulo.txt`:* title number, legal-document type (2 = PLG), situation
    (outorgado, renovado, caduco, cancelado, cassado, …), publication and expiry dates.
  - *`Processo.txt`:* active flag `BTAtivo`. About 71% of the first 88,000 rows are
    inactive, so extinct processes are included, unlike the Monitor and SIGMINE active
    layers.
  - *Documentation:* dictionary `metadados-microdados-scm.ods`; entity-relationship
    diagrams `mer-microdados-scm.pdf`.
  - *Polygons including inactive processes and garimpo reserves:* SIGMINE on dados.gov.br.
- **Night lights (VIIRS), tested ([E13](../results.md#e13-night-lights-as-a-garimpo-activity-measure)).** A
  possible activity measure: mined area says where garimpo is; light says whether it is
  worked in a given year. The price and
  policy designs need exactly that year-to-year activity ([E10](../results.md#e10-garimpo-supply-and-the-gold-price)).
  - *Why it might work:*
    - dredges and rafts run around the clock on generators with work lights;
    - camps and the river towns that serve them (Itaituba, Creporizinho,
      Jacareacanga) are lit;
    - VIIRS detects lit fishing boats at sea, so a cluster of lit dredges is plausibly
      visible.
  - *Why it might not:*
    - pit sites, sites under canopy and generator-only camps are likely below detection
      in a 750 m pixel;
    - cloud cover removes many Amazon nights, especially in the wet season;
    - dry-season fires are bright and correlated with clearing and mining;
    - the annual composites filter out short-lived and dim lights, which may be the
      mining signal;
    - pixels near a site mix the mine with the town that serves it.
  - *Coverage:* VIIRS from 2012. DMSP (1992–2013) is coarse and saturates, and
    harmonized DMSP–VIIRS series splice in 2013, where the price and policy variation
    sits.
  - *Access:* EOG's annual composites (VNL), downloaded by hand behind EOG's login:
    - v2.1 (2012–2021) is read from the growth-and-temperature project's copies;
    - v2.2 (2022 onward) is in `data/nightlights/raw/eog_vnl_2026-10-29/`.
    - Black Marble is on Google Earth Engine, the route used for the C11 export.
  - *Result:* the annual masked composites fail the check. Barred areas near gold are
    dark, and light near gold does not track garimpo cases (E13).
  - *Not yet tried:*
    - light at C11 garimpo polygons and in river trenches;
    - known dredge rivers (Tapajós, Madeira, Uraricoera);
    - monthly or unmasked composites.
  - *Daytime alternative already in the panel:* C11 splits each mining class into an
    active phase (exposed soil) and revegetation (`local_c11_garimpo_gold_active`,
    `c11_garimpo_gold_active_<reach>`). It has not been used as an activity measure yet.
