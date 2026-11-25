---
type: note
state: current
updated: 2026-11-25
line: garimpo
summary: "What is in place for the garimpo line, and the next steps toward evidence for every lead"
---

# Garimpo: work plan

**Purpose.** The data in place and the next steps of the line, in order; the charter names the
next one.

**In place.**

- *The ADM2 panel* (`data/assembly/adm2_panel.parquet`, 1985–2024). It carries:
  - C11 shares, local and upstream;
  - the SGB geology and IGD, local and upstream;
  - SIVEP cases by group;
  - the health outcomes;
  - the gold price in reais;
  - PLG permits;
  - IBAMA enforcement counts;
  - protected-area shares;
  - night lights.
- *Monthly tables:*
  - PLG requests by protocol month (`mining_requests_monthly`);
  - malaria cases by notification month, through the last complete month
    (`malaria_adm2_monthly`).
- *Record-level tables:* the IBAMA records and the SIVEP flow table.
- *Formats:* the source pages in [`docs/data/`](../../../data/README.md).

**Next, toward initial evidence for every lead.**

1. **Lead 4, continued.** The stages have a first pass ([E16](../results.md#e16-demarcation-and-garimpo-inside-indigenous-lands)).
   - Anticipation around PL 191/2020: permit requests over Indigenous lands (ANM
     microdata, SIGMINE polygons), and garimpo inside lands from 2020 with C11's step
     absorbed by year FE.
   - Garimpo inside lands against enforcement presence and the 2019 collapse has run
     ([E19](../results.md#e19-enforcement-presence-and-garimpo-inside-indigenous-lands)): no
     response in 2019, with one post year. More post-2019 years need SIVEP or DETER-B mining
     alerts at the land level.
2. **Malaria importation.** Novelty check first, then the test with the flow table.
3. **Lead 2, continued.** Prediction 5 has a first pass ([E15](../results.md#e15-who-responds-to-what-local-and-incoming-workers)).
   - Prediction 2: a downstream aggregation of mining, for the spread test.
   - The residents' side with fishing dependence: registered fishers and seguro-defeso,
     Bolsa Família.
4. **Lead 3, continued.**
   - Substitute sites beyond 150 km (river distance, residence flows), the large
     operations (Yanomami 2023, the Madeira dredges) as events, and the crew logit.
   - The cloud-cover instrument has run ([E18](../results.md#e18-the-cloud-cover-instrument-for-enforcement)):
     no first stage for all IBAMA fines. Open: the same design on deforestation-type
     fines only (the authors' first stage), which needs the fine types in the record
     tables; after 2016, DETER's cloud masks from INPE on request, or monthly MODIS
     cloud cover by municipality from Earth Engine.
   - DETER-B mining alerts as a monthly garimpo outcome for
     [E14](../results.md#e14-raids-and-displacement) and [E17](../results.md#e17-raid-intensity).
5. **Lead 1, if it stays in.** Permit events (`ProcessoEvento`: rejections,
   cancellations, forfeitures) and the Monitor da Mineração layer (polygons, the MEND
   flag for ghost permits).
6. **Activity measure.** Still untried:
   - monthly VIIRS composites (EOG's VNL monthly, NASA Black Marble VNP46A3);
   - the unmasked annual layers;
   - light at C11 garimpo polygons;
   - the C11 active-phase share (to 2019).
7. **Optional water outcome.** Station turbidity from 2008, or satellite river
   turbidity, as a pollution outcome of upstream garimpo ([E8](../results.md#e8-amazon-station-coverage-for-turbidity)).
