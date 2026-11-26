---
type: charter
state: active
updated: 2026-11-25
line: garimpo
branch: line/garimpo
summary: "What drives garimpo supply in the Amazon, who responds, and which lever reduces it; every lead has initial evidence and the framing call is open"
---

# Garimpo

**Question.** What drives the supply of illegal gold mining (*garimpo*) in the Brazilian
Amazon, who responds, and which policy lever reduces it once displacement and relapse are
counted?

**Why now.** The [pollution](../pollution/README.md) and [health](../health/README.md) lines
found no credible downstream health effect of mining, and no mercury readings in the Amazon to
look for one. The project's directed river network and record-level malaria data (SIVEP, with
occupation, residence and infection site) measure garimpo and its workers directly, so the
question turns to supply.

**Scope.** A model of two groups (mobile outside crews; local residents choosing between mining
and a traditional economy that mining erodes), and three levers, each a shock to one part of
it: laundering policy and the gold price received, enforcement, and Indigenous-land
demarcation. Outcomes: MapBiomas C11 garimpo area (to 2019), SIVEP garimpo malaria cases by
group, ANM mining permits. Health is a consequence, not the headline.

**State.** Active. Every lead has initial evidence; which lever carries the paper is decided
next (the framing call). The leads were written up after their results, so all evidence is
descriptive ([`results.md`](results.md)).

| Part | Status | Main result so far | Evidence |
|---|---|---|---|
| Measurement of garimpo | done | SIVEP measures garimpo workers where malaria is transmitted; C11 area grows on a smooth trend and steps in 2020; never-exploited SGB gold locates garimpo; VIIRS annual composites do not see it | E3, E5, E6, E13 |
| Lead 1: gold price | done | Garimpo does not follow the price within municipalities | E10 |
| Lead 1: laundering rules | done | Permits move by year, but not when the 2013 rule starts; garimpo follows neither date | E11 |
| Lead 3: enforcement collapse | done | Where IBAMA had been present, fines fell after 2019 and garimpo cases rose, mostly incoming crews; not the Priority List, and it holds through 2025 | E12 |
| Lead 3: raids and displacement | first pass | Neither a single raid nor sustained raiding measurably lowers garimpo malaria at the site, next door or within 150 km; neighbours with garimpo are not deterred | E14, E17, E18 |
| Lead 2: crews and residents | first pass | Drought and upstream garimpo do not move local workers more than incoming ones; incoming workers gain on local ones in deposit municipalities as the price rises, which cannot be told from a trend | E5, E12, E15 |
| Lead 4: demarcation | first pass | Declaration and homologation do not move garimpo inside lands; garimpo sits in a few large, long-regularised lands and surges after 2019; the 2019 enforcement presence does not move it inside lands (one post year) | E16, E19 |
| Pollution and health lines | done | No credible downstream health effect of mining; metal violations rise with upstream pasture and mining; mercury is not measured in the Amazon | E1, E2, E4, E9 |

**Next:** what stays open before the framing call (details in the
[work plan](notes/work-plan.md)):

- Lead 2: the downstream-spread test, and fishing dependence for the residents' side.
- A novelty check on malaria importation by miners.
- Lead 3: displacement beyond 150 km (river distance, residence flows, the large operations as
  events), and the cloud-cover instrument for fines (DETER's cloud masks are in the pipeline
  for 2005–2016 only).

**Branch.** `line/garimpo`, from `master`.

## Documents

<!-- docs:begin docs dir=. recursive -->
| Doc | Type | State | Updated | Summary |
|---|---|---|---|---|
| [results](results.md) | results | current | 2026-11-25 | Garimpo is measured only by SIVEP after 2019; it follows neither the gold price nor the laundering rules; the 2019 enforcement collapse raised it where IBAMA had been present; raids and demarcation stages show no effect |
| [outline](outline.md) | outline | current | 2026-11-25 | The paper: which lever against garimpo works once displacement and relapse are counted; its parts, how they fit, and the role of health |
| [prespec-laundering-price](prespec-laundering-price.md) | prespec | recorded (written after results) | 2026-11-16 | Lead 1: laundering rules and the gold price. Garimpo follows neither the price nor the 2013 and 2023 rules; permits move by year only |
| [prespec-two-group-model](prespec-two-group-model.md) | prespec | recorded (written after results) | 2026-11-16 | Lead 2: a two-group model of garimpo supply. First pass: residents do not respond to the shocks the model gives them |
| [prespec-enforcement-displacement](prespec-enforcement-displacement.md) | prespec | recorded (written after results) | 2026-11-16 | Lead 3: enforcement displacement. Garimpo rose where IBAMA's deterrence collapsed after 2019; neither single raids nor sustained raiding lowers it |
| [prespec-demarcation](prespec-demarcation.md) | prespec | recorded (written after results) | 2026-11-16 | Lead 4: Indigenous-land demarcation. Declaration and homologation do not move garimpo inside lands |
| [prespec-cloud-cover-instrument](prespec-cloud-cover-instrument.md) | prespec | recorded | 2026-11-25 | Step 5, lead 3: DETER cloud cover instruments IBAMA fines in 2006-2016, with next year's garimpo malaria against other malaria as the outcome |
| [prespec-land-enforcement](prespec-land-enforcement.md) | prespec | recorded | 2026-11-25 | Step 6, lead 4: E12's enforcement-presence design at the land level, with C11 garimpo inside Indigenous lands as the outcome |
| [prespec-deter-lands](prespec-deter-lands.md) | prespec | confirmed | 2026-11-26 | Step 7, lead 4: E19's presence design with DETER-B mining alerts inside Indigenous lands as a second outcome, which runs past C11's 2020 step |
| [literature](literature.md) | literature | current | 2026-11-16 | The two papers that sit directly on the question (Pereira & Pucci; Moreno-Louzada), what is taken from each, and the wider close work |
| [data-inventory](notes/data-inventory.md) | note | current | 2026-11-16 | Every dataset the garimpo line uses or plans, its source, use and status, and how each is accessed |
| [screening](notes/literature-search/screening.md) | note | record | 2026-11-02 | Systematic literature search on gold mining, enforcement and downstream health in Brazil: novelty claims checked, close papers, follow-ups; ranking in ranked.md |
| [work-plan](notes/work-plan.md) | note | current | 2026-11-25 | What is in place for the garimpo line, and the next steps toward evidence for every lead |
<!-- docs:end -->

## Related

- Code: `src/river_pollution_brazil/analysis/garimpo/` (and `analysis/health/garimpo_gold.py`,
  `moreno_louzada.py` for E2, E4, E9)
- Notebooks: `notebooks/garimpo/` (and `notebooks/health/03_garimpo_gold.ipynb`,
  `04_moreno_louzada.ipynb`)
- Tables: `output/analysis/garimpo/`
