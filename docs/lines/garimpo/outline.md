---
type: outline
state: current
updated: 2026-11-25
line: garimpo
depends_on: [results.md]
summary: "The paper: which lever against garimpo works once displacement and relapse are counted; its parts, how they fit, and the role of health"
---

# Garimpo: Story Outline

**Downstream of [`results.md`](results.md).** Every number here comes from the results page;
the checker flags this outline as stale whenever the results page is newer.

## Question and policy angle

Brazil has three levers against garimpo:

- control of gold flows (the 2013 good-faith rule and its 2023 suspension);
- destruction of equipment on site (federal enforcement operations);
- completing Indigenous-land demarcation.

The paper asks which one reduces garimpo per unit of effort, net of displacement to
other sites and of relapse. The model explains why the answer differs by group: crews
move, while residents whose livelihoods have collapsed relapse.

The tables below give the planned roles. Which lever carries the paper is decided once
every lead has initial evidence (see the [charter](README.md)).

## Structure

| Part | Role | What it identifies | Main data |
|---|---|---|---|
| Lead 2: crews and residents | Model and mechanism tests | Which group responds to what; downstream spread; relapse | SIVEP local, incoming and abroad cases; flow table; C11 |
| Lead 1: laundering policy and the gold price | Planned main design | Supply response to the price received, by group | C11 garimpo area, SIVEP, permits, SGB deposits |
| Lead 3: enforcement | Section | Enforcement response; displacement ratio, including across the border | IBAMA, SIVEP flows, C11 |
| Lead 4: demarcation | Section or separate paper | Where crews go when protection is pending | FUNAI, CNUC, permits |
| Consequences: health | Section | Downstream null; price × geology test; malaria importation | DATASUS, SIVEP |

## How the parts fit

| Lead | What it shifts | Which group responds (lead 2) | Parameter |
|---|---|---|---|
| 1 | Gold price received (laundering cost) | Both, strongest near permits | Supply elasticity to price, by group |
| 3 | Relative enforcement cost at a site | Outside crews | Enforcement elasticity; displacement ratio |
| 4 | Legal status and pending protection | Crews (where they go); residents (participation deals) | Location choice |

1. **One supply system, three shocks.** Each shock moves garimpo for a different reason,
   with different confounds. The model predicts which group responds to which shock.
   Finding that pattern is what makes this an economics paper rather than three reduced
   forms.
2. **Lead 2 supplies the mechanism tests.**
   - Crews respond to laundering and enforcement, and are displaced.
   - Residents respond to lost fishing and drought, and relapse.
   - Only contamination produces a downstream asymmetry in the spread of mining.
3. **Leads 3 and 4 complete each other's geography.** Lead 3 shows crews leaving
   targeted areas; lead 4 shows where weak protection lets them land. So far lead 4 finds
   garimpo in a few large lands and no response inside them to the 2019 enforcement presence
   (E19, one post year), so the link is untested.
4. **One data layer serves all parts.** It links to the project's river-stretch and
   municipality IDs:
   - C11 mining substances;
   - SIVEP;
   - SGB geology;
   - permits;
   - IBAMA enforcement;
   - Indigenous lands and protected areas;
   - fishers.
5. **One policy comparison.** Lever effects in common units of garimpo, with the
   displacement ratio from lead 3 and relapse from lead 2.

## Health in the paper

- **Downstream null for mapped gold.** Upstream garimpo-gold share has no credible
  effect on infant deaths or birth outcomes ([E4](results.md#e4-gate-upstream-garimpo-gold-share-and-health)).
  Reported as a finding, with its limits:
  - mapped area misses dredges;
  - mapped expansion is not random.
- **Moreno-Louzada's design does not hold up** ([E9](results.md#e9-moreno-louzadas-design)).
  Upstream gold deposits × the log gold price in reais, with anomalies at birth, birth
  outcomes and infant deaths. It was the test of a downstream effect through
  price-induced activity rather than mapped area.
  - The anomaly coefficient is a third of his and insignificant in every specification
    under cluster, bootstrap and randomization inference.
  - Congenital infant deaths respond, but not with state×year FE or unweighted.
  - The injury placebo fails, and there is no first stage on upstream garimpo.
  - So the null generalizes. The price in reais trends up and jumps in 2020, and the
    interaction picks up differential trends between exposed and other municipalities.
    This is consistent with his result being a trend rather than Zika: dropping 2015–17
    changes little.
- **Malaria importation** (planned, after a novelty check). Crews infected at mining
  sites carry malaria to where they live.
  - Test: non-garimpo cases rise in crews' home municipalities after garimpo shocks
    elsewhere.
  - It answers lead 3's question of where the health burden goes, using the SIVEP flow
    table.
- **The earlier presence result** is a robust association with non-gold mining
  frontiers. It is documented in the health memo and not built on.

## Why the project is well placed

- **Directed river network.** Every 25 km river stretch is linked to the municipalities
  and stations downstream of it. That makes the downstream-spread test (lead 2),
  substitute sites along rivers (lead 3) and downstream consequences possible.
- **Record-level malaria data.** SIVEP 2004–2024, plus the preliminary releases from
  2025, with occupation, residence and infection site, processed into local, incoming
  and abroad counts by year and by month, and a flow table.
- **Pipeline already built.** Every dataset is a module of the data pipeline with fetch,
  preprocess and verification steps. Health outcomes (SIH, SINASC, SIM) and few-cluster
  inference (Otto-3 basins, wild-cluster bootstrap for OLS and PPML) are in place.
