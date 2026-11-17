# Garimpo supply in the Brazilian Amazon: research design

*Living document; status as of 2026-11-04. It builds on the project's pollution and
health arms (`output/notebooks/pollution/memo.md`, `output/notebooks/health/memo.md`).
The evidence behind each claim is collected in the [Evidence](#evidence) section, with
the location of its code.*

## Summary

**The paper.** What drives the supply of illegal gold mining (*garimpo*) in the
Brazilian Amazon, who responds, and which policy lever reduces it once displacement and
relapse are counted?

- **A model of two groups** (lead 2):
  - Outside crews are mobile and choose sites by expected profit.
  - Local residents choose between mining and a traditional economy that mining itself
    erodes.
- **Three levers,** each a shock to one part of the model:
  - laundering policy and the gold price received (lead 1);
  - enforcement (lead 3);
  - Indigenous-land demarcation (lead 4).
- **Outcomes:**
  - garimpo area from MapBiomas Collection 11 (C11, to 2019);
  - SIVEP malaria cases among garimpo workers, split into local and incoming workers
    and infections abroad, by year and by month;
  - mining permits from the National Mining Agency (ANM).
- **Health** is a consequence, not the headline.
- **Framing.** Which lever carries the paper is decided once every lead has initial
  evidence. All four leads now have it.

**Where each part stands.**

| Part | Status | Main result so far | Evidence |
|---|---|---|---|
| Measurement of garimpo | done | SIVEP measures garimpo workers where malaria is transmitted; C11 area grows on a smooth trend and steps in 2020; never-exploited SGB gold locates garimpo; VIIRS annual composites do not see it | E3, E5, E6, E13 |
| Lead 1: gold price | done | Garimpo does not follow the price within municipalities | E10 |
| Lead 1: laundering rules | done | Permits move by year, but not when the 2013 rule starts; garimpo follows neither date | E11 |
| Lead 3: enforcement collapse | done | Where IBAMA had been present, fines fell after 2019 and garimpo cases rose, mostly incoming crews; not the Priority List, and it holds through 2025 | E12 |
| Lead 3: raids and displacement | first pass | Neither a single raid nor sustained raiding measurably lowers garimpo malaria at the site, next door or within 150 km; neighbours with garimpo are not deterred | E14, E17 |
| Lead 2: crews and residents | first pass | Drought and upstream garimpo do not move local workers more than incoming ones; incoming workers gain on local ones in deposit municipalities as the price rises, which cannot be told from a trend | E5, E12, E15 |
| Lead 4: demarcation | first pass | Declaration and homologation do not move garimpo inside lands; garimpo sits in a few large, long-regularised lands and surges after 2019 | E16 |
| Pollution and health arms | done | No credible downstream health effect of mining; metal violations rise with upstream pasture and mining; mercury is not measured in the Amazon | E1, E2, E4, E9 |

**Findings.**

- **Garimpo is measurable, imperfectly.**
  - *SIVEP:* 60% of Brazil-infected garimpo cases are local and 40% incoming, and one
    in five garimpo cases was infected abroad. SIVEP sees garimpo only where malaria is
    transmitted ([E5](#e5-sivep-as-a-measure-of-garimpo-workers)).
  - *C11:* garimpo gold fits garimpo cases no better than C10 mining (Spearman 0.36 vs.
    0.37), and 80% of case municipalities have none. It steps up in 2020 with a
    reclassification, so area-based designs stop in 2019 ([E3](#e3-the-c11-mining-substances-layer), [E5](#e5-sivep-as-a-measure-of-garimpo-workers)).
  - *Geology:* the 74 municipalities with never-exploited SGB gold hold 85% of garimpo
    cases ([E6](#e6-sgb-gold-geology), [E10](#e10-garimpo-supply-and-the-gold-price)).
  - *Night lights:* VIIRS annual composites do not see garimpo. Barred areas near gold
    are dark (none of 36,911 such pixels in Roraima's IGD municipalities is lit during
    the rush), and light near gold does not move with garimpo cases ([E13](#e13-night-lights-as-a-garimpo-activity-measure)).
  - So after 2019 there is no yearly activity measure besides SIVEP.
- **Garimpo does not follow the gold price** ([E10](#e10-garimpo-supply-and-the-gold-price)). Garimpo cases are flat through
  2018 while the price in reais rises 1.3 log points, then break upward in 2019; C11
  grows on a smooth trend. The price lever is not identified from price × geology.
- **The laundering rules leave little trace** ([E11](#e11-garimpo-and-the-laundering-rules)).
  - IGD is thin: 27 Legal Amazon municipalities have never-exploited gold inside
    protected areas in force by 2012. They hold 42% of garimpo cases.
  - By year, their gold PLG requests are higher after the 2013 good-faith rule (+0.49
    log points) and lower after its 2023 suspension (−0.48).
  - By quarter, nothing moves when the 2013 rule starts, and the best-fitting break is
    2019Q3. The 2023 fall starts with the Yanomami emergency and coincides with the
    electronic gold invoice.
  - C11 garimpo and garimpo cases follow neither date.
- **The 2019–20 shift is the Roraima rush plus the enforcement collapse** ([E12](#e12-the-2019-20-shift-roraima-and-the-enforcement-collapse)).
  - In IGD municipalities the 2019 case break is mostly Roraima's Yanomami rush: 396
    garimpo cases (2018), 11,785 (2022), 1,288 (2024) after the 2023 operation. In IGD
    municipalities elsewhere, cases rise from 2019 and do not fall back.
  - Where IBAMA was present before 2015, fines fell 0.19 log points per SD after 2019
    and garimpo cases rose 0.09 (p 0.03), mostly incoming cases. Non-garimpo malaria
    does not move. A 10% fall in fines goes with about 4.6% more garimpo cases.
  - The response survives controls for the deforestation frontier and current
    clearing, and permutation inference. It is weakest with state×year FE (+0.06,
    p 0.09), and it sits in the top presence quintile, mostly Pará and Mato Grosso.
  - It is not the Priority List: +0.095 (p 0.014) with list status × the periods, and
    +0.088 (p 0.03) without the 75 listed municipalities. The clearing response to the
    collapse sits in the listed municipalities; the garimpo response does not.
  - Fines were already falling before 2019, so the federal government's signals may
    have mattered as much as the fines.
  - Through 2025 the response holds (+0.098, p 0.03). The recovery of fines in
    high-presence municipalities lasts only 2023. Incoming cases there halve from 2022
    to 2025, but other malaria falls too, so the post-2023 term is not clean.
- **A single raid shows no effect within a year** ([E14](#e14-raids-and-displacement)).
  - IBAMA's garimpo raids (129 episodes, 2019 to April 2025) come where malaria is
    rising, garimpo and other malaria alike.
  - Against other malaria, garimpo cases at the raided municipality fall slightly
    (−0.03 to −0.05, not significant; the intervals reach −0.12 to −0.17).
    Bordering municipalities do not gain cases.
  - Neighbours with garimpo before the raid are not deterred (−0.02 to +0.03). In
    neighbours without it, garimpo cases appear (+0.07 after visible raids, p 0.014),
    but other malaria rises as much.
- **Sustained raiding shows no effect either** ([E17](#e17-raid-intensity)).
  - Raid terms as a continuous treatment by month (2019 to January 2026): garimpo cases
    rise before raids (lead +0.07, p 0.015), so raids are targeted at rising garimpo.
  - Against other malaria, a year of raiding changes garimpo by −0.04 (p 0.71) at the
    site, and nothing in bordering municipalities or the other municipalities within
    150 km. From 2023, the sustained campaigns: +0.02 (p 0.62).
- **Residents do not respond to the shocks the model gives them** ([E15](#e15-who-responds-to-what-local-and-incoming-workers)).
  - This year's drought raises local and incoming garimpo cases alike (+0.03 per SD),
    as it raises other malaria: transmission.
  - Last year's drought raises incoming cases more than local ones (−0.019, p 0.02), the
    opposite of the prediction; nothing survives state × year FE.
  - Upstream garimpo moves neither group, but it barely varies within municipalities.
  - In deposit municipalities, local cases fall relative to incoming ones as the gold
    price rises (−0.20 per log point, p 0.02; also before 2019 and without Roraima).
    The price in reais moves almost like a trend, so this is a shift in who mines
    there rather than a price response.
- **Demarcation stages do not move garimpo** ([E16](#e16-demarcation-and-garimpo-inside-indigenous-lands)).
  - C11 garimpo inside Legal Amazon Indigenous lands grows from 9,879 ha (2010) to
    17,974 (2019) and 41,503 (2025).
  - Kayapó, Munduruku and Yanomami hold 82% of it in 2019, and regularised lands 98%.
    Pending lands have almost none.
  - Neither declaration nor homologation changes garimpo inside a land (all lands:
    pooled −0.011 to +0.022 log ha, p ≥ 0.12). Most stage events fall in 1991–2004,
    before garimpo grew.
- **Pollution and health.**
  - *Pollution:* upstream pasture raises lead and cadmium violations and agriculture
    raises COD; mining raises lead violations. The stations have almost no mercury
    readings in the Amazon ([E1](#e1-pollution-arm-and-mercury-data)).
  - *Mapped garimpo gold:* no credible downstream health effect; the injury placebo
    fails ([E4](#e4-gate-upstream-garimpo-gold-share-and-health)).
  - *The Amazon mining-presence result:* infant deaths rise where mining appears within
    50 km upstream (+23%). It is robust but not about gold ([E2](#e2-the-amazon-mining-presence-result), [E4](#e4-gate-upstream-garimpo-gold-share-and-health)).
  - *Moreno-Louzada's design:* gold upstream × the gold price does not reproduce his
    anomaly result (+0.84 per 1,000 births per log point, SE 0.98, against +2.28). The
    injury placebo fails, and there is no first stage on garimpo ([E9](#e9-moreno-louzadas-design)).

**Open before the framing call.**

- Lead 2: the downstream-spread test, and fishing dependence for the residents' side.
- A novelty check on malaria importation by miners.
- Lead 3: displacement beyond 150 km (river distance, residence flows, the large
  operations as events), and the cloud-cover instrument for fines (DETER's cloud masks
  are in the pipeline for 2005–2016 only).

## The paper

### Question and policy angle

Brazil has three levers against garimpo:

- control of gold flows (the 2013 good-faith rule and its 2023 suspension);
- destruction of equipment on site (federal enforcement operations);
- completing Indigenous-land demarcation.

The paper asks which one reduces garimpo per unit of effort, net of displacement to
other sites and of relapse. The model explains why the answer differs by group: crews
move, while residents whose livelihoods have collapsed relapse.

The tables below give the planned roles. Which lever carries the paper is decided once
every lead has initial evidence (see the Summary).

### Structure

| Part | Role | What it identifies | Main data |
|---|---|---|---|
| Lead 2: crews and residents | Model and mechanism tests | Which group responds to what; downstream spread; relapse | SIVEP local, incoming and abroad cases; flow table; C11 |
| Lead 1: laundering policy and the gold price | Planned main design | Supply response to the price received, by group | C11 garimpo area, SIVEP, permits, SGB deposits |
| Lead 3: enforcement | Section | Enforcement response; displacement ratio, including across the border | IBAMA, SIVEP flows, C11 |
| Lead 4: demarcation | Section or separate paper | Where crews go when protection is pending | FUNAI, CNUC, permits |
| Consequences: health | Section | Downstream null; price × geology test; malaria importation | DATASUS, SIVEP |

### How the parts fit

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
   targeted areas; lead 4 shows where weak protection lets them land.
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

### Health in the paper

- **Downstream null for mapped gold.** Upstream garimpo-gold share has no credible
  effect on infant deaths or birth outcomes ([E4](#e4-gate-upstream-garimpo-gold-share-and-health)).
  Reported as a finding, with its limits:
  - mapped area misses dredges;
  - mapped expansion is not random.
- **Moreno-Louzada's design does not hold up** ([E9](#e9-moreno-louzadas-design)).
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

## Closest literature and positioning

Two papers sit directly on the paper. Both build on the river-direction design of Dias,
Rocha & Soares (2023, *ReStud*), which this project also uses.

| | Pereira & Pucci (2026, *JPubE*) | Moreno-Louzada (2024, WP) | This project |
|---|---|---|---|
| Shock | Law 12,844/2013 (good-faith presumption), 2006–2019 | log gold price × gold deposits, 2007–2021 | 2013 rule and 2023 suspension, gold price in reais, enforcement, demarcation |
| Exposure | gold deposit inside a protected area, in the municipality itself (IGD) | gold deposit upstream on Otto level-4 sub-basins, binary; municipalities with deposits dropped | deposits (never-exploited SGB occurrences), IGD, along a directed river network |
| Outcome | homicides (+9.4 per 100k, ~30%); garimpo inside protected areas (imprecise spike 2013–14) | birth anomalies (+2.2 per 1,000 per log point), birthweight (−11 g), preterm; LBW rate null | garimpo area; SIVEP garimpo workers by group; permits; downstream health as a consequence |
| Who mines | not observed (contest model without migration) | not observed | local vs. incoming workers, infections abroad |

**What is taken.**

- **Pereira & Pucci** estimate the 2013 law's effect on illegal mining (as a first stage,
  imprecisely) and on local violence. Their Fig. 1 computes lead 1's laundering measure in
  aggregate: declared garimpo sales per km² of mined permit area jump from about 80 to
  170 kg/km² in 2013.
- **Moreno-Louzada** claims that births downstream of gold deposits worsen, with a
  downstream-deposit placebo and an other-minerals placebo.

**What remains ours.**

- **Who supplies garimpo.** No paper splits miners into local residents and incoming
  crews, or observes where they come from. SIVEP's residence and infection sites do both
  (lead 2).
- **A precise supply response.** C11 garimpo area and SIVEP give the first stage that
  Pereira & Pucci estimate imprecisely, by group, and through the 2023 reversal.
- **Displacement with a measured outside option.** Infections abroad and the flow table
  measure where crews go, including across the border (lead 3).
- **Distance along a directed network.** Moreno-Louzada lists distance-based exposure and
  a link to observed mining as future work; that is this project's pipeline. It also
  makes the downstream-spread test of lead 2 possible.
- **Few-cluster inference.** Moreno-Louzada clusters on a handful of level-3 basins
  without a bootstrap. His later work (Moreno-Louzada, Figueira & Picchetti 2025, arXiv
  2512.10076) shows that conventional standard errors over-reject in single-price
  exposure designs. In a gold × homicides application for the Amazon, the corrected
  standard errors are about twice as large. Every gold-price × geology term here reports
  them next to the wild-cluster bootstrap and randomization over random-walk price paths.
  In this project's health application they come out *smaller* than the Otto-3 SEs and
  close to clustering by year ([E9](#e9-moreno-louzadas-design)).

**Moreno-Louzada and this project's health null.**

- *The comparable test* ([E9](#e9-moreno-louzadas-design)): his design in this project's
  data (Otto-4 gold upstream × log gold price in BRL, SINASC anomalies at birth, Legal
  Amazon, 2007–2021) gives +0.84 anomalies per 1,000 births per log point (Otto-3 SE
  0.98), against his +2.28 (SE 1.16).
- *Where they agree:* the LBW rate is null in both.
- *His weak points, as tested:*
  - **Timing.** The raw treated–control divergence (his Fig. 6) opens in 2014–16, while
    gold prices were falling from the 2012 peak. That fits the 2013 law better than a
    price channel.
  - **Zika.** Congenital-anomaly reporting surged in 2015–16 with the Zika epidemic. His
    coefficient halves under state×year fixed effects (2.24 → 1.08). Here it falls from
    0.84 to 0.44 under state×year FE; dropping 2015–17 leaves it at 0.96.
  - **Weights.** Weighting by births gives Manaus and Belém, downstream of nearly every
    deposit, very large weight. Unweighted, the anomaly coefficient is 0.41; without the
    two capitals, 0.63.
  - **Placebos.** Downstream gold moves anomalies as much as upstream gold (1.79, p 0.11),
    and the injury placebo falls significantly with the interaction.
  - **Mechanism.** The interaction does not move upstream C11 garimpo gold or garimpo
    malaria cases.
- *Our own congenital measures:* SIH chapter-17 hospitalizations fall with the
  interaction (−2.6 per 1,000 births), while congenital infant deaths rise (+0.31,
  bootstrap p 0.016). With the mapped-area design, the congenital coefficient has his
  sign (+7–14% per SD of gold share) but fails the injury placebo
  ([E4](#e4-gate-upstream-garimpo-gold-share-and-health)).

**Further close work** (systematic search; `output/research/literature/gold_mining_health/screening.md`):

- **Parfitt (2024, SSRN; essay 2 of his FGV PhD thesis)**, read.
  - *Design:* the 2004 garimpo surge in Madre de Dios (Peru/Bolivia) as an upstream
    shock. The 11 municipalities on the Madeira are compared with 110 others in Amazonas
    and Rondônia, 1997–2015. Exposure is "on the river" plus distance bands along it;
    there is no water data.
  - *Results:* infant mortality +7.5 per 1,000 (+44%). By cause (per 1,000): fetal
    +0.14, congenital +1.1, neonatal +2.4. Birthweight −63 g; preterm null. Driven by
    Rondônia within about 600 km of the border; without state capitals, 4.3 (p<0.10).
    Wild-bootstrap p = 0.015 in the preferred column, 0.065–0.10 elsewhere.
  - *Weak points:*
    - Mining in Madre de Dios grew mostly in 2008–10, not in 2004.
    - The Santo Antônio and Jirau dams (from about 2008) and Brazil's own dredge mining
      on the Madeira fall in the treated group.
    - Brazil's shoot-down rule for drug flights (Lei 9.614/1998) took effect with
      Decreto 5.144 of 16 July 2004, the same year. It pushed cocaine routes onto rivers
      out of Bolivia, including the Madeira (Pereira, Pucci & Soares 2024, "Landing on
      Water", IZA DP 17425).
  - *Status:* apparently unpublished; no journal version is indexed.
  - *For this project:* a downstream health result whose mercury step cannot be checked.
    No Madeira-basin station has a mercury reading in any year.
- **Romero & Saavedra (2015 WP; ch. 2 of Saavedra's 2017 Stanford PhD thesis), "The
  effects of gold mining on newborns' health"**, read; never published standalone.
  - *Design:* Colombian births 1999/2001–2012 near legal gold titles. Exposure is "near"
    a title (within 20 km) or "upstream" (a title up to 25 km upstream along the river).
  - *Results:* low APGAR −0.51 pp near mines (income) and +0.45 pp downstream (+9.8%,
    p<0.01); LBW null.
  - *For this project:* the closest precedent for splitting local from upstream effects,
    over a much shorter river distance and with no water data. Chapter 1 carries the
    Colombian royalty reform through illegal mining to downstream newborns, with a weak IV
    (F = 3.23) and a flow-inversion placebo; the published EER paper drops it.
- **Amaral, Pantaleão & Rio Tinto (2026, SocArXiv), "The Cost of Gold: Commodity Shocks
  and Violence Against Peasants in Brazil"**, read.
  - *Design:* municipality Bartik, 2000–2019: baseline 2000 MapBiomas mining share ×
    domestic gold price instruments MapBiomas garimpo and gold area, about 1,000
    municipalities, with a Legal Amazon subsample.
  - *Results:* a log point of garimpo area raises homicides by about 10 per 100,000;
    broader gold area raises CPT land conflicts. Total mortality also rises in the
    reduced form, while recorded intoxications do not.
  - *Weak points:* the "undetermined cause" estimates flip sign between their two
    instruments.
  - *For this project:* a local price-based first stage, close to lead 1's. Local mining
    raises external-cause deaths, so downstream infant-death outcomes should exclude
    ICD-10 V–Y (He et al. find the same for Indigenous infant deaths).
- **Saavedra & Romero (2021, EER)**, read: illegal mining's response to a Colombian
  royalty reform, the closest analog to lead 1's laundering cost as a tax.
  - *Results:* cutting the municipal royalty share from about 55% to 10% raised the
    illegal share of mined area by 4.21 pp relative to Peru, and by 1.18 pp per point of
    royalty rate.
  - *Where the rise happens:* outside national parks, where a permit is possible. A
    change in the cost of being legal only moves mining that has a legal option. The 2013
    presumption instead lets gold from places with no legal option be sold, which is why
    lead 1 uses deposits inside protected areas (IGD).
  - *For lead 2:* fewer than 20% of mine owners live in the municipality of their mine
    (fn. 8).
- **He, Pede, de Aguiar Barros & Heilmayr (2026, SSRN 6914819), "Gold Mining Increases
  Malaria Burden and Compounds Indigenous Health Inequality in the Brazilian Amazon"**,
  read.
  - *Design:* shift-share IV, with LASSO-selected rock formations × two-year gold price
    instrumenting MapBiomas gold-mining area. The sample is 86 gold municipalities and
    174 neighbors (2003–2019) plus 106 Indigenous health sub-districts. Malaria comes
    from SIVEP microdata by municipality of infection.
  - *Results:* +0.45 API per km² of mining. Spillovers reach 250 km in 50 km
    centroid-distance bands and account for most of the 1.35 million attributable cases.
  - *Weak points:*
    - Itaituba and Jacareacanga carry most of the identifying variation; leave-one-out
      estimates range from 0.25 to 4.6.
    - The effect disappears in the 2003–2024 panel.
    - Falsification outcomes move (HIV and diabetes hospitalizations).
    - Indigenous infant mortality, including congenital, is null.
  - *What it takes:* the causal mining → malaria link, and distance spillovers.
  - *What remains:*
    - spillovers by river direction rather than distance;
    - the split of infections into local and incoming workers;
    - malaria carried to crews' home municipalities. Their spillovers are measured
      around the mine, not at the workers' residences.
- **Oliveira (2025, SSRN 5435977), "Deregulating gold, deforesting the Amazon:
  supply-chain liability and illegal mining in Brazil's Indigenous Lands"**, read.
  - *Design:* difference-in-differences on 8,911 grid cells of 5 km in 15 Indigenous
    lands, 2009–2018. Treated cells lie within 10 km of a pre-2013 gold deposit, with
    Indigenous land × year FE and a gold price × proximity control.
  - *Results:* deforestation rises after 2013 (PPML +126%; 56% of the loss in treated
    cells), through mining area, forest-to-mining and forest-to-pasture conversion, not
    agriculture. Placebos with diamond and tin deposits are null. Kayapó, Munduruku and
    Yanomami drive the effect. The event study rises gradually, largest in 2016–18, and
    stops in 2018.
  - *What it takes:* lead 1's first stage inside Indigenous lands, with SGB deposits and
    MapBiomas.
  - *What remains:* exposure outside Indigenous lands, the 2023 reversal, the split by
    group, and the ghost-permit test. His conclusion proposes cross-checking each
    permit's declared output against its area, geology and satellite footprint, but does
    not estimate it.
- **Hemsley, Libera & Rocha (2026, SSRN 7634888; submitted to Economics Letters).**
  - *Design:* triple difference: the municipality contains an Indigenous territory ×
    overlaps an SGB gold province × post-2016. 1,874 municipalities in the Amazon and
    Cerrado, 2010–2022.
  - *Results:* homicides +7.2 per 100,000 (about 0.3 SD). The event study is flat through
    2017 and jumps in 2018, matching the enforcement collapse in Nunes et al. (2024,
    *Sci. Rep.*): IBAMA field agents fell from 965 to 691. In their two-break model, the
    2013 component is +3.2 to +4.0 and mostly insignificant.
  - *For this project:* nearly lead 1's exposure, with an enforcement shock that lead 3
    can use. Replication data on Zenodo (10.5281/zenodo.22213133).
- **De Salazar et al. (2024, Lancet Reg. Health Americas):** malaria spillover into
  Indigenous communities in Guyana after Brazil's 2023 crackdown. Cross-border
  displacement evidence for lead 3.
- **Dethier et al. (2023, Conservation Letters), "Operation Mercury":** Peru's 2019 armed
  intervention cut mining in targeted zones by 70–90% while new mining accelerated
  nearby. The closest displacement analog for lead 3.
- **Saavedra (2022 WP, RePEc rie:riecdt:89)**, read: the one experimental benchmark for
  lead 3 (see there).
- **Vashold et al. (2025, JDE):** mines' downstream effects on agriculture in Africa
  using directed river networks. A method precedent for the asymmetry test.
- **Moretz-Sohn & Costa (2026, OSF), "Protected Area Erasure Accelerates
  Deforestation":** relevant to lead 4's protected-area-stability threat.

**Enforcement against deforestation.** The literature an enforcement framing answers
to. It shows that federal monitoring and enforcement cut Amazon clearing. Garimpo
differs from clearing in one respect that matters for lead 3: cleared land stays put,
while crews and dredges move.

- **Assunção, Gandour & Rocha (2023, *AEJ: Applied*), "DETER-ing Deforestation in the
  Amazon"**, read.
  - *Design:* clouds in DETER's monthly masks block satellite alerts, so IBAMA is sent
    elsewhere. Yearly DETER cloud cover instruments deforestation-related IBAMA fines,
    and next year's PRODES deforestation is regressed on them. 521 Amazon-biome
    municipalities, 2006–2016; precipitation, temperature and PRODES-visibility
    controls; municipality and year FE; clustered by municipality and microregion-year.
  - *Results:*
    - *First stage:* F ≈ 10. An SD of cloud cover cuts fines by about a quarter of the
      mean; in monthly data fines respond to clouds two months earlier, and leads are
      null.
    - *Effect:* the elasticity of deforestation to fines is about −0.53 at the mean.
      OLS is zero.
    - *Checks:* clouds do not predict deforestation before DETER (2002–04).
      With state-year clusters, p is 0.08.
  - *Mechanism they name:* catching offenders in the act, while machinery can still be
    seized and destroyed. That is the sanction recorded in IBAMA's garimpo destruction
    terms.
  - *For this project:*
    - **A benchmark for E12.** A 10% fall in fines going with about 4.6% more garimpo
      cases ([E12](#e12-the-2019-20-shift-roraima-and-the-enforcement-collapse)) is an
      elasticity of about −0.46, close to theirs for clearing. Ours is a ratio of
      responses to one break, not an IV estimate.
    - **A second design for lead 3** that does not rest on the 2019 date: cloud cover
      instruments fines, with next year's garimpo cases as the outcome. Two problems
      are specific to garimpo:
      - rain and cloud also drive malaria transmission, so the outcome has to net it
        out (garimpo against other malaria, or local minus incoming as in
        [E15](#e15-who-responds-to-what-local-and-incoming-workers));
      - clouds also hide garimpo from the Landsat imagery behind C11, as they hide
        clearings from PRODES.

      TerraBrasilis does not publish DETER's cloud masks: its DETER workspaces carry
      only the alerts. The authors' replication package (openICPSR 132281) holds
      INPE's monthly masks for May 2005 – December 2016, which the pipeline measures
      per municipality (`cloud_cover`). Within that window, garimpo enforcement is
      thin (8–71 seizures a year in 2008–16), so the instrument moves all fines.
      After 2016 the masks have to be requested from INPE, or rebuilt from MODIS
      cloud masks in Earth Engine.
- **Assunção, McMillan, Murphy & Souza-Rodrigues (2023, *ReStud*), "Optimal
  Environmental Targeting in the Amazon Rainforest"**, read.
  - *Design:* the 2008 Priority List of 36 municipalities, chosen by thresholds on
    cumulative and recent deforestation (the authors recover the rule with 98%
    accuracy). Changes-in-changes, 2006–2010, gives effects on the treated and the
    untreated. These feed an optimal list under a constraint on the area or number of
    municipalities listed.
  - *Results:*
    - *Direct effect:* deforestation falls 43% in listed municipalities.
    - *Spillovers:* bordering municipalities with high past deforestation cleared
      *less*, 27% of the total effect. Deterrence spread rather than leaked.
    - *Untreated:* effects on them are a tenth to a sixth of those on the treated.
    - *Optimal list:* it cuts emissions at least 11% more than the actual list.
  - *For this project:*
    - **Spillovers can have either sign.** Enforcement can deter neighbours who expect
      to be next, or push crews to them. E14's null for bordering municipalities fits
      the two cancelling out. Following their split, E14 separates bordering
      municipalities with garimpo before a raid (where deterrence is expected) from
      those without it (where displacement is expected). Neither shows a clean
      response. Lead 3's displacement ratio is net of both.
    - **E12's presence measure overlaps the Priority List.** Listed municipalities had
      about six times the fines of others in 2007 (40 against 7) and lie in the arc of
      deforestation, where E12's response concentrates. The 2019 response may be the
      garimpo side of the collapse of the deforestation-enforcement regime the list
      belongs to. List status × the periods leaves E12's case response unchanged, and
      so does dropping the listed municipalities. The clearing response to the collapse
      sits in the listed municipalities.
    - **Targeting.** Effects on the untreated and a list under a resource constraint are
      a template for the paper's question of which lever works per unit of effort, if
      enforcement carries the paper.
- **Araujo, Possebom & Setti (2026, arXiv 2509.06076):** the same cloud-cover instrument;
  DETER enforcement cuts Amazon homicides by ~15%.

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

## Lead 1: laundering policy, the gold price and garimpo supply

**Question.** Does making illegal gold easier or harder to sell change how much garimpo
happens, where, and who does it?

**Evidence so far** ([E10](#e10-garimpo-supply-and-the-gold-price), [E11](#e11-garimpo-and-the-laundering-rules)).

- *The price:* within municipalities, garimpo does not follow the gold price in reais.
  C11 grows on a trend, and the cases break in 2019. So γ below is not a supply
  elasticity, and price × deposits stays a control.
- *The dates:*
  - Legal Amazon gold PLG requests: 779 (2012), 1,706 (2013), 894 (2014), 1,693 (2020),
    819 (2023), 484 (2024).
  - In IGD municipalities, the requests are higher after 2013 and lower after 2023 by
    year. By quarter, nothing moves when the 2013 rule starts (the best-fitting break is
    2019Q3). The 2023 fall starts with the Yanomami emergency and coincides with the
    electronic invoice.
  - C11 garimpo and the cases follow neither date.
- *So:* the 2013 rule is not identified as a break in any outcome, and the 2019–20 shift
  is the event the data show
  ([E12](#e12-the-2019-20-shift-roraima-and-the-enforcement-collapse)). Whether output
  responded to the 2023 suspension needs an activity measure after 2019, which is
  missing ([E13](#e13-night-lights-as-a-garimpo-activity-measure)).

**Mechanism.**

- Illegal gold enters the formal market through small-scale mining permits
  (*permissões de lavra garimpeira*, PLG) that declare sales, often without matching
  extraction.
- Law 12,844/2013 (approved 19 July 2013) let gold buyers (*PCOs*) rely on the seller's
  own declaration of legal origin (the "good-faith" presumption). That lowered the cost of
  laundering. Pereira & Pucci (2026) use this shock for violence.
- The reversal came in 2023, which raised the cost again:
  - **Electronic invoice:** IN RFB 2.138 (published 30 March 2023) made an electronic
    invoice for gold mandatory from 3 July 2023. One industry source says IN RFB 2.150
    postponed this to 1 August 2023 (unconfirmed).
  - **Supreme Court:** Justice Gilmar Mendes suspended the good-faith presumption (art.
    39 §4) in an injunction in early April 2023 (STF news of 5 April; ADI 7273 and 7345).
    The plenary confirmed it unanimously in a virtual session ending 2 May 2023, and
    declared the provision unconstitutional on the merits in March 2025.

  With annual data, 2023 is a partial year and 2024 the first full year after the
  reversal. It falls outside Pereira & Pucci's 2006–2019 window.
- Laundering cost acts as a tax on the gold price miners receive. Laundering is done on
  paper, so it should matter most where gold can only be mined illegally, i.e. deposits
  inside protected areas, not necessarily near the permits that absorb the output.

**Design.** A supply equation with intensity outcomes; C11 garimpo gold barely has
onsets ([E3](#e3-the-c11-mining-substances-layer)):

```
X_mt = β_13·(IGD_m × post-2013_t) + β_23·(IGD_m × post-2023_t)
     + γ·(log gold price in reais_t × deposits_m) + municipality FE + state×year FE
```

- **Outcomes X_mt:**
  - C11 garimpo-gold area or share, on 2000–2019;
  - SIVEP local and incoming garimpo cases, through 2024. The 2023 reversal is only
    observable here, because C11 steps in 2020.
  - new PLG grants (ANM event 513).
- **Exposure:**
  - *IGD:* gold deposits inside protected areas, registered before 2013, in the
    municipality and upstream along the network. In the panel (`protected_areas`,
    `geology`): never-exploited SGB gold occurrences inside Indigenous lands (declared
    onward) and integral-protection units or extractive reserves, in force by 2012.
    Lands are dated by FUNAI's first declaration, homologation or registry act, units
    by their creation year.
    - Thin locally: 27 Legal Amazon municipalities, 205 occurrences, mostly in Pará,
      Roraima and Amapá.
    - Upstream: 12 municipalities within 50 km, 31 within 200 km, 127 without limit, 73
      by the Otto-4 rule.
  - *deposits_m:* never-exploited SGB gold occurrences, restricted to the Legal Amazon.
    Occurrences recorded at garimpos or mines are not predetermined ([E6](#e6-sgb-gold-geology)).
- **By group.** The same equation on local and on incoming cases gives the model's
  prediction 5.
- **Ghost permits as heterogeneity.** Permit area that declares gold sales but shows
  little mining footprint before 2013 is a mechanism test.
  - The Monitor da Mineração's MEND flag (mining expected but not detected) is a
    ready-made version: 769 of 15,461 gold garimpo processes in the snapshot.
  - It is cross-sectional, so it defines groups only. ANM grant dates supply the timing.
  - CFEM royalties cannot measure declared sales by permit ([E7](#e7-cfem-royalties-by-permit)).
- **Inference.** Otto-3 clusters with the wild-cluster bootstrap. For the price term,
  add the price-exposure SEs of Moreno-Louzada, Figueira & Picchetti (2025) and
  randomization over random-walk price paths (`src/river_pollution_brazil/analysis/core/inference.py`).
  - The price-exposure SE treats yearly prices as independent and comes out close to
    clustering by year.
  - With a persistent price, that understates the uncertainty, and the random-walk
    randomization is the binding check ([E9](#e9-moreno-louzadas-design)).
  - With few exposed municipalities in few basins and an outcome that is zero
    elsewhere, the restricted wild-cluster bootstrap over-rejects. For C11 shares it
    gives p ≈ 0.005 whatever the sign of the coefficient ([E10](#e10-garimpo-supply-and-the-gold-price)).
    IGD has the same structure, so E11 adds a permutation of IGD across
    municipalities.

**Threats and checks.**

- **Deposits proxy for mining in general.** The placebo with tin inside protected
  areas, as in Pereira & Pucci, also raises gold PLG requests after 2013 (+0.41, E11),
  so part of the post-2013 rise is not gold-specific. The price × deposits control stays.
- **2023 coincides with Lula's enforcement surge.** The surge targeted Indigenous lands
  and specific rivers. It overlaps with IGD exposure more than the 2013 law did, so the
  2023 coefficient is a joint laundering-plus-enforcement shock unless lead 3's
  operation geography separates them.
- **The 2016–18 enforcement collapse hits the same places.**
  - Hemsley, Libera & Rocha (2026) find a homicide break in 2018 in Indigenous
    territories × gold areas, nearly the same exposure as IGD.
  - Oliveira's deforestation event study is also largest in 2016–18, and his Indigenous
    land × year FE do not absorb enforcement weakening that differs by distance to
    deposits within a territory.
  - E11 reports the event study by year and IGD × post-2016; E12 separates the 2019
    shift.
  - The 2023 reversal is the cleaner shock, because the law and enforcement both tighten.
- **The 2020 step.** C11 garimpo gold rises 15.1% in 2020, against 4.0–9.7% a year in
  2016–2023, and industrial gold rises 12.8%, against 1.7–2.9% in 2016–19. That is hard
  to read as real activity ([E3](#e3-the-c11-mining-substances-layer)).
  - Part of it is real: the gold price in reais rose by about two-thirds in 2020, and
    SIVEP garimpo cases rose 55%.
  - Area-based designs stop in 2019. SIVEP-based designs must hold up under both
    readings.
- **C11 growth accelerates before 2020.** National garimpo-gold growth runs at about 1%
  a year in 2000–11, 2–3% in 2012–15 and 4–5% in 2016–19. The event study has to
  separate this acceleration from the gold price in reais.
- **SIVEP is not gold-specific.** "Garimpagem" covers every substance. The Rondônia
  cluster around Ariquemes is probably cassiterite (tin). Use the gold geology to
  restrict or interact.
- **Pre-trends.** In IGD municipalities the gap in gold PLG requests was already closing
  before 2013, from −0.38 (2009) to −0.13 (2013) (E11).

**Contribution.** Pereira & Pucci establish the 2013 law's effect on local violence, with
an imprecise first stage. Oliveira (2025) establishes its effect on mining deforestation
inside Indigenous lands. This lead estimates the supply response itself, with a precise
measure of garimpo area and of who does the mining, and adds the 2023 reversal as a second
shock of opposite sign.

## Lead 2: a two-group model of garimpo supply

**Question.** Is garimpo driven by outside crews moving to where enforcement is weak, or
by locals turning to mining as their traditional economy erodes, and how do the two
interact?

**Evidence so far.**

- SIVEP splits garimpo cases into local and incoming workers, who are different
  populations ([E5](#e5-sivep-as-a-measure-of-garimpo-workers)).
- Prediction 5, first pass ([E15](#e15-who-responds-to-what-local-and-incoming-workers)):
  - *Crews:* incoming workers respond to the enforcement collapse about as much as local
    ones (+0.098 against +0.080 per SD of presence; the difference is not significant).
    In deposit municipalities they gain on local workers as the gold price rises
    (−0.20 per log point), which cannot be told from a trend.
  - *Residents:* drought raises both groups alike (transmission), last year's drought
    raises incoming cases more, and upstream garimpo moves neither. The residents'
    side shows no response.
- The downstream-spread test (prediction 2), fishing dependence and relapse are
  untested.

**Model.**

- **Outside crews.** Mechanized crews (dredges, excavators) and their financiers are
  mobile and choose sites by expected profit:

  ```
  (gold price − laundering cost) × deposit quality − access cost − P(equipment destroyed) × equipment value
  ```

  Enforcement enters as a *relative* cost: concentrating it on one territory moves crews
  to the next-best deposit rather than out of mining.
- **Local residents.** Riverine, Indigenous and smallholder households choose between
  mining (working for crews, or deals with them) and the traditional economy: fishing,
  hunting, forest products, small-plot farming, transfers. They move into mining when
  that economy erodes, through fewer fish, deforestation, drought or lost cash income.
- **Feedback.** Crews contaminate and silt rivers, fishing declines downstream, and
  downstream residents move into mining. Mining can spread down a river without new
  deposits being found.
- **Policy implication.** Removing crews does not restore residents' livelihoods, which
  predicts quick relapse after enforcement.

**Formal sketch.** Sites i are basins or municipalities on the directed river network,
with deposit quality q_i and access cost c_i. X_it is garimpo area.

1. **Crews choose a site (logit).** A mass M of crews picks the site with the highest
   value:

   ```
   V_it = (p_t − λ_t)·q_i − c_i − e_it·K − w_it·ℓ + ε
   s_it = exp(V_it) / (exp(V_0t) + Σ_j exp(V_jt))
   ```

   - λ_t is the laundering cost: lowered by the 2013 good-faith rule, raised by the 2023
     STF suspension (lead 1).
   - e_it is the chance that equipment is destroyed, K its value.
   - w_it·ℓ is the local labour a crew needs (guides, workers, boat operators).
   - s_0 is the outside option of leaving mining or the region; infections abroad
     measure part of it.

   Enforcement at i moves crews to other sites in proportion to their shares, and a
   fraction s_0/(1 − s_i) leaves mining. The displacement ratio
   (1 − s_i − s_0)/(1 − s_i) is the parameter lead 3 estimates.
2. **Residents choose an occupation.** Household h mines if w_it − κ_h > y^T_it, where
   y^T_it = f_i(Fish_it, Forest_it, Rain_it) + transfers. κ_h is the household's cost of
   mining (norms, risk, community rules). The resident mining share is
   R_it = F(w_it − y^T_it).
3. **A local labour market links the groups.** Crew labour demand D(s_it·M) and resident
   supply R_it set w_it. The groups are strategic complements:
   - crews raise the wage and pull residents in;
   - a pool of residents willing to work lowers crews' costs (and, in a richer version,
     e_it, because fewer people report crews).

   This can produce tipping: a site that starts mining stays mining.
4. **River feedback.** Upstream mining lowers fish stocks downstream:

   ```
   H_it    = Σ_{j upstream of i} k(d_ji) · X_jt
   Fish_it = Fish_i0 − φ·H_it − δ·Drought_it
   ```

   Lower fish stocks reduce y^T and raise R, so mining spreads downstream. Contamination
   flows only downstream, while q and crew information spread roughly the same way in
   both directions. That difference identifies the livelihood channel.
5. **Dynamics (relapse).**
   - Fish stocks recover slowly.
   - Skills and gear for the traditional economy wear out while a household mines.
   - After a raid sets s_i to 0, R_i falls only partly where y^T is degraded, and the
     remaining labour pool lowers the cost of crews returning.

   This block stays verbal unless the relapse test is strong.

The paper uses blocks 1–4 as a conceptual framework with closed-form comparative
statics. The only structural piece is the crew logit, estimated on the SIVEP flow table
as a conditional logit over infection municipalities for workers from each residence
municipality. It gives distance costs, the enforcement response and the displacement
ratio for lead 3 directly.

**Predictions and tests.**

| # | Prediction | Model result | Test |
|---|---|---|---|
| 1 | Crews are displaced, not removed | Displacement ratio (1 − s_i − s_0)/(1 − s_i) | Crew response to enforcement at i and at substitute sites (lead 3) |
| 2 | Mining spreads downstream more than upstream | ∂X_i/∂X_upstream > ∂X_i/∂X_downstream at equal distance | Growth in garimpo share, or SIVEP case onsets, at i on upstream vs. downstream mining by river-distance bin |
| 3 | Residents respond more where fishing matters and after drought | ∂R/∂H larger where ∂y^T/∂Fish is larger | H × fisher share (registered fishers, seguro-defeso); H × drought (ERA5-Land, e.g. 2023–24) |
| 4 | Relapse is faster where livelihoods degraded | Relapse hazard rises with degradation | Re-entry hazard after enforcement × prior loss of y^T |
| 5 | Crews and residents respond to different shocks | Crews to p − λ and e; residents to H and drought | SIVEP incoming vs. local garimpo cases; cross-responses give the sign of the complementarity |

**Measurement with SIVEP** ([E5](#e5-sivep-as-a-measure-of-garimpo-workers)).

- A garimpo case is a positive exam with activity "Garimpagem" in the prior 15 days. It is
  local if the patient lives in the infection municipality, and incoming if they live in
  another Brazilian municipality.
- The local share is mostly a fixed property of each mining hub. The tests therefore use
  local and incoming *counts* within a municipality over time, controlling for total
  positives or exams, not the local share.
- Local and incoming cases are different populations: local cases have less schooling
  and more Indigenous patients. Local cases cannot be verified, though. Without a patient
  identifier, a local case's infection site could be a default copy of the residence.

**Data by model block.** Status in brackets; see the [data inventory](#data-inventory).

- **Block 1 (crews):**
  - crew presence: incoming garimpo cases [in the pipeline, `malaria`];
  - p_t: gold price in reais [in the pipeline, `commodity_prices`];
  - λ_t: policy dates [tested, E11], plus gold-buying points (DTVM/PCO) for variation
    across sites [to add];
  - q_i: SGB gold occurrences [in the pipeline, `geology`];
  - e_it: IBAMA seizures and equipment destruction [in the pipeline, `enforcement`];
  - c_i: river distances [in the pipeline], roads and airstrips [to add];
  - the destination logit: the SIVEP flow table [in the pipeline].
- **Block 2 (residents):**
  - R_it: local garimpo cases [in the pipeline] over population [in the pipeline];
  - fish: upstream mining H_it [C11, in the pipeline]; fishers and seguro-defeso [to add];
  - forest: MapBiomas C10 [in the pipeline];
  - transfers: Bolsa Família [to add];
  - heterogeneity in κ: FUNAI lands [in the pipeline, `protected_areas`] and the Census
    Indigenous and riverine population shares [to add].
- **Block 3 (wage):** no series exists for informal garimpo work. Census 2010/2022
  garimpeiro occupation counts and formal mining employment in RAIS are proxies;
  otherwise test only the sign of the complementarity, through cross-responses.
- **Block 4 (river feedback):**
  - directed matrices [in the pipeline];
  - drought: ERA5-Land precipitation and soil water [in the pipeline]; ANA river stage
    [optional];
  - geology control [`geology`].

  The spread test also needs a downstream aggregation of mining, next to the upstream
  one. That is a computation, not new data.
- **Block 5 (relapse):** IBAMA enforcement timing [in the pipeline, `enforcement`, dated
  records with coordinates]; optionally INPE DETER mining
  alerts for re-entry within a year.

**Threats.**

- **Geology.** Alluvial gold concentrates in lower reaches, which confounds the spread
  test; control for geology.
- **Malaria transmission and testing.** Cases measure mining only where malaria is
  transmitted and tested (Peixoto de Azevedo, a major hub, has 60 cases). Control
  programmes also move cases. Use state×year fixed effects and total positives or exams
  as controls. Garimpo cases move only weakly with testing ([E5](#e5-sivep-as-a-measure-of-garimpo-workers)).
- **Unverifiable local cases.** Repeat patients cannot be linked, so the residence field
  cannot be validated directly. Incoming cases are notified at their residence 85% of the
  time, so for them the infection site is not a default.
- **Dredges.** Dredge mining on rivers leaves little land footprint and is missed by
  MapBiomas. SIVEP partly captures it.

**Contribution.** The most novel part.

- The downstream-spread test is only possible with a directed river network linked to
  outcomes.
- The model says which policy works: if residents drive mining, enforcement alone
  relapses.
- It relaxes the one assumption of Pereira & Pucci's contest model (App. B) that matters
  here, that miners do not migrate between municipalities. Their results already point
  to outside crews:
  - effects are smaller by victim residence than by place of death (their Table C.6);
  - Indigenous victims are a small share;
  - effects are larger for deposits in Conservation Areas than in Indigenous lands.
- Colombian evidence points the same way: fewer than 20% of mine owners live in the
  municipality of their mine (Saavedra & Romero 2021, fn. 8), and gold miners migrate and
  recruit through social networks (Fletcher & Saavedra 2019).

## Lead 3: enforcement displacement

**Question.** When enforcement shuts down mining in one territory, how much moves
elsewhere, where does it go, and does the health burden move with it?

**Evidence so far.**

- *The enforcement collapse* ([E12](#e12-the-2019-20-shift-roraima-and-the-enforcement-collapse)): where IBAMA was present before 2015, fines fell
  after 2019 and garimpo cases rose, mostly among incoming crews. The result holds with
  deforestation-frontier and Priority List controls and through 2025, and is weakest
  with state×year FE. Fines in high-presence municipalities recover in 2023 only.
- *Single raids* ([E14](#e14-raids-and-displacement)): no measurable effect at the raided municipality or in
  bordering ones within a year. The displacement ratio is not identified from single
  raids. Neighbours with garimpo before the raid are not deterred; garimpo appearing in
  neighbours without it is matched by other malaria.
- *Raid intensity* ([E17](#e17-raid-intensity)): raids follow rising garimpo, and a year of raiding,
  including the sustained campaigns of 2023–25, does not lower garimpo malaria at the
  site, next door or within 150 km.
- *So far:* the level of deterrence moves garimpo; raids, single or sustained, do not
  show in SIVEP. Displacement beyond 150 km is untested.

**Shocks.**

- the Yanomami health emergency and enforcement operation (2023);
- large dredge operations on the Madeira River (2021, 2024, Operation Boiuna 2025);
- operations in Munduruku and Kayapó lands;
- in the other direction:
  - the 2016–18 collapse in federal field enforcement (IBAMA field agents 965 → 691;
    Nunes et al. 2024; used for homicides by Hemsley, Libera & Rocha 2026);
  - the 2019 drop in enforcement credibility, including political statements against
    destroying mining equipment. Where IBAMA was present before, fines fell and garimpo
    cases rose from 2019
    ([E12](#e12-the-2019-20-shift-roraima-and-the-enforcement-collapse));
- across the border: French Guiana's garimpo cases fall from about 5,700 (2004) to about
  100–180 a year from 2020, after its military operations against gold mining.
  Venezuelan infections peak in 2016–18.

**Design.**

- **Substitute sites.** Defined in advance as gold-bearing areas with river access that
  were not targeted, ranked by travel cost from the targeted territory along rivers and
  roads.
- **Outcomes.** Garimpo area and SIVEP incoming cases at substitute sites, by distance
  band, around each shock. The flow table shows whether workers from the same residence
  municipalities reappear at the substitute sites.
- **Displacement ratio.** The increase at substitute sites divided by the decrease in
  the targeted area; a ratio near 1 means pure relocation. The crew logit (lead 2) gives
  the model-implied ratio for comparison.
- **Where the health burden goes.** Malaria at the substitute sites, and in crews' home
  municipalities (the importation channel).
- **Deterrence or displacement next door.** Neighbours can respond in either direction:
  less garimpo where crews expect to be next, as in the Priority List's spillovers on
  deforestation (Assunção, McMillan, Murphy & Souza-Rodrigues 2023), and more where
  crews move. Split bordering and substitute sites by garimpo before the shock.
- **Cloud cover as an instrument** (Assunção, Gandour & Rocha 2023). DETER cloud cover
  instruments IBAMA fines, with next year's garimpo cases as the outcome. It gives an
  enforcement effect that does not rest on the 2019 date. The outcome must be garimpo
  against other malaria, since rain also drives transmission.

**Data.**

- **In the pipeline:**
  - IBAMA fines, embargoes, seizures and destruction terms (`enforcement`). They are
    dated, and over 90% of garimpo seizures and destructions carry coordinates. They
    have operation codes and names; destruction terms rarely reference a fine, so they
    link to the rest of an operation by operation code.
  - Legal Amazon garimpo actions:
    - seizures: 8–71 a year in 2008–16, 124 (2017), 46 (2019), 87 (2020), 207 (2021),
      404 (2023), 572 (2024), 517 (2025);
    - destruction terms (recorded from 2014): 28 (2019), 158 (2021), 322 (2023), 508
      (2024), 487 (2025);
    - garimpo fines: 25 (2019), 216 (2023), 293 (2024).

    Recorded garimpo enforcement is small before 2021 and surges from 2023, in Pará,
    Roraima, Mato Grosso and Amazonas. The 2019 collapse shows in all IBAMA fines, not
    in these counts.
  - The Priority List and the monitored list by municipality and year, 2008–2022
    (`enforcement`, from Zenodo record 8412144).
  - DETER's monthly cloud share per Legal Amazon municipality, 2005–2016
    (`cloud_cover`, from the replication package of Assunção, Gandour & Rocha 2023).
    It matches the authors' own panel closely. Thirteen months without a mask
    (most of the 2005–07 wet seasons) count as fully clouded, as INPE advises.
  - DETER-B alerts per municipality and month from August 2016 (`cloud_cover`),
    including 8,866 mining alerts in 114 municipalities to October 2026. They are a
    monthly garimpo measure that does not depend on SIVEP or on C11's 2020 step.
    Detection varies with cloud and the satellite mix (CBERS-4, then Amazonia-1 from
    2021), and alerts also guide IBAMA's targeting.
  - C11, SIVEP (yearly and monthly counts, and flows), the river network for travel
    distances.
- **To add:**
  - operation dates and areas from official reporting, to group records into
    operations where the operation code is missing;
  - DETER's monthly cloud masks after 2016, for the cloud-cover instrument over the
    2019+ panel: not published on TerraBrasilis, so by request to INPE or rebuilt
    from MODIS cloud masks;
  - the Priority Lists from 2023 (Portaria MMA 834/2023; GM/MMA 1.202/2024).

**Threats.**

- **Few operations.** Few large operations means few independent units; use
  randomization inference across placebo operation dates.
- **Coinciding national changes.** Several shocks coincide with national changes; use
  state×year fixed effects and placebo substitute sites without gold.
- **Dredges.** Dredge mining is invisible to land-cover maps; IBAMA seizure records and
  SIVEP partly fill the gap.

**Contribution.** It quantifies what is so far anecdotal in Brazil (Yanomami → Kayapó,
dredges returning on the Madeira within months). Displacement itself is documented
elsewhere:

- in Peru, Operation Mercury (Dethier et al. 2023) was followed by new mining nearby;
- after the 2023 Yanomami crackdown, malaria spilled over into Guyana (De Salazar et al.
  2024).

The one experimental benchmark is Saavedra (2022 WP).
- *Design:* Colombian municipalities were randomized to have five satellite-detected
  mine locations disclosed to the mayor, the Air Force, or both.
- *Results:* illegal mining fell in the disclosed 1 km cells and the 8 cells around them,
  but rose elsewhere in the same municipality: 11% gross, 7% net, so about a third was
  displaced. This came from information alone, not raids.
- *Limits relative to lead 3:*
  - The far-cell increase is in the illegal share of mined area, and is not significant
    in km².
  - Moves into other municipalities are not measured.
  - The outcome sample is about 110 municipalities.
- *Local collusion:* mayors are 15–16 pp less likely to confirm a true mine when it is
  illegal; the Air Force shows no gap. That supports telling local and federal
  enforcement apart.

Pereira, Pucci & Soares (2024, "Landing on Water") show the same kind of response for
drug trafficking: air interdiction moved routes onto rivers.

For deforestation, monitoring and enforcement work (Assunção, Gandour & Rocha 2023), and
the Priority List's neighbours cleared less rather than more. The argument for why
enforcement works there is that cleared land stays put, so offenders can be found.
Garimpo crews and dredges move, which makes displacement the first-order question.

What is new here is a displacement ratio for armed enforcement within Brazil and across
its borders, with the workers' origins observed. It directly tests prediction 1 of lead
2.

## Lead 4: Indigenous-land demarcation and mining inside protected territory

**Question.** Does the gap between legal protection and actual control, especially while
demarcation is pending, attract garimpo into Indigenous lands and protected areas?

**Evidence so far** ([E16](#e16-demarcation-and-garimpo-inside-indigenous-lands)).

- C11 garimpo inside each land is measured from the river trenches. Kayapó's 2020 area
  (11,582 ha) matches MapBiomas's published figure.
- Garimpo inside lands sits in a few large lands regularised long ago (Kayapó,
  Munduruku, Yanomami), and it surges after 2019. Pending lands hold almost none.
- Neither declaration nor homologation moves garimpo inside a land. The stage events
  fall mostly in 1991–2004, when garimpo inside lands was small, so the test has little
  power for the lands that matter.
- So far the evidence points to protection without control (lead 3), not to pending
  status. Anticipation of PL 191/2020 is untested.

**Mechanism.**

- **Protection without control.** Protected status blocks legal mining but not demand.
  Lands with intact deposits and weak state presence become targets.
- **Exposure while pending.** Demarcation of Indigenous lands moves through declared,
  delimited, homologated and regularized stages, and the pending stages may be the most
  exposed.
- **Anticipation.** Bills to legalize mining on Indigenous lands (e.g. PL 191/2020), and
  the mining-permit requests filed over them, act as signals that miners anticipate.

**Design.**

- **Demarcation.** A before-after comparison of mining inside Indigenous lands around the
  homologation date, exploiting the staggered stages.
- **Protected areas.** Strict-protection versus sustainable-use categories.
- **Anticipation.** An event study of permit requests and garimpo growth around the
  introduction of PL 191/2020.

**Data.**

- **To add:** permit requests over Indigenous lands (ANM microdata and SIGMINE).
- **In the pipeline:** C11, SIVEP, conservation units with creation year, and FUNAI's
  Indigenous lands with current stage and the date and act of each stage
  (`protected_areas`).
  - In the Legal Amazon states, 308 lands were homologated before 2013 and 20 from
    2013 (none in 2019–22; 4 on 2025-11-17). 21 were declared from 2013, among them
    Sawré Muybu and Munduruku-Taquara in the Tapajós garimpo region.
  - Homologations cluster in 2001–06 (up to 21 a year), so a staggered design around
    homologation has its events mostly early in C11's window.

**Threats.**

- **Political timing.** Demarcation timing is political and may itself respond to mining
  pressure; check for trends before demarcation.
- **Related literature.** Work on property rights in Indigenous lands and deforestation
  exists (e.g. Baragwanath & Bayi 2020), though not on mining. Two Colombian design
  precedents:
  - Romero & Saavedra (2019 WP) compare areas just inside and outside communal titles,
    before and after titling.
  - Ladino, Saavedra & Wiesner (2021, *JPubE*) show that a pre-announced
    coca-substitution programme triggered anticipatory planting that halved its effect.
    This is the template for the PL 191/2020 anticipation test.
- **Little variation in protection.** Pereira & Pucci rely on protected areas being
  stable: 90% of Indigenous lands and 80% of Conservation Areas existed by 2006. That
  supports protected status as exposure in lead 1 but leaves little staggered variation
  here, which is why this lead stays a section unless the stages within Indigenous lands
  vary enough.
- **Indigenous health data.** Indigenous health is poorly captured in municipal DATASUS
  data; it is recorded in a separate system run by the Indigenous health secretariat
  (SESAI).

**Contribution.** It explains where displaced crews go, connecting the legal map to the
substitute sites of lead 3.

## Work plan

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
- *Formats:* `src/river_pollution_brazil/data/output_file_formats.md`.

**Next, toward initial evidence for every lead.**

1. **Lead 4, continued.** The stages have a first pass ([E16](#e16-demarcation-and-garimpo-inside-indigenous-lands)).
   - Anticipation around PL 191/2020: permit requests over Indigenous lands (ANM
     microdata, SIGMINE polygons), and garimpo inside lands from 2020 with C11's step
     absorbed by year FE.
   - Garimpo inside lands against enforcement presence and the 2019 collapse (E12 at
     the land level).
2. **Malaria importation.** Novelty check first, then the test with the flow table.
3. **Lead 2, continued.** Prediction 5 has a first pass ([E15](#e15-who-responds-to-what-local-and-incoming-workers)).
   - Prediction 2: a downstream aggregation of mining, for the spread test.
   - The residents' side with fishing dependence: registered fishers and seguro-defeso,
     Bolsa Família.
4. **Lead 3, continued.**
   - Substitute sites beyond 150 km (river distance, residence flows), the large
     operations (Yanomami 2023, the Madeira dredges) as events, and the crew logit.
   - The cloud-cover instrument for fines in 2006–2016, from `cloud_cover`: clouds
     predict all IBAMA fines, with next year's garimpo against other malaria as the
     outcome. After 2016: DETER's cloud masks from INPE on request, or monthly MODIS
     cloud cover by municipality from Earth Engine.
   - DETER-B mining alerts as a monthly garimpo outcome for
     [E14](#e14-raids-and-displacement) and [E17](#e17-raid-intensity).
5. **Lead 1, if it stays in.** Permit events (`ProcessoEvento`: rejections,
   cancellations, forfeitures) and the Monitor da Mineração layer (polygons, the MEND
   flag for ghost permits).
6. **Activity measure.** Still untried:
   - monthly VIIRS composites (EOG's VNL monthly, NASA Black Marble VNP46A3);
   - the unmasked annual layers;
   - light at C11 garimpo polygons;
   - the C11 active-phase share (to 2019).
7. **Optional water outcome.** Station turbidity from 2008, or satellite river
   turbidity, as a pollution outcome of upstream garimpo ([E8](#e8-amazon-station-coverage-for-turbidity)).

## Evidence

Each entry gives the question, the result and where its code lives. "HPC scratch" means
the code exists only outside the repo.

### E1. Pollution arm and mercury data

*Code: `src/river_pollution_brazil/analysis/pollution/model.py`, `output/notebooks/pollution/` (memo).*

- **Results.** Pasture raises lead (+5 pp) and cadmium (+4 pp) violations, and
  agriculture raises COD (+4% per SD). Upstream mining raises lead violations by about
  4 pp.
- **Mercury coverage.** The project's stations have essentially no mercury readings in
  the Amazon:
  - the ANA Amazon and Tocantins basins have 4 readings in total, at two Teles Pires
    stations in 2019–20;
  - the Madeira has none;
  - no state-network station with mercury was found in the Amazon.
- **Unit coding.**
  - 58 station-periods mix values of 0.0002 or below with values of 0.1 or above, which
    looks like µg/L entries in a mg/L column.
  - The pipeline sets such values to missing (`drop_unit_errors`): 209 values, 177 of
    them mercury, 24 lead, 7 arsenic and 1 cadmium.
  - The mining → mercury coefficient then falls from +13.7 pp to +5.7 pp (SE 4.35,
    bootstrap p = 0.34, 11 basins). Lead and cadmium are unchanged.
- **Where mercury is identified:** 15 stations in MG, SP, RJ and SC, sampled mostly
  1985–99.

### E2. The Amazon mining-presence result

*Code: `src/river_pollution_brazil/analysis/health/model.py`, `output/notebooks/health/02_analysis.ipynb`; the gold
and 2020 diagnostics in `src/river_pollution_brazil/analysis/health/garimpo_gold.py` and
`output/notebooks/health/03_garimpo_gold.ipynb`.*

- **Result.** Where mining (C10, class 30) appears within 50 km upstream, Amazon infant
  deaths rise by 0.21 log points, about 23% (bootstrap p = 0.0015). It rests on 36
  onsets in 18 basins, and the injury placebo is flat.
- **Where the onsets are.**
  - 13 of the 36 are in Maranhão and 5 on the northeast Pará coast.
  - 11 fall in 2020, the year of a national C10 mapping step: 41 first-time upstream
    onsets in Brazil in 2020, against about 7 a year before, and 30 of them outside the
    Amazon.
  - Mapped mining area rose 29% (Amazon 37%) that year, against 4–8% a year before.
- **Robust:** dropping the 2020 onsets gives +0.26 (boot p 0.006). Dropping onsets from
  2020 on gives +0.26 (boot p 0.009), on 2000–2019 only +0.27 (0.013), and dropping
  2020–21 +0.21 (0.005). Dropping the Maranhão and coastal-Pará switchers gives +0.25
  to +0.26 (boot p ≤ 0.014).
- **No dose-response.**
  - The median mined share at onset is 0.0009 pp of the 50 km reach, a pixel or two.
  - Keeping only switchers with at least 0.01 pp at onset+1 gives +0.06 (p = 0.18).
- **Not specific to 2013:** onsets in 2012 or earlier give +0.22 (boot p = 0.076, 11
  switchers); onsets in 2013 or later give +0.19 (p = 0.001, 25 switchers).
- **Not gold** (C11, see E4): the result is unchanged after dropping every municipality
  with gold upstream. C11 assigns the onsets mainly to non-gold mining.

### E3. The C11 mining-substances layer

*Code: `scripts/prepare_mapbiomas_mining.py`, `src/river_pollution_brazil/data/sources/land_cover/mining.py`
(`data preprocess --source land_cover --product mining`), `panels.adm2_upstream_mining`;
checks in `output/notebooks/garimpo/01_measurement.ipynb`.*

- **Build checks.**
  - Per-trench totals are constant across years, and groups and phases add up.
  - The extract counts 1.3–1.8% more mined pixels than the national area table, steadily
    across years. This is probably pixels on trench boundaries counted twice.
- **National garimpo gold:** 202 km² (1985), 1,251 (2000), 1,440 (2013), 1,804 (2019),
  2,076 (2020), 2,920 (2025).
  - The layer is not a cumulative scar map: 859 of 3,640 class-years fall. It changes
    slowly, though.
  - Growth: 20–48% a year in 1985–90 (the series ramping up), under 1% in 2000–11, 2.7%
    in 2012–15, 4.3% in 2016–19.
- **The 2020 step.** Garimpo gold rises 15.1% and all mining 13.1% in 2020, against
  4.0–9.7% and 3.3–8.4% in the other years of 2016–2023. Industrial gold rises 12.8%,
  against 1.7–2.9% in 2016–19. The step appears in every class, so part of it is a change
  in classification between years.
- **Exposure within 50 km upstream.**
  - Garimpo gold is upstream of 112–134 municipalities a year (137 ever: MG 51, PA 27,
    MT 22, MA 10, AP 7), and of 678 without the 50 km cap.
  - It switches on 39 times in 27 municipalities (22 in MG, 5 in the Amazon), with a
    median share at onset of 1.3 × 10⁻⁶. The 2020 step shows up as growth where gold
    already was.
  - An onset design on garimpo gold therefore has nothing to identify from.
- **The C10 onsets in C11.** Of the 216 municipalities whose upstream C10 mining switches
  on, only 9 ever have garimpo gold within 50 km (MA 6, MG 2, RO 1).
  - The largest C11 group one year after onset, among the 36 Amazon switchers:
    garimpo of unknown substance 14, other garimpo 7, non-gold industrial 7, garimpo gold
    6 (all MA), none 2.
- **C10 and C11 disagree in places.** Nova Guarita's C11 gold share alone (3.03 pp in
  2000) exceeds its C10 total mining share (1.97 pp).

### E4. Gate: upstream garimpo-gold share and health

*Code: `src/river_pollution_brazil/analysis/health/garimpo_gold.py`, `output/notebooks/health/03_garimpo_gold.ipynb`;
tables in `output/analysis/health/garimpo_gold/`.* Municipality and state×year FE,
clustered by Otto-3 basin (38–57 clusters), wild-cluster bootstrap. Controls: other
upstream mining, the local C10 mining terms, the health arm's controls. Sample:
2000–2019.

- **Identifying variation.** Among municipalities with gold upstream at some point:
  - 32 Amazon municipalities gain at least 0.01 pp of gold share at 50 km, and 39 at
    200 km;
  - the variation is concentrated in three basins (Teles Pires, Tapajós, Gurupi);
  - the within-municipality SD is 0.04–0.09 pp.
- **Coefficients** (per within-SD of gold share, bootstrap p):

  | Outcome | 50 km | 200 km |
  |---|---|---|
  | Infant deaths | +2.1% (0.11) | +1.5% (0.010) |
  | Congenital hospitalizations | +9.3% (0.06) | +7.0% (0.065) |
  | Toxic poisoning | +6.5% (0.08) | +8.7% (0.031) |
  | Injury and poisoning (placebo) | +3.5% (0.10) | +5.3% (0.005) |
  | Injuries (placebo) | +3.7% (0.15) | +5.4% (0.004) |

  The Amazon-only term gives 1.5–1.7 times these per-SD effects (with a larger SD) and
  the same pattern. LBW, preterm and perinatal are null.
- **The placebo fails.** Injury hospitalizations rise as much per SD as infant deaths, and
  at 200 km they have the strongest bootstrap p-values. Something trending in gold
  municipalities raises hospitalizations in general.
- **One municipality at 50 km.** Without Centro do Guilherme (MA), infant deaths fall
  from 0.35 to 0.16 per pp (boot p 0.62). At 200 km the coefficient rises, but so do the
  placebos (2.4 per pp, boot p 0.004).
- **Not robust to 2020.** On 2000–2024, infant deaths fall to a third (0.11 per pp,
  p = 0.24) and the placebos become significant.
- **Outside the Amazon** the gold term has almost no variation (within SD 0.005–0.014
  pp) and is unidentified.
- **The earlier presence result is not gold.** It is unchanged after dropping every
  municipality with gold upstream:
  - dropping gold within 50 km: +0.21 (boot p 0.0003), 29 switchers;
  - dropping gold within 200 km: +0.22 (boot p 0.0005), 27 switchers;
  - the injury placebo is flat in both.
- **Local gold does not explain it.** 65% of gold pixels in the 50 km sample (40% at
  200 km) lie in the municipality's own trenches, which the upstream arm does not use.
  Adding the local C11 gold share is a check, not a design, since local gold is
  confounded with the local economy.
  - Local gold moves within 58 municipalities of the 50 km sample (within SD 0.12 pp).
  - The upstream coefficients barely change: infant deaths 0.345 → 0.327 per pp at
    50 km and 0.383 → 0.365 at 200 km; injury placebos 0.56 → 0.65 and 1.32 → 1.36.
  - Local gold has no significant coefficient for any outcome (boot p ≥ 0.11), and the
    failed placebo stays.

### E5. SIVEP as a measure of garimpo workers

*Code: `src/river_pollution_brazil/data/sources/malaria` (the sample rules); checks in
`output/notebooks/garimpo/01_measurement.ipynb`, tables in
`output/analysis/garimpo/measurement/`.*

- **Sample.** 5.38 million positive exams, excluding cure-verification slides. 312,276
  are garimpo cases.
  - The garimpo share of positives is 3–8% until 2019, then 10.9% (2020), 14.5%, 17.7%
    (2022), 13.6% and 11.2%.
  - The rise is driven by Roraima: 12,010 cases in 2022, against fewer than 100 a year
    until 2017.
- **Completeness.** For Brazil-infected garimpo cases, the infection and residence
  municipality are filled and valid in over 99.9% of records.
- **The split.** 60.3% of Brazil-infected garimpo cases are local and 39.7% incoming;
  13.5% come from another state.
  - The main flows run between neighbours or along known garimpo routes: Boa Vista →
    Alto Alegre (19,676) and Mucajaí (6,238), Novo Progresso → Itaituba, Ariquemes →
    Itapuã do Oeste, Laranjal do Jari → Almeirim.
  - The local share is a property of each hub: Alto Alegre 2%, Maués 13%, Itaituba 78%,
    Jacareacanga 86%, Calçoene 92%.
  - The national dip to 30% local in 2022 is composition (Roraima).
- **Who the local cases are.**
  - They look like workers: 84% male and 4% under 15, against 58% and 34% for other
    malaria in the same municipalities.
  - They have less schooling than incoming cases (12% vs. 27% with secondary school or
    more) and more Indigenous patients (5.7% vs. 0.9%), so the two are different
    populations.
  - Incoming cases are notified at their residence 85% of the time. For local cases,
    residence, infection and notification coincide, so a default-filled infection site
    cannot be ruled out.
- **Infection abroad.** 20.5% of garimpo cases were infected abroad: French Guiana
  33,600, Venezuela 17,200, Guyana 11,400, Suriname 1,500.
  - 5,391 of them are foreign residents, mostly Venezuelans infected in Venezuela (4,945,
    peaking in 2016–18). They have no Brazilian residence and are not in the flow table.
- **Testing.** Year-on-year changes in garimpo cases correlate 0.17–0.28 with changes
  in exams (pooled, top 25 infection municipalities and the 61 with at least 100 cases),
  against 0.47–0.53 between other positives and negatives. So garimpo counts are not
  mainly testing-driven.
  - Negative exams carry almost no infection or residence site from 2007, so testing is
    measured by notification municipality.
- **Fit to mapped mining.** Spearman correlation with 2010–22 mean garimpo cases across
  the 808 municipalities of the Legal Amazon states:

  | Measure | Local | Upstream 50 km | Upstream 200 km |
  |---|---|---|---|
  | C10 mining | 0.37 | 0.26 | |
  | C11 garimpo gold | 0.36 | 0.26 | 0.26 |
  | C11 garimpo, all substances | 0.36 | 0.29 | 0.30 |

  - C11 gold does no better than C10 mining, and the local measures fit best.
  - C11 gold is the most restrictive: 80% of case municipalities have no local garimpo
    gold, and they hold a third of the cases. Under C10, 54% have no mapped mining and
    they hold 3.8% of the cases.
  - Large case municipalities with little or no mapped gold: Alto Alegre, Calçoene,
    Mucajaí, Aripuanã. Their garimpos lie in Indigenous territories or across the
    border, are mapped under another substance, or are too small for 30 m pixels.
  - SIVEP and C11 are therefore complementary measures, not substitutes.
- **Coding breaks.**
  - `id_lvc` is the consistent cure-verification flag; `tipo_lam`'s LVC code fades out
    after 2010.
  - Race is missing before 2011, schooling is not comparable before 2011, and recurrence
    flags exist from 2011.

### E6. SGB gold geology

*Code: `src/river_pollution_brazil/data/sources/geology`; checks in
`output/notebooks/garimpo/01_measurement.ipynb`.*

- **Fit to C11 garimpo gold in 2020.**
  - 96% of garimpo-gold area lies inside a gold province, 44% inside a gold district,
    and 92% within 10 km of a gold occurrence.
  - Much of that is mechanical: occurrences were recorded at garimpos, and provinces
    were drawn around known mining.
  - With only the 1,073 never-exploited occurrences, 16% of garimpo-gold area is within
    10 km and 48% within 25 km.
- **Relevance across the 808 Legal Amazon municipalities.** Spearman correlation with
  2004–24 garimpo cases by infection municipality:
  - all occurrences 0.41, never exploited 0.38, garimpo-status 0.34;
  - district share 0.33, province share 0.29.
  - The never-exploited count predicts about as well as all occurrences, but only 74
    Amazon municipalities have one. Case municipalities without one hold 14.7% of cases;
    Maués (9,054 cases) and Porto Velho (3,992) have none.
- **Weak spots.**
  - The district polygons miss much of the Tapajós and Roraima: Itaituba's district
    share is 0.23%, and Amajari's is 0 despite 71 never-exploited occurrences.
  - The Rondônia garimpo cluster has no gold geology (probably tin).
  - Four of the top ten municipalities by occurrences are in Minas Gerais, so the
    measures are used within the Legal Amazon only.

### E7. CFEM royalties by permit

*Code: HPC scratch.* Only 289 of 15,461 gold garimpo processes in the permit layer carry
accumulated CFEM. CFEM therefore cannot measure declared sales by permit. The ghost-permit
test has to use the satellite side (mined area inside the permit, `transborda`) and sales
from other sources.

### E8. Amazon station coverage for turbidity

*Code: HPC scratch.*

- Turbidity at basin-1 stations is thin before 2008 (≤ 11 stations a year), then
  30–80 Madeira stations a year from 2009.
- Electrical conductivity is the most continuous series (1997–2016).
- Only 10 Amazon stations in the pollution mining sample switch mining presence with
  turbidity or suspended solids on both sides, and 7 of those switch in 2020–21.
- A station-based water outcome is therefore feasible only after 2008. Satellite river
  turbidity is the alternative.

### E9. Moreno-Louzada's design

*Code: `src/river_pollution_brazil/analysis/health/moreno_louzada.py`, `output/notebooks/health/04_moreno_louzada.ipynb`;
tables in `output/analysis/health/moreno_louzada/`.*

- **Design.**
  - *Exposure:* any SGB gold occurrence in an Otto-4 sub-basin upstream of one the
    municipality intersects (`gold_upstream_otto4`).
  - *Price:* the log annual gold price in BRL (Pink Sheet × BCB).
  - *Sample:* the Legal Amazon (eight states and Maranhão west of 44°W), without the
    municipalities holding an occurrence, 2007–2021.
  - *Model:* municipality and year FE, weighted by mean births.
- **Sample.** 772 Legal Amazon municipalities. 154 hold an occurrence, leaving 618 (his
  616). 161 are exposed, in 117 Otto-3 basins.
- **The price.** The log price in BRL rises from 7.21 (2007) to 9.18 (2021), with one
  step of +0.51 in 2020. Over the window the interaction is close to exposure × trend.
- **Baseline** (per 1,000 births per log point; p-values Otto-3 / wild bootstrap /
  two-way basin×year / P-E / random walk):

  | Outcome | Estimate | SE (Otto-3) | p-values | Mean |
  |---|---|---|---|---|
  | Anomalies at birth | +0.84 | 0.98 | 0.39 / 0.43 / 0.40 / 0.001 / 0.79 | 5.3 |
  | Low birth weight | −1.24 | 1.36 | 0.37 / 0.46 / 0.38 / 0.03 / 0.68 | 75 |
  | Preterm (2012–21) | +5.5 | 4.2 | 0.19 / 0.30 / 0.18 / 0.04 / 0.72 | 122 |
  | APGAR 5 min < 6 | −0.26 | 0.88 | 0.77 / 0.80 / 0.80 / 0.72 / 0.84 | 7.6 |
  | Infant deaths, non-external | +0.12 | 0.39 | 0.76 / 0.77 / 0.71 / 0.47 / 0.72 | 15.4 |
  | Infant deaths, congenital | +0.31 | 0.10 | 0.003 / 0.016 / 0.001 / 0.000 / 0.78 | 2.8 |
  | Congenital hospitalizations | −2.58 | 0.98 | 0.009 / 0.053 / 0.023 / 0.002 / 0.84 | 16.7 |
  | Injury hospitalizations (placebo, per 1,000 pop.) | −0.75 | 0.31 | 0.018 / 0.070 / 0.034 / 0.000 / 0.82 | 5.1 |

  N = 9,264 municipality-years (6,178 for preterm). His anomaly estimate is +2.28
  (SE 1.16).
- **Robustness of the anomaly coefficient.** It stays between 0.41 and 1.03 and is
  insignificant under the clustered and bootstrap inferences in every specification:
  - state×year FE: 0.44;
  - dropping 2015–17: 0.96;
  - unweighted: 0.41;
  - without Manaus and Belém: 0.63;
  - 2004–2023: 0.99;
  - USD price: 1.03.

  Never-exploited occurrences give 2.36 (p 0.09) on 103 exposed municipalities. The
  downstream-gold placebo gives 1.79 (p 0.11), as large as upstream gold.
- **Congenital infant deaths** survive dropping 2015–17, the capitals, the downstream
  control and the USD price (0.31–0.48). They halve with state×year FE (0.15, p 0.15),
  fall to 0.07 unweighted and to 0.18 on 2004–2023 (p 0.06), and are insignificant for
  never-exploited deposits.
- **The placebo fails.** Injury hospitalizations fall significantly in most
  specifications (bootstrap p 0.03–0.07 in seven of twelve). Congenital
  hospitalizations fall too, opposite in sign to congenital deaths.
- **No first stage.**
  - Upstream C11 garimpo gold: +0.001 pp per log point (p 0.20–0.21; 2007–19, mean
    0.005–0.008 pp).
  - Upstream garimpo malaria cases: −0.01 log points (p 0.97).
  - Garimpo malaria cases in the municipality: +0.05 (p 0.73).
- **Inference.**
  - Two-way clustering gives SEs within 25% of the Otto-3 SEs.
  - The price-exposure SE (arXiv 2512.10076, Theorem 1, with the price demeaned over the
    sample years) is 26–86% of the Otto-3 SE and close to clustering by year. It treats
    the 15 yearly prices as independent, which a persistent price with serially
    correlated residuals violates, and it rejects where nothing else does.
  - Randomization over 1,999 driftless random-walk price paths with the observed
    volatility gives p = 0.68–0.84 for every outcome.
- **Reading.** The design does not reproduce his result in this data. What remains
  (congenital deaths) depends on regional trends, comes with a failed placebo and has
  no first stage, so it reads as differential trends between exposed and other
  municipalities rather than a price-driven health effect.

### E10. Garimpo supply and the gold price

*Code: `src/river_pollution_brazil/analysis/garimpo/supply.py`, `output/notebooks/garimpo/02_price_supply.ipynb`;
tables in `output/analysis/garimpo/price_supply/`.*

- **Design.** Lead 1's γ term on its own.
  - *Exposure:* the municipality's own never-exploited SGB gold occurrences (binary)
    × the log gold price in BRL.
  - *Outcomes:* the C11 garimpo share of its own trenches (gold, and all substances;
    2004–2019) and SIVEP garimpo cases by infection municipality (all, local, incoming,
    any case; log(1 + cases), 2004–2024).
  - *Model:* Legal Amazon, municipality and year FE, unweighted, Otto-3 clusters.
  - *Placebos:* tin occurrences × price, and non-garimpo malaria as an outcome.
- **The geology is where garimpo is.** 74 of 772 municipalities hold a never-exploited
  occurrence. They hold 85% of the 248,000 garimpo cases of 2004–2024.
- **Event study** (exposed vs. other municipalities, relative to 2004):
  - *C11 garimpo:* the gap grows smoothly from 0 to 0.05 pp (gold) and 0.07 pp (all
    substances) by 2019, including 2012–15, when the price was flat.
  - *Garimpo cases:* flat or falling through 2018 (−0.20 log points in 2018), while the
    price rose by 1.3 log points. Then about +0.5 from 2019, almost all among incoming
    workers, and unchanged through 2024.
  - *Without Roraima:* the break shrinks to 0.25–0.30 and is not significant.
- **Price × deposits** (per log point of the price; Otto-3 p, random-walk p):

  | Spec | C11 gold (pp) | Garimpo cases | Incoming cases | Other malaria (placebo) |
  |---|---|---|---|---|
  | Baseline | +0.030 (0.13, 0.84) | +0.21 (0.26, 0.78) | +0.24 (0.18, 0.78) | −0.12 (0.48, 0.85) |
  | Without Roraima | +0.034 (0.12, 0.84) | +0.04 (0.71, 0.86) | +0.07 (0.49, 0.79) | −0.22 (0.15, 0.84) |
  | 2004–2012 | +0.011 (0.16) | −0.08 (0.47) | −0.05 (0.58) | −0.30 (0.14) |
  | Deposit trend | −0.023 (0.07, 0.46) | +0.77 (0.01, 0.17) | +0.65 (0.007, 0.18) | +0.49 (0.18, 0.21) |
  | State×year FE + deposit trend | −0.029 (0.08) | +0.86 (0.01) | +0.73 (0.003) | +0.67 (0.03) |

  - The tin placebo is negative (−0.37 on cases, p 0.07).
  - The deposit-trend coefficient measures the deviation from a linear trend, i.e. the
    2019 break. Other malaria moves with it, so it is not a price elasticity.
- **Inference.** The restricted wild-cluster bootstrap gives p ≈ 0.005 for the C11
  shares in every specification, including those where the sign flips. With 74
  exposed municipalities in few basins and zeros elsewhere it over-rejects, so the
  Otto-3 and random-walk p-values are the ones to read.
- **Reading.**
  - Gold geology locates garimpo, but within municipalities garimpo follows a trend
    (C11) and a post-2019 break concentrated in Roraima (SIVEP), not the gold price.
  - The price lever is not identified from price × geology.
  - The 2019 break coincides with the enforcement collapse and the Yanomami rush as
    much as with the 2020 price step. It persists through the 2023 reversal.

### E11. Garimpo and the laundering rules

*Code: `src/river_pollution_brazil/analysis/garimpo/laundering.py`, `output/notebooks/garimpo/03_laundering.ipynb`;
tables in `output/analysis/garimpo/laundering/`.*

- **Design.** Lead 1's main equation.
  - *Exposure (IGD):* never-exploited SGB gold occurrences inside protected areas that
    bar mining and were in force by 2012, in the municipality (binary). Variants add
    upstream deposits, or count any gold occurrence.
  - *Terms:* IGD × post-2013 and IGD × post-2023 (the post-2023 term is relative to
    2013–22). The log BRL gold price × never-exploited deposits is a control.
  - *Outcomes:* C11 garimpo in the municipality's own trenches (2004–2019), SIVEP
    garimpo cases (all, local, incoming, any; 2004–2024), and gold PLG requests and
    grants.
  - *Model:* Legal Amazon, municipality and year FE, unweighted, Otto-3 clusters.
  - *Checks:* state×year FE; the law dated from 2014; IGD × post-2016; an IGD trend;
    without Roraima; garimpo enforcement counts; gold municipalities only; the exposure
    variants.
  - *Placebos:* tin in protected areas × the same dates, and non-garimpo malaria as an
    outcome.
  - *Inference:* the wild-cluster bootstrap and a permutation of IGD across
    municipalities, rebuilding every IGD term.
- **Exposure.** 27 of 772 municipalities, in 19 Otto-3 basins (Pará 9, Roraima 6,
  Amapá 6). They hold 42% of garimpo cases and 14% of gold PLG requests.
  - The same 27 are exposed whether Indigenous lands are dated by FUNAI's acts or
    counted as in force from homologation onward by their current stage.
- **Event study** (IGD vs. other municipalities, relative to 2012):
  - *C11 garimpo:* the gap falls smoothly from +0.05 pp (2004) to −0.03 pp (2019), with
    no step in 2013.
  - *Garimpo cases:* −0.25 to −0.29 in 2013–15, near zero through 2018, then +0.77
    (2019) to +1.45 (2023). Non-garimpo malaria rises from 2019 too (+0.6 to +0.9).
  - *Gold PLG requests:* −0.1 to −0.25 before 2012, +0.20 to +0.61 in 2013–22, and
    −0.05 and −0.13 in 2023–24. Grants are flat.
- **Estimates** (Otto-3 p; wild-cluster bootstrap p; permutation p):

  | Outcome | IGD × post-2013 | IGD × post-2023 |
  |---|---|---|
  | C11 garimpo gold (pp) | −0.036 (0.19) | — |
  | Garimpo cases | +0.34 (0.51; 0.63) | +0.91 (<0.01; 0.001) |
  | Non-garimpo malaria (placebo) | +0.50 (0.12; 0.17) | +0.45 (0.16; 0.25) |
  | Gold PLG requests | +0.49 (<0.01; 0.001; 0.001) | −0.48 (<0.01; 0.002; 0.001) |
  | Gold PLG grants | −0.05 (0.47) | −0.16 (0.04) |

  - *Gold PLG requests:*
    - The post-2013 term holds with the law dated from 2014, the post-2016 term,
      without Roraima, with the enforcement control and with state×year FE (+0.47 to
      +0.50).
    - Within gold municipalities it is +0.35 (permutation among them p 0.002); with an
      IGD trend +0.29 (p 0.05).
    - The post-2023 term is −0.20 within gold municipalities (p 0.13).
  - *Garimpo cases:*
    - The post-2013 term changes sign with an IGD trend, without Roraima or with the
      post-2016 term.
    - The post-2023 term has the wrong sign for a closed laundering route. It falls to
      +0.34 (p 0.15) with an IGD trend.
    - IGD × post-2016 is +0.88 (p 0.03) on cases and +0.52 (p 0.03) on non-garimpo
      malaria.
  - *Tin placebo:* tin in protected areas × post-2013 also raises gold PLG requests
    (+0.41, p 0.01), with the IGD term at +0.39.
- **Inference.** Permuting IGD across all Legal Amazon municipalities rejects for the
  non-garimpo malaria placebo too (p 0.001–0.06 in the baseline and state×year specs),
  and within gold municipalities for its post-2013 term (0.04). IGD municipalities are
  not exchangeable with others for the malaria outcomes. For the permit outcomes the
  permutation agrees with the Otto-3 and bootstrap p-values.
- **Timing of the requests** (`mining_requests_monthly`, by protocol quarter, 2009–2025;
  IGD × quarter relative to 2013Q2, municipality and quarter FE):
  - Legal Amazon gold requests double in 2013, but the surge runs from 2012Q4 to 2013Q3
    and sits in other deposit municipalities (406 in 2013Q2, before the law). IGD's
    share is 8–12% in 2009–14, lowest in 2013Q3 (2.6%), 19–27% in 2018–22 and 8–16% in
    2023–25.
  - The IGD gap rises from −0.38 (2009) to −0.13 (2013) before the law, dips in 2013Q3
    (−0.27, SE 0.11), stays near −0.11 in 2014–18 apart from a 2015 burst, and is +0.12
    to +0.21 in 2020–22. It falls to −0.11 in 2023: from 2023Q1 in the full sample,
    from 2023Q2 among gold municipalities.
  - A scan of IGD × post-q over 2010Q1–2022Q4 barely discriminates (the SSR ranges
    over 27 of 2,921). The least-squares break is 2019Q3 in both samples.
  - Requests come in batches from a few municipalities: Jacareacanga (134 in 2020),
    Altamira (57 in 2013), Amajari (54 in 2015), São Félix do Xingu.
- **Reading.**
  - The annual post-2013 term in the requests is a slow divergence and a 2019–22 surge,
    not a response to the good-faith rule: nothing moves in the quarter the rule starts,
    and the pre-2013 gap was already closing. An IGD trend cuts the term to +0.29. Part of the
    rise is shared by tin-bearing protected regions.
  - The fall from 2023 fits the closing of the route, but it starts around the Yanomami
    emergency (January 2023) as much as the April suspension, and it coincides with the
    July 2023 electronic invoice for gold (IN RFB 2.138/2023).
  - Measured garimpo does not follow the dates either. C11 follows a trend that ends
    before 2023, and the case series follows the 2019 break, which non-garimpo malaria
    shares.

### E12. The 2019–20 shift: Roraima and the enforcement collapse

*Code: `src/river_pollution_brazil/analysis/garimpo/shift.py`, `output/notebooks/garimpo/04_shift_2019.ipynb`;
tables in `output/analysis/garimpo/shift_2019/`.*

- **Question.** Garimpo cases, gold PLG requests and non-garimpo malaria all break
  around 2019–20 in IGD municipalities (E11). Is that the Roraima rush, the collapse of
  IBAMA enforcement, or both?
- **Roraima.** Totals and lead 1's IGD event study split into IGD municipalities in
  Roraima (6) and elsewhere (21), relative to 2018:
  - *Roraima:* garimpo cases were already rising before 2019 (9–55 a year in 2012–17,
    396 in 2018), jump to 2,261 (2019) and 11,785 (2022), and fall to 5,977 (2023),
    1,288 (2024) and 288 (2025) with the Yanomami operation (garimpo enforcement +2.2 in
    2023–24).
    Non-garimpo malaria rises steadily from 2,044 (2012) to 26,897 (2024), without a
    2019 break: Indigenous people infected in the rush need not carry the garimpo code,
    so E11's outcome placebo is contaminated in Roraima.
  - *Elsewhere:* cases are flat in 2013–18 and rise steadily from 2019 (+0.45) to 2024
    (+1.20), with no reversal after 2023; non-garimpo malaria moves less (+0.27 to
    +0.43). The post-2023 fall in gold PLG requests (−0.28, −0.38) is here.
- **Enforcement presence** (lead 3's 2019 shock).
  - *Design:* presence is the log mean yearly IBAMA fines of 2010–2014 (any infraction),
    standardised over the Legal Amazon. On 2015–2024, presence × post-2019 and
    × post-2023, with the price × deposits control, municipality and year FE, Otto-3
    clusters (143) and the wild-cluster bootstrap.
  - *Checks:* presence from non-mining fines or from 2005–2010; state×year, IGD×year and
    gold×year FE; without Roraima; gold municipalities only.
- **Estimates** (per SD of presence; Otto-3 p; bootstrap p):

  | Outcome | × post-2019 | × post-2023 |
  |---|---|---|
  | IBAMA fines (first stage) | −0.192 (<0.001; <0.001) | +0.126 (<0.001; <0.001) |
  | Garimpo cases | +0.089 (0.03; 0.03) | −0.022 (0.32) |
  | Incoming garimpo cases | +0.080 (0.015; 0.014) | −0.014 (0.48) |
  | Local garimpo cases | +0.063 (0.09; 0.10) | −0.028 (0.33) |
  | Gold PLG requests | +0.049 (0.046; 0.045) | −0.031 (0.27) |
  | Non-garimpo malaria (placebo) | +0.028 (0.47; 0.51) | −0.080 (0.014) |

  - *Event study:* fines are 0.13–0.18 above 2018 in 2015–17 and −0.14 in 2020; cases are
    flat in 2015–17 (within ±0.025) and rise from +0.065 (2019) to +0.124 (2022).
  - *Cases:* +0.075 to +0.089 with the presence variants and the IGD×year and gold×year
    FE; +0.066 (p 0.09) with state×year FE and +0.069 (p 0.09) without Roraima; +0.24
    (p 0.035) within gold municipalities.
  - *Requests:* +0.03 to +0.06 in the checks, p 0.05–0.28.
- **The deforestation frontier.** IBAMA was present where forest was being cleared, and
  clearing also surged from 2019. The frontier does not explain the case response.
  - *Correlation:* presence is barely correlated with forest loss in 2010–2014 (−0.05)
    and weakly with forest cover in 2014 (+0.19; own trenches, MapBiomas C10).
  - *Clearing:* forest loss rose with presence in 2019–21 only (+0.10, +0.07 and
    +0.06 pp a year against 2018), so the enforcement collapse also shows in clearing.
  - *Cases × post-2019* (baseline +0.089):
    - with the frontier measures × the periods: +0.085 (p 0.035);
    - with state×year FE as well: +0.061 (p 0.09);
    - with current forest loss as a control: +0.090 (p 0.03);
    - with a presence trend: +0.071 (p 0.08, bootstrap 0.04).
  - *Incoming cases:* +0.054 to +0.079 across these checks (p 0.016–0.06).
  - *Placebo:* non-garimpo malaria stays at 0.00 to +0.05 (p ≥ 0.2).
- **Permutation inference.** Permuting presence across municipalities (999 draws):
  - post-2019 cases p 0.001, and 0.002 within states;
  - incoming 0.002, local 0.003 and gold PLG requests 0.013 within states;
  - placebo 0.26 (0.36 within states).

  Single-municipality permutation ignores the spatial clustering of presence and
  outcomes. The Otto-3 and bootstrap p-values stay the conservative inference.
- **The Priority List.** The Ministry of the Environment's list concentrated monitoring and
  enforcement on frontier municipalities (`enforcement`, 2008–2022).
  - *Overlap:* presence is correlated with list status in 2015–2018 (0.51); all 75
    municipalities ever listed are in the top two presence quintiles.
  - *Cases × post-2019:* +0.095 (Otto-3 p 0.014, bootstrap 0.006) with Priority List
    and monitored-list status × the periods; +0.069 (p 0.05) with state×year FE as well;
    +0.088 (p 0.03) without the listed municipalities. Incoming cases +0.086 to +0.088
    (p ≤ 0.024).
  - *Gold PLG requests* lose the effect (+0.03, p ≥ 0.25).
  - *Forest loss × post-2019* falls from +0.044 to +0.023 with the controls and to
    −0.008 without the listed municipalities: the clearing response sits in the listed
    municipalities.
- **Through 2025.** SIVEP (preliminary in 2025), IBAMA, PLG requests and the gold price are
  appended to the panel, which stops in 2024 with land cover.
  - *Fines:* per SD of presence, relative to 2018, −0.14 (2020), +0.12 (2023), then
    −0.005 (2024) and +0.02 (2025). The recovery lasts one year.
  - *Cases:* peak +0.133 (2022), +0.062 (2024), +0.068 (2025). Incoming cases fall from
    +0.112 (2022) to +0.047 (2024–25); local cases stay at +0.05 to +0.08.
  - *Placebo:* non-garimpo malaria falls from 2023 (−0.147 in 2025).
  - *Pooled:* post-2019 +0.098 (p 0.028, bootstrap 0.023); +0.071 (p 0.075) with
    state×year FE and +0.074 (p 0.079) without Roraima. Post-2023 −0.024 (p 0.32); the
    placebo −0.104 (p 0.002).
  - *Top presence quintile:* garimpo cases 2,789 (2018), 12,458 (2021), 8,946 (2025);
    incoming cases peak at 4,864 (2022) and fall to 2,313 (2025).
- **Dose.**
  - The fall in fines grows with presence: −0.09, −0.15, −0.26 and −0.56 in quintiles
    1–4 against quintile 0.
  - Cases respond in the top quintile only (+0.25, incoming +0.22). The bottom three
    quintiles have almost no garimpo.
  - The top quintile (154 municipalities, 40% with gold occurrences) goes from about
    2,350–2,800 garimpo cases a year in 2015–18 to 10,000–12,500 in 2020–24. Most are in
    Pará (2,000–2,300 to 6,700–9,400). Mato Grosso goes from 13–80 to 625–2,697 in
    2019–21.
- **The first stage's pre-trend.** Fines in high-presence municipalities were already
  falling in 2015–18.
  - With a presence trend the first stage shrinks to −0.07 (p 0.06).
  - The pre-trend is not only mean reversion from the presence window: with presence
    from 2005–2010, fines are +0.13 to +0.20 above 2018 in 2015–17.
- **Reading.**
  - The 2019 break in IGD municipalities is mostly the Roraima rush, which was building
    before 2019 and ended with the 2023 operation. Outside Roraima, IGD cases rise from
    2019 and keep rising.
  - Across the Legal Amazon, garimpo rose where the enforcement collapse removed the
    most deterrence: a 10% fall in fines goes with about 4.6% more garimpo cases, mostly
    incoming crews. The placebo does not move.
  - Fines in high-presence municipalities already drop from 2017 to 2018; cases rise
    from 2019, the first year of the new federal government, so signals may have mattered
    as much as the fines.
  - The recovery of fines after 2023 lasts one year in high-presence municipalities and
    has not brought cases down significantly by 2025. The placebo falls after 2023, so
    the post-2023 term is not clean.
  - The Priority List does not explain the response; it explains the clearing response.
  - Presence is not random: IBAMA was present on the deforestation frontier and where
    garimpo is. The design rests on parallel trends in 2015–18, which hold for cases,
    requests and the placebo.
    - The case response survives frontier × period controls, current clearing and a
      presence trend.
    - It is weakest with state×year FE (+0.06, p 0.09), and is carried by the top
      presence quintile, mostly Pará and Mato Grosso.
    - The fines' own decline starts before 2019, so the timing of the case response
      (2019) points to the change in federal signals as much as to the fines.

### E13. Night lights as a garimpo activity measure

*Code: `src/river_pollution_brazil/analysis/garimpo/nightlights.py`, `output/notebooks/garimpo/05_nightlights.ipynb`;
tables in `output/analysis/garimpo/nightlights/`.*

- **Question.** C11 stops in 2019 and SIVEP counts infections. Do VIIRS night lights
  show where garimpo is worked in a given year?
- **Data.** `nightlights` holds EOG's annual VNL composites, masked average radiance:
  v2.1 for 2012–2021, and v2.2 from 2022 (2022 adds NOAA-20). Radiance and lit pixels
  are measured per municipality and year in four zones:
  - the whole municipality;
  - within 5 km of SGB gold occurrences;
  - inside barred areas in force by 2012;
  - both.
- **Barred areas near gold are dark.**
  - In the Legal Amazon, 110–180 of 103,000 pixels near gold inside barred areas are lit
    in a year (0.11–0.17%). Near gold generally, 2.9–5.0% of pixels are lit.
  - Roraima's IGD municipalities have 36,911 such pixels, and none is lit in any year,
    including the rush (11,785 garimpo cases in 2022).
- **Shocks to the composites.** The composites jump most in dim municipalities:
  - 2023, the first NPP-only v2.2 year, raises log radiance 0.27 in the dimmest fifth and
    0.13 in the brightest;
  - lit pixels rise 0.28 in the dimmest fifth in 2021 and fall 0.12 there in 2022.

  Garimpo municipalities are dim, so the light specs add brightness class × year FE: the
  quintile of radiance per pixel in 2012–2014.
- **Measurement check** (183 municipalities with pixels near gold; municipality FE, with
  year or brightness × year FE):
  - *Garimpo cases:* light near gold moves 0.01–0.04 per log point of cases (p
    0.33–0.79). It moves about as much with non-garimpo malaria.
  - *C11 garimpo area (2012–2019):* light near gold moves +0.10 per pp (p 0.07), and
    whole-municipality radiance +0.13 to +0.15 (p 0.001). Cleared land and towns both
    accumulate, so this is a shared trend as much as activity.
- **Dates** (E12's designs on light):
  - *IGD elsewhere:* light near gold falls from 2020 (−0.30 by 2024 with brightness FE),
    while cases rise.
  - *Roraima's IGD:* light does not rise with the rush.
  - *IGD × post-2023, near gold:* −0.22 (p 0.024) with year FE, −0.14 (p 0.21) with
    brightness × year FE.
  - *Presence × post-2019:* +0.02 near gold (p 0.6). Every light outcome is within
    ±0.07.
- **Reading.**
  - The annual masked composites do not see garimpo. Dredges and camps inside protected
    areas fall below the background mask, and light near gold follows towns rather than
    crews.
  - The nulls on the dates are therefore uninformative.
  - What remains to try:
    - monthly composites, or the unmasked annual layers, which keep dim and short-lived
      lights;
    - light at C11 garimpo polygons rather than at gold occurrences;
    - the C11 active-phase share, to 2019.

### E14. Raids and displacement

*Code: `src/river_pollution_brazil/analysis/garimpo/raids.py`, `output/notebooks/garimpo/06_raids.ipynb`; tables
in `output/analysis/garimpo/raids/`. Monthly cases: `malaria_adm2_monthly.parquet`.*

- **Question.** Do IBAMA's garimpo raids reduce garimpo where they happen, and does it
  move next door (lead 3's displacement ratio)?
- **Design.**
  - *Raids:* garimpo destruction and seizure terms (`enforcement`).
  - *Cases:* SIVEP garimpo cases by infection municipality and notification month, to
    April 2026 (2025 onward from the preliminary release).
  - *Episode:* a municipality's first raid month after 12 months without one, from 2019
    to April 2025. There are 129 episodes in 89 municipalities: 53 large (3+ terms),
    and 51 malaria-visible (12+ garimpo cases in the year before).
  - *Stacked event study* over months −12 to +12, for the raided municipality and for
    its unraided bordering municipalities.
    - Controls: sample municipalities neither raided in the window nor bordering.
    - Episode × municipality and episode × month FE; clustered by municipality.
- **Raids follow malaria.**
  - In the year before a visible raid, garimpo cases rise by 0.36 log points into the
    raid month. Non-garimpo malaria rises by 0.30.
  - Both stay near that level after the raid. Raids are timed to local malaria peaks,
    so the plain event study cannot isolate a raid effect.
- **Repeated raids.** The 2,073 raid terms of 2024–25 give only 26 episodes, because
  IBAMA raids the same municipalities month after month. Sustained campaigns fall
  outside this design.
- **Against other malaria** (triple difference; before the raid −0.06 to +0.02):
  - *At the raid:* −0.04 (p 0.39) for all raids, −0.05 (p 0.56) for large ones and
    −0.03 (p 0.65) for visible ones. The 95% intervals reach about −0.12 (all) and −0.17
    (visible).
  - *Bordering municipalities:* −0.07 to +0.01 (p ≥ 0.18). No raid sample shows a gain
    next door. Cases in levels rise at the raid (+4 to +11 per month, p ≥ 0.11), so the
    displacement ratio is not defined.
- **Next door, by garimpo before the raid** (deterrence where crews expect the next raid,
  displacement elsewhere; treated neighbours and controls split alike):
  - *With garimpo in the 12 months before* (92 episodes, 200 neighbours): −0.02 to +0.03
    (p ≥ 0.37); against other malaria −0.08 to −0.01 (p ≥ 0.21). No deterrence.
  - *Without garimpo* (96 episodes, 192 neighbours): garimpo cases appear, +0.03 (all,
    p 0.07) to +0.07 (visible, p 0.014; +0.16 cases a month). Other malaria rises as
    much (+0.08 to +0.15, p 0.08–0.43), so crews arriving cannot be told from malaria
    spreading from the raided hotspot. Both groups have no cases before by
    construction, so the pre-raid months do not test parallel trends.
- **Reading.**
  - Within a year, a single raid does not measurably reduce garimpo malaria where it
    happens, crews do not show up in bordering municipalities, and neighbours with
    garimpo are not deterred.
  - Displacement may go farther than the next municipality, or out of the region. A raid
    may stop operations without stopping infection among those who stay, or SIVEP may
    be too coarse for one raid.
  - Together with E12, the evidence so far is that the level of deterrence matters (the
    2019 collapse) more than any single raid. The sustained campaigns of 2023–25 need a
    design on raid intensity.

### E15. Who responds to what: local and incoming workers

*Code: `src/river_pollution_brazil/analysis/garimpo/groups.py`, `output/notebooks/garimpo/07_groups.ipynb`;
tables in `output/analysis/garimpo/groups/`.*

- **Question.** Lead 2's prediction 5: do outside crews respond to the returns to a site
  (the gold price, enforcement) and local residents to the erosion of their traditional
  economy (drought, mining upstream)?
- **Design.**
  - *Sample:* the 437 Legal Amazon municipalities with a garimpo case in 2004–2024.
  - *Outcomes:* log(1 + local) and log(1 + incoming) garimpo cases by infection
    municipality, and their difference. Both groups are infected in the same place, so a
    shock to transmission that scales both alike drops out of the difference.
    Non-garimpo malaria is the comparison.
  - *Residents' shocks:*
    - drought: the precipitation deficit of the municipality's own catchment
      (ERA5-Land), standardised within the municipality, this year and last;
    - upstream garimpo: the C11 garimpo share within 200 km or 50 km upstream, with the
      municipality's own share as a control, 2004–2019.
  - *Crews' shocks:* the gold price × never-exploited deposits (E10), and enforcement
    presence × post-2019 (E12).
  - Municipality and year FE, unweighted, Otto-3 clusters and the wild-cluster bootstrap.
- **Drought.** The share of garimpo municipalities more than 1 SD dry is 62% in 2015,
  64% in 2023 and 60% in 2024.
  - *This year:* local and incoming cases both rise about 0.03 per SD (p 0.05–0.09), as
    does other malaria. That is transmission, and the difference is zero.
  - *Last year:* incoming cases rise more than local ones (difference −0.019, p 0.02;
    −0.020 without Roraima), the opposite of the prediction.
  - With state × year FE every drought term vanishes (p ≥ 0.2).
- **Upstream garimpo.** No response in either group (−0.25 to −0.34 per pp at 200 km,
  p ≥ 0.27). Its within-municipality SD is only 0.048 pp, so the test has little power.
- **Gold price × deposits.**
  - Local minus incoming is −0.20 per log point (p 0.02); −0.12 without Roraima (p 0.04);
    −0.20 in 2004–2018 (p 0.047).
  - Before 2019 it comes from local cases falling (−0.20, ns), not incoming cases
    rising (0.00). The price in reais moves almost like a trend, so this is a shift in
    who mines in deposit municipalities that cannot be told from a deposit-specific
    trend.
- **Enforcement presence × post-2019.** Incoming +0.098 (p 0.017), local +0.080 (p 0.10);
  the difference is not significant.
- **Reading.**
  - There is no sign that residents turn to mining after drought or upstream mining.
    The shocks either move both groups alike or favour incoming workers.
  - The crew side is consistent with the model (incoming workers gain where the gold
    is, and respond to the enforcement collapse), but neither result separates crews
    from residents cleanly.
  - Annual precipitation may be the wrong measure of a livelihood shock: fishing
    depends on the flood pulse and river level, not annual rainfall. Fishing dependence
    (registered fishers, seguro-defeso) is the missing piece of the residents' test.

### E16. Demarcation and garimpo inside Indigenous lands

*Code: `src/river_pollution_brazil/analysis/garimpo/demarcation.py`, `output/notebooks/garimpo/08_demarcation.ipynb`;
tables in `output/analysis/garimpo/demarcation/`. Overlaps:
`protected_areas_trenches.parquet`.*

- **Question.** Lead 4: does pending protection attract garimpo into Indigenous lands,
  and does completing demarcation push it out?
- **Measure.** C11 garimpo (gold, unknown substance, other) inside each land, from the
  river trenches. Each trench's pixels count in proportion to the share of its drainage
  polygon inside the land.
  - Kayapó's 2020 area (11,582 ha) matches MapBiomas's published figure (about
    11,500 ha).
  - Lands: 407 Indigenous lands with their centroid in the Legal Amazon; 25 have an SGB
    gold occurrence inside.
- **Where garimpo is.**
  - Inside lands: 2,191 ha (1985), 9,180 (2000), 9,879 (2010), 17,974 (2019), 41,503
    (2025).
  - Kayapó 9,217 ha, Munduruku 3,538 and Yanomami 2,041 in 2019: 82% of the total. They
    reach 18,440, 8,741 and 5,240 ha in 2025, and Sararé 3,489.
  - By current stage: 18 of 331 regularised lands have garimpo in 2019, holding 98% of
    it; 3 of 27 declared lands hold 258 ha (mostly Sawré Muybu); lands delimited, under
    study or awaiting homologation or registry hold almost none.
- **Design.** Stacked event studies around each land's declaration and homologation year
  (event years 1990–2012, years −5 to +7, 1985–2019). The comparison is lands without
  the event in the window. Episode × land and episode × year FE; clustered by land.
  - Declarations: 20 cohorts, 185 lands. Homologations: 21 cohorts, 263 lands.
- **Results.**
  - *All lands:* the garimpo share, any garimpo and log hectares stay flat. Pooled
    effects are −0.011 to +0.022 (p ≥ 0.12).
  - *Lands with gold inside* (12–17 treated lands): after homologation, log hectares are
    −0.10 to −0.19 below the year before (pooled −0.21, p 0.21). Before declaration,
    garimpo rises into the event.
- **Reading.**
  - Garimpo inside Indigenous lands is not drawn to pending lands, and completing
    demarcation does not visibly push it out.
  - It concentrates in large, long-regularised lands with gold and river access, and
    surges after 2019 with the enforcement collapse (E12). That is protection without
    control.
  - The stage events fall mostly in 1991–2004, when garimpo inside lands was small, so
    the test has little power for the lands that matter. The recent declarations (2016,
    2024–25) need C11 after its 2020 step.

### E17. Raid intensity

*Code: `src/river_pollution_brazil/analysis/garimpo/intensity.py`, `output/notebooks/garimpo/09_raid_intensity.ipynb`;
tables in `output/analysis/garimpo/raid_intensity/`.*

- **Question.** E14's episodes need 12 raid-free months, so the campaigns of 2023–25, which
  raid the same municipalities month after month, give few of them. Does raiding lower
  garimpo malaria when its intensity is the treatment?
- **Design.**
  - *Panel:* E14's 267 sample municipalities (95 Otto-3 basins) by month, January 2019 to
    January 2026 (three months before SIVEP's last).
  - *Treatment:* log(1 + garimpo destruction and seizure terms) over windows relative to
    the month: the next three months (lead), the month, and lags 1–3, 4–6 and 7–12. For
    the municipality, its bordering municipalities, and the other municipalities whose
    centroid is within 150 km (a median of 14).
  - *Specification:* municipality × calendar-month and state × month FE, Otto-3
    clusters. The year sum adds the month and lag coefficients. A pooled spec (lead and
    the past 12 months) gets the wild-cluster bootstrap.
  - *Checks:* without Roraima; from 2023; municipality and month FE.
- **Raids.** Raided municipality-months rise from 28 (2019) to 125–134 a year in 2023–25.
  The 98 raided municipalities have a median of 3 raided months, the top tenth 17 or more.
- **Raids are targeted.** Garimpo cases at the raided municipality rise before and with
  raids: lead +0.073 (p 0.015; pooled +0.085, bootstrap p 0.049), month +0.068. Other
  malaria rises too (year sum +0.19, p 0.024).
- **Estimates** (against other malaria, unless stated):
  - *At the raid:* year sum −0.04 (p 0.71); pooled past year −0.051 (p 0.29, bootstrap
    0.36).
  - *Next door:* garimpo cases do not move (year sum −0.03, p 0.56). The year sum against
    other malaria is −0.105 (p 0.015), from other malaria rising next to raids.
  - *Within 150 km:* garimpo −0.05 (p 0.60); against other malaria pooled −0.040
    (p 0.077, bootstrap 0.088), but the ring's garimpo cases do not fall and the term is
    −0.03 (p 0.19) without Roraima.
  - *From 2023:* own past +0.019 (p 0.62), year sum +0.135 (p 0.28); border and ring
    within ±0.03.
- **Reading.**
  - Raiding, single or sustained, does not show in SIVEP's garimpo cases at the site,
    next door or within 150 km. The campaigns of 2023–25 do not change that.
  - Raids go where garimpo malaria is rising, so the estimates are against a targeted
    comparison; the lead and the triple difference do not reveal a fall after it.
  - With E12, the evidence is that the general level of deterrence moved garimpo after
    2019, not the raids themselves. Crews may move farther than 150 km or across
    borders, return after raids, or keep infections up while operations stop.

## Data inventory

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

### Sources and access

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
    - Formats are in `src/river_pollution_brazil/data/output_file_formats.md`.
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
- **Night lights (VIIRS), tested ([E13](#e13-night-lights-as-a-garimpo-activity-measure)).** A
  possible activity measure: mined area says where garimpo is; light says whether it is
  worked in a given year. The price and
  policy designs need exactly that year-to-year activity ([E10](#e10-garimpo-supply-and-the-gold-price)).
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

## Other leads considered

Ranked below leads 1–4, mainly because they are crowded or do not use the project's
river and malaria data:

5. **Bolsonaro and Lula election shocks.** Best used as shocks within leads 1–3 rather
   than on their own: the variation is over time only, and the topic is heavily studied
   for deforestation.
6. **Rural credit rule (Resolution 3,545) and substitution into mining.** An open question
   with a known design, but a likely precise null given that gold prices dominate. Useful
   as a test of the residents' side within lead 2.
7. **Random federal corruption audits.** A clean randomization, but an unclear link to
   garimpo, since mining permits are federal. A quick side test.
8. **The CAR registry, land titling and pasture as a possession claim.** Important and
   data-rich, but crowded, and the health arm found no pasture effect.
9. **Fragmenting clearings below satellite detection thresholds.** Already documented by
   a recent study of the priority-municipality blacklist.
10. **Supply-chain rules pushing activity into mining.** Weak priors (cattle returns are
    far below soy) and no data yet. The 2026 soy-moratorium collapse becomes testable
    once MapBiomas covers 2026–27.

## Caveats

- **Unverified sources.** Several sources behind the original brainstorm are from
  2025–26 and still need checking before the paper relies on them: the blacklisting
  fragmentation study, the 2026 reviews, and the Greenpeace and Grist permit figures.
- **Policy dates.** The 2013 law was approved on 19 July 2013 (Pereira & Pucci, §2.3).
  The 2023 dates in lead 1 come from secondary legal sources: injunction early April
  2023, plenary 2 May 2023, invoice 3 July (or 1 August) 2023. Check them against the
  STF case record and the Diário Oficial before citing.
- **Literature search.** It covered forward and backward citations (OpenAlex, Semantic
  Scholar, Google Scholar), thesis repositories, RePEc author lists and an author
  re-screen, without broad keyword queries. Citation channels missed several close papers
  that were found only on re-screening, so a paper with a new title or outside these
  networks could still be missing. Malaria importation by miners was not part of the
  search.
- **Dredges.** River-dredge mining is largely invisible to land-cover data, so any design
  based on MapBiomas undercounts it. A UnB geography thesis develops satellite detection
  of dredges (D. H. C. Pereira 2023, repositorio.unb.br/handle/10482/48214; unread).
