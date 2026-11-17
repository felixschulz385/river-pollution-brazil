---
type: literature
state: current
updated: 2026-11-16
line: garimpo
summary: "The two papers that sit directly on the question (Pereira & Pucci; Moreno-Louzada), what is taken from each, and the wider close work"
---

# Garimpo: Literature

The systematic search behind it (corpus, ranking and screening) is in
[`notes/literature-search/`](notes/literature-search/screening.md).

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
  close to clustering by year ([E9](results.md#e9-moreno-louzadas-design)).

**Moreno-Louzada and this project's health null.**

- *The comparable test* ([E9](results.md#e9-moreno-louzadas-design)): his design in this project's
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
  ([E4](results.md#e4-gate-upstream-garimpo-gold-share-and-health)).

**Further close work** (systematic search; [`notes/literature-search/screening.md`](notes/literature-search/screening.md)):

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
      cases ([E12](results.md#e12-the-2019-20-shift-roraima-and-the-enforcement-collapse)) is an
      elasticity of about −0.46, close to theirs for clearing. Ours is a ratio of
      responses to one break, not an IV estimate.
    - **A second design for lead 3** that does not rest on the 2019 date: cloud cover
      instruments fines, with next year's garimpo cases as the outcome. Two problems
      are specific to garimpo:
      - rain and cloud also drive malaria transmission, so the outcome has to net it
        out (garimpo against other malaria, or local minus incoming as in
        [E15](results.md#e15-who-responds-to-what-local-and-incoming-workers));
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
