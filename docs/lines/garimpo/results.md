---
type: results
state: current
updated: 2026-11-25
line: garimpo
summary: "Garimpo is measured only by SIVEP after 2019; it follows neither the gold price nor the laundering rules; the 2019 enforcement collapse raised it where IBAMA had been present; raids and demarcation stages show no effect"
---

# Garimpo: Results

**This page is the record.** It collects the evidence behind each lead, E1–E19, with the
location of its code, and adds no estimate of its own. The leads' pre-specs were written while
this evidence came in, so every result here is descriptive, not confirmatory. The story told
from it is in [`outline.md`](outline.md), updated in the same commit as this page.

## Summary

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
- **Clouds do not identify an enforcement effect** ([E18](#e18-the-cloud-cover-instrument-for-enforcement)): DETER cloud share does not predict IBAMA fines in 2006–2016 (F 0.002); it lowers malaria, other malaria more than garimpo.
- **Enforcement presence does not move garimpo inside Indigenous lands in 2019** ([E19](#e19-enforcement-presence-and-garimpo-inside-indigenous-lands)): fines fell more in lands where IBAMA had been present, but garimpo hectares inside lands show no response to presence (+0.0003 per SD, SE 0.004), with little room to detect one.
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

## 1. Question and design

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

The leads are set out in their pre-specs ([laundering policy and the gold
price](prespec-laundering-price.md), [the two-group model](prespec-two-group-model.md),
[enforcement displacement](prespec-enforcement-displacement.md),
[demarcation](prespec-demarcation.md)); where each stands is in the [charter](README.md).

## 2. Results, step by step

Each entry gives the question, the result and where its code lives. "HPC scratch" means
the code exists only outside the repo.

### E1. Pollution arm and mercury data

*Code: `src/river_pollution_brazil/analysis/pollution/model.py`, `notebooks/pollution/` (memo).*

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

*Code: `src/river_pollution_brazil/analysis/health/model.py`, `notebooks/health/02_analysis.ipynb`; the gold
and 2020 diagnostics in `src/river_pollution_brazil/analysis/health/garimpo_gold.py` and
`notebooks/health/03_garimpo_gold.ipynb`.*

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
checks in `notebooks/garimpo/01_measurement.ipynb`.*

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

*Code: `src/river_pollution_brazil/analysis/health/garimpo_gold.py`, `notebooks/health/03_garimpo_gold.ipynb`;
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
`notebooks/garimpo/01_measurement.ipynb`, tables in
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
`notebooks/garimpo/01_measurement.ipynb`.*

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

*Code: `src/river_pollution_brazil/analysis/health/moreno_louzada.py`, `notebooks/health/04_moreno_louzada.ipynb`;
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

*Code: `src/river_pollution_brazil/analysis/garimpo/supply.py`, `notebooks/garimpo/02_price_supply.ipynb`;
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

*Code: `src/river_pollution_brazil/analysis/garimpo/laundering.py`, `notebooks/garimpo/03_laundering.ipynb`;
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

*Code: `src/river_pollution_brazil/analysis/garimpo/shift.py`, `notebooks/garimpo/04_shift_2019.ipynb`;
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

*Code: `src/river_pollution_brazil/analysis/garimpo/nightlights.py`, `notebooks/garimpo/05_nightlights.ipynb`;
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

*Code: `src/river_pollution_brazil/analysis/garimpo/raids.py`, `notebooks/garimpo/06_raids.ipynb`; tables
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

*Code: `src/river_pollution_brazil/analysis/garimpo/groups.py`, `notebooks/garimpo/07_groups.ipynb`;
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

*Code: `src/river_pollution_brazil/analysis/garimpo/demarcation.py`, `notebooks/garimpo/08_demarcation.ipynb`;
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

*Code: `src/river_pollution_brazil/analysis/garimpo/intensity.py`, `notebooks/garimpo/09_raid_intensity.ipynb`;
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

### E18. The cloud-cover instrument for enforcement

*Code: `src/river_pollution_brazil/analysis/garimpo/cloud_instrument.py`, `notebooks/garimpo/10_cloud_instrument.ipynb`;
tables in `output/analysis/garimpo/cloud_instrument/`; rules in [`prespec-cloud-cover-instrument.md`](prespec-cloud-cover-instrument.md), fixed before the outcomes were loaded.*

- **Question.** Does the cloud-driven part of IBAMA enforcement move next year's garimpo
  malaria, against other malaria as the check for rain (Assunção, Gandour & Rocha 2023)?
- **Design.** Legal Amazon, 772 municipalities, 2006–2016 (8,492 rows, 143 Otto-3 basins).
  DETER's PRODES-year cloud share instruments log(1 + all IBAMA fines); outcomes dated t+1;
  municipality and state × year FE; `local_tp` in t and t+1; basin clusters with the
  wild-cluster bootstrap. Checks: calendar-year share, gold municipalities, municipality
  and year FE, Priority and monitored municipalities excluded.
- **First stage.** None: −0.006 (bootstrap p 0.97), F 0.002. The four checks give F of 0.8,
  0.5, 1.1 and 0.006, and the signs flip between them.
- **Reduced form.** Garimpo cases −0.151 (p 0.086); other malaria −0.678 (p 0.009). Clouds
  go with less malaria, other malaria more than garimpo. The checks keep both negative
  (municipality and year FE: −0.19 and −0.98, p 0.0002 and 0.0001).
- **Labels.** A1 weak, A2 no reduced-form effect, A3 not specific to garimpo, A4 not
  identified by clouds, A5 not robust.
- **Reading.**
  - Clouds do not move fines here, so the instrument does not identify an enforcement
    effect and the second stage is not reported. The reduced form on malaria is a
    rain or transmission channel, not enforcement.
  - Fines are not scarce (6,100–10,700 a year) and the cloud share varies, so this is not a
    data gap. The within-municipality correlation of fines and clouds is −0.02. One
    reading, untested: the authors' first stage is for deforestation fines, which
    satellite detection drives; all IBAMA fines include many types that clouds do not
    hide. The fine types and dates were not re-derived.
  - E12's 2019 collapse stays the only enforcement result for garimpo; this step adds no
    second one.

### E19. Enforcement presence and garimpo inside Indigenous lands

*Code: `src/river_pollution_brazil/analysis/garimpo/land_enforcement.py`, `notebooks/garimpo/11_land_enforcement.ipynb`;
tables in `output/analysis/garimpo/land_enforcement/`; rules in [`prespec-land-enforcement.md`](prespec-land-enforcement.md), fixed before presence was joined to any land-level outcome.*

- **Question.** Does E12's result hold inside Indigenous lands: more garimpo in 2019 where
  IBAMA had been present before the collapse?
- **Design.** 407 Legal Amazon Indigenous lands, 2015–2019 (74 Otto-3 basins of the centroid
  municipalities, 9 states). A land's presence is its municipalities' E12 presence weighted
  by area share, standardised over lands. Presence × 2019 against 2018 with land and year FE
  and gold-inside × gold price; outcome log(1 + garimpo hectares) from C11. Inference: basin
  clusters, wild-cluster bootstrap, and presence permuted across lands within state.
- **First stage.** Land-weighted log(1 + fines) falls −0.184 per SD of presence in 2019
  (basin p 0.009, bootstrap p 0.033, randomization p 0.001). The pre-trend is not rejected
  (joint p 0.128). Across presence quintiles the fall is −0.17, −0.62, −0.38 and −0.64.
- **Garimpo inside lands.** +0.0003 per SD (SE 0.004; bootstrap p 0.93, randomization p
  0.97). The pre-period is flat (joint p 0.227). The share of land (pp) gives −0.00005; any
  garimpo gives 0 with SE 0, so no land changes status in 2015–19 (inferred from the zero).
  - *Checks:* centroid presence −0.0009; non-mining presence +0.0003; state × year FE
    −0.004 (p 0.74); without Kayapó, Munduruku and Yanomami +0.0001 (p 0.97).
  - *Gold lands only* (25 lands, 19 basins): +0.037 (SE 0.043, bootstrap p 0.48), and the first
    stage disappears there (−0.022, p 0.85).
  - *Dose:* −0.012, −0.016, −0.006 and −0.009 across quintiles (SE about 0.015).
  - *Extension to 2024* (descriptive, not claimed because of the 2020 step): +0.010 (2020),
    +0.016, +0.012, +0.009 and +0.005 (2024), SE 0.007–0.013.
- **Labels.** A1 holds (fines fell more where IBAMA was present); A2 no pre-trend; A3
  not detectable at the land level; A4 not robust (the signs of near-zero estimates
  disagree, and A3 is not claimed); A5 no claim after 2019.
- **Reading.**
  - The enforcement collapse is visible in fines at the land level but not in garimpo inside
    lands. The estimate is tightly zero in average log hectares across all lands, but most lands
    have no garimpo, so this rules out little for the few that matter.
  - The test has one post year: C11 garimpo inside the large lands was already growing along a
    smooth trend, so a 2019 response is small against it. The post-2019 rise in the extension
    carries C11's 2020 step, which scales with garimpo area.
  - The municipal fines are a weak proxy for presence in a land: among gold lands the first stage
    is nil. Garimpo after 2019 inside lands needs SIVEP or DETER-B at the land level to be tested
    with more post-2019 years.

## 3. Limitations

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

## 4. Next steps

The charter's next step and the [work plan](notes/work-plan.md).

## 5. Reproduction

- Notebooks, in order: `notebooks/garimpo/01_measurement.ipynb` to `10_cloud_instrument.ipynb`,
  and `notebooks/health/03_garimpo_gold.ipynb` and `04_moreno_louzada.ipynb` for E2, E4 and E9,
  executed with `sbatch orchestration/scripts/execute_notebook.sh <notebook>`.
- Code: each entry above names its module under `src/river_pollution_brazil/analysis/`.
- Data: the ADM2 panel and the monthly and record-level tables listed in the
  [work plan](notes/work-plan.md); the sources are in the [data inventory](notes/data-inventory.md).
