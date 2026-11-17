---
type: prespec
state: recorded
updated: 2026-11-16
line: garimpo
step: 1
note: "written after results"
summary: "Lead 1: laundering rules and the gold price. Garimpo follows neither the price nor the 2013 and 2023 rules; permits move by year only"
---

# Lead 1: laundering policy, the gold price and garimpo supply (Pre-Specification)

**Status.** Recorded, **written after results**. This lead was set out in the research design
while its evidence came in, so no rule was fixed before an outcome was loaded: every block is
descriptive. Its outcomes are recorded in [`results.md`](results.md) (E10, E11).

**Question.** Does making illegal gold easier or harder to sell change how much garimpo
happens, where, and who does it?

**Evidence so far** ([E10](results.md#e10-garimpo-supply-and-the-gold-price), [E11](results.md#e11-garimpo-and-the-laundering-rules)).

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
  ([E12](results.md#e12-the-2019-20-shift-roraima-and-the-enforcement-collapse)). Whether output
  responded to the 2023 suspension needs an activity measure after 2019, which is
  missing ([E13](results.md#e13-night-lights-as-a-garimpo-activity-measure)).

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
onsets ([E3](results.md#e3-the-c11-mining-substances-layer)):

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
    Occurrences recorded at garimpos or mines are not predetermined ([E6](results.md#e6-sgb-gold-geology)).
- **By group.** The same equation on local and on incoming cases gives the model's
  prediction 5.
- **Ghost permits as heterogeneity.** Permit area that declares gold sales but shows
  little mining footprint before 2013 is a mechanism test.
  - The Monitor da Mineração's MEND flag (mining expected but not detected) is a
    ready-made version: 769 of 15,461 gold garimpo processes in the snapshot.
  - It is cross-sectional, so it defines groups only. ANM grant dates supply the timing.
  - CFEM royalties cannot measure declared sales by permit ([E7](results.md#e7-cfem-royalties-by-permit)).
- **Inference.** Otto-3 clusters with the wild-cluster bootstrap. For the price term,
  add the price-exposure SEs of Moreno-Louzada, Figueira & Picchetti (2025) and
  randomization over random-walk price paths (`src/river_pollution_brazil/analysis/core/inference.py`).
  - The price-exposure SE treats yearly prices as independent and comes out close to
    clustering by year.
  - With a persistent price, that understates the uncertainty, and the random-walk
    randomization is the binding check ([E9](results.md#e9-moreno-louzadas-design)).
  - With few exposed municipalities in few basins and an outcome that is zero
    elsewhere, the restricted wild-cluster bootstrap over-rejects. For C11 shares it
    gives p ≈ 0.005 whatever the sign of the coefficient ([E10](results.md#e10-garimpo-supply-and-the-gold-price)).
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
  to read as real activity ([E3](results.md#e3-the-c11-mining-substances-layer)).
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

## Outcomes

See E10, E11 in [`results.md`](results.md), and the evidence so far above.

## Change log

- **2026-11-17, recorded.** Carried over from the garimpo research-design note, where it was
  written after the results; no rule was fixed in advance.
