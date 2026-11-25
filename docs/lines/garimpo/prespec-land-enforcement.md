---
type: prespec
state: recorded
updated: 2026-11-25
line: garimpo
step: 6
summary: "Step 6, lead 4: E12's enforcement-presence design at the land level, with C11 garimpo inside Indigenous lands as the outcome"
---

# Lead 4: enforcement presence and garimpo inside Indigenous lands (Pre-Specification)

**Status.** Recorded 2026-11-25. The rules were fixed before presence was joined to any land-level outcome. The outcomes are in [`results.md`](results.md#e19-enforcement-presence-and-garimpo-inside-indigenous-lands). The land-level garimpo outcome in this step has
not been loaded in any form that uses presence; E16 described garimpo inside lands by land and
year without it (concentration in Kayapó, Munduruku and Yanomami, the surge after 2019), and
that is all that has been seen. It builds on E12 (municipality level) and E16 (lands).

**Outcome in one line:** fines fell more where IBAMA had been present, but garimpo inside Indigenous lands shows no response to presence in 2019 (+0.0003 per SD, SE 0.004); not detectable at the land level.

## 0. Decisions for the author

1. **Land presence.** IBAMA fines are municipal; lands cross municipal lines (Kayapó, Munduruku).
   Recommended: the land's presence is the mean of its municipalities' E12 presence
   (log mean yearly fines 2010-2014, standardised over the Legal Amazon), weighted by each
   municipality's share of the land's area; the centroid municipality's presence is a check
   (◇ A4). Needs one land × municipality overlay. **Decided 2026-11-25:** accepted as recommended.
2. **Period.** C11 steps up in 2020, and the step scales with garimpo area, so it loads on high
   presence lands. Recommended: primary 2015-2019, presence × 2019 (one post year, base 2018);
   an extension to 2024 with year FE is reported but never claimed (◇ A5). **Decided 2026-11-25:** both, as recommended: 2015-2019 is the main specification, the 2024 extension is reported alongside it as descriptive.
3. **Outcome.** Recommended: log(1 + garimpo hectares) in the land (E16's measure); the
   garimpo share (pp) and any garimpo are checks. **Decided 2026-11-25:** accepted as recommended.
4. **Sample.** Recommended: all 407 Legal Amazon Indigenous lands with the C11 overlap; lands
   with an SGB gold occurrence inside (25) as a check. Selecting lands on observed garimpo would
   select on the outcome. **Decided 2026-11-25:** accepted as recommended.
5. **Inference.** Recommended: because garimpo sits in few lands, the primary p-value is the
   randomization p-value (presence permuted across lands within state), reported next to the
   Otto-3 cluster SE (clusters by the centroid municipality's basin) and the restricted
   wild-cluster bootstrap. **Decided 2026-11-25:** accepted as recommended.

## 1. Questions

| Block | Question |
|---|---|
| A | Did fines fall after 2019 more in lands where IBAMA had been present (E12's first stage at the land level)? |
| B | Did garimpo inside lands rise more where presence was higher, in 2019? |
| C | Is the land-level response a pre-trend or a dose-response (top presence against the rest)? |

## 2. Data

- Land-year panel from `demarcation.load_panel` (E16): 1985-2019 C11 garimpo inside each land,
  `area_id`, centroid municipality, gold occurrences inside. Years after 2019 need C11 after
  its 2020 step and are used only in the extension.
- Municipal presence and fines from the garimpo enforcement frame (`frame.enforcement_frame`),
  as in E12; `docs/data/enforcement/`.
- New: land × municipality area shares from `protected_areas` and the municipality
  boundaries.

## 3. Specification

- **A (first stage).** Land-weighted log(1 + fines) on presence × post-2019 (2015-2019
  window, base 2018 for the event study), land and year FE.
- **B (outcome).** log(1 + garimpo ha)ₗₜ on presence_l × 1[t = 2019], land and year FE,
  gold-inside × log gold price control (E12's price control at the land level), 2015-2019.
  The event study uses presence × year dummies, base 2018.
- **C.** Presence quintile × 2019 on the same outcome; presence × linear trend as a check.
- **Clusters and inference.** Otto level-3 basin of the centroid municipality, the restricted
  wild-cluster bootstrap, and randomization within state (999 draws) as in E12.

## 4. ◇ Rules

- **◇ G1, construction (loads no outcome).** Every land in the sample has at least one
  municipality in the overlay and its weights sum to 1 (±0.01); presence is non-missing; the
  number of lands, their basins and states are reported. If a check fails, fix the build; the
  specs do not change.
- **◇ A1, first stage.** "Fines fell more where IBAMA had been present" is claimed only if
  the presence × post-2019 coefficient is negative with bootstrap p < 0.05.
- **◇ A2, pre-trend.** The garimpo response is read as a response only if presence × 2015,
  2016, 2017 coefficients (base 2018) are jointly insignificant (p > 0.10, cluster-robust).
- **◇ A3, garimpo inside lands.** "Garimpo inside lands rose with the enforcement collapse" is
  claimed only if presence × 2019 on log hectares is positive, the randomization p < 0.05, the
  bootstrap p < 0.10 and the cluster-SE p < 0.10, and A1 and A2 hold. Otherwise it is
  labelled "not detectable at the land level" (low power: garimpo is in a few lands), never
  "no effect".
- **◇ A4, robustness (stands if the A3 signs agree, otherwise "not robust").** Centroid
  municipality's presence; presence from non-mining fines; state × year FE; lands with gold
  occurrences only; without Kayapó, Munduruku and Yanomami (the three that hold 82% of the
  area in 2019).
- **◇ A5, no claim after 2019.** The extension to 2024 with year FE is descriptive: C11's
  2020 step scales with garimpo area, so its post terms are not an enforcement result.

## 5. Outcomes

Labels under the rules, from `output/analysis/garimpo/land_enforcement/` (407 lands, 74 basins):

| Rule | Label | Basis |
|---|---|---|
| G1 | passed | 407 lands, 9 states, weights sum to 1, nothing missing |
| A1 | holds | first stage -0.184 (bootstrap p 0.033, randomization p 0.001) |
| A2 | no pre-trend | joint p 0.227 |
| A3 | not detectable at the land level | +0.0003, randomization p 0.97, bootstrap p 0.93, basin p 0.94 |
| A4 | not robust | signs of near-zero estimates disagree (A3 is not claimed) |
| A5 | no claim after 2019 | extension +0.005 to +0.016 in 2020-24, descriptive |


## Change log

- **2026-11-25, draft.** Rules written before presence was joined to any land-level outcome.
  All five decisions taken by the author; state set to confirmed.
- **2026-11-25, construction, before any outcome was loaded.** The estimator
  (`analysis/garimpo/land_enforcement.py`) fixed three readings the rules left open: land
  presence is standardised over the lands (coefficients are per SD of land presence); the
  weights are renormalised over municipalities in the enforcement frame (the lowest land has
  96% of its area in them); the big three in ◇ A4 are matched by exact name (Kayapó, Munduruku,
  Yanomami). ◇ G1 passed on the real inputs: 407 lands, 9 states, 74 centroid basins, weights
  sum to 1 for every land, no missing presence, fines or basin.
- **2026-11-25, construction, before any outcome was read.** The first run stopped at the
  pre-trend test (singular covariance matrix for one outcome) before producing any estimate. The
  joint Wald test now uses a pseudo-inverse with the covariance matrix's rank as degrees of
  freedom, and is NaN if the pre-period has no variation. ◇ A2 is unchanged.
