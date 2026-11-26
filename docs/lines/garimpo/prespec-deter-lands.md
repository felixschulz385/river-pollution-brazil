---
type: prespec
state: confirmed
updated: 2026-11-26
line: garimpo
step: 7
summary: "Step 7, lead 4: E19's presence design with DETER-B mining alerts inside Indigenous lands as a second outcome, which runs past C11's 2020 step"
---

# Lead 4: enforcement presence and DETER-B mining alerts inside Indigenous lands (Pre-Specification)

**Status.** Confirmed 2026-11-26. Nothing has run. The land-year alert table has not been built, and no
alert has been joined to presence. E19's C11 result (no response in 2019, one post year) is the only
land-level outcome seen.

**Outcome in one line:** (filled in when recorded)

## 0. Decisions for the author

1. **Role of DETER-B.** C11 is a stock of mined area with a reclassification step in 2020; DETER-B
   flags new mining as it appears, from August 2016. **Decided 2026-11-26:** DETER-B sits beside
   C11. E19's 2015-2019 C11 result stays as recorded; this step adds a second outcome with its own
   rules.
2. **Period and post terms.** Recommended: 2017-2025 (the first full alert year to the last), base
   2018; primary post term presence × 1[2019 ≤ t ≤ 2022] (the Bolsonaro-era collapse), with
   presence × 1[2023 ≤ t ≤ 2025] reported beside it as the reversal (the 2023 crackdown). Year
   fixed effects absorb the national level. **Decided 2026-11-26:** accepted as recommended.
3. **Outcome.** Recommended: log(1 + alert hectares) in the land and year; any alert and the alert
   share of the land (pp) as checks. **Decided 2026-11-26:** accepted as recommended.
4. **Sample and inference.** Recommended: as E19: all 407 lands, randomization p (presence
   permuted across lands within state) as the primary p-value, next to the Otto-3 basin SE and the
   restricted wild-cluster bootstrap. **Decided 2026-11-26:** accepted as recommended.

## 1. Questions

| Block | Question |
|---|---|
| A | Did DETER-B mining alerts inside lands rise more where IBAMA had been present, in 2019-2022? |
| B | Did they fall back more there in 2023-2025 (the reversal)? |
| C | Is the response a pre-trend, or a dose-response (top presence against the rest)? |

## 2. Data

- DETER-B alerts, class `MINERACAO`, from the TerraBrasilis shapefile in
  `data/cloud_cover/raw/deter-amz-*.zip` ([`docs/data/cloud_cover/`](../../data/cloud_cover/README.md)).
  The pipeline keeps municipal totals only; `analysis/garimpo/deter_lands.py` overlays the polygons on
  the lands and sums the area inside each land by image year.
- Lands, presence, the gold-inside × price control and clusters: E19's land frame
  (`land_enforcement.land_frame`).

## 3. Specification

- **A (first stage).** As E19, extended to 2017-2025: land-weighted log(1 + fines) on presence × the
  post terms, land and year FE.
- **B (outcome).** log(1 + alert ha)ₗₜ on presence_l × 1[2019-22] and presence_l × 1[2023-25], land
  and year FE, gold-inside × log gold price, 2017-2025. The event study uses presence × year
  dummies, base 2018, so the pre-period is 2017 alone.
- **C.** Presence quintile × post terms; presence × linear trend as a check.
- **Clusters and inference.** As E19.

## 4. ◇ Rules

- **◇ G1, construction (loads no outcome).** Every land in the sample is in the alert table's key
  (zero-filled), alert area is non-negative, no land has more alert area in a year than its own area,
  and the number of lands with any alert is reported. If a check fails, fix the build; the specs
  do not change.
- **◇ A1, first stage.** As E19: "fines fell more where IBAMA had been present" is claimed only if
  presence × 2019-22 is negative with bootstrap p < 0.05.
- **◇ A2, pre-trend.** The alert response is read as a response only if presence × 2017 (base 2018)
  is insignificant (cluster-robust p > 0.10). With one pre-year this is a weak test and is reported
  as such.
- **◇ A3, alerts inside lands.** "Mining alerts inside lands rose with the enforcement collapse" is
  claimed only if presence × 2019-22 is positive, the randomization p < 0.05, the bootstrap
  p < 0.10 and the cluster-SE p < 0.10, and A1 and A2 hold. Otherwise it is labelled "not
  detectable at the land level", never "no effect".
- **◇ A4, reversal.** "Alerts fell back where presence was higher" is claimed only if
  presence × 2023-25 is negative relative to presence × 2019-22 (joint test p < 0.10) and A3
  holds.
- **◇ A5, robustness (stands if the A3 signs agree, otherwise "not robust").** Centroid
  municipality's presence; presence from non-mining fines; state × year FE; lands with gold
  occurrences only; without Kayapó, Munduruku and Yanomami.
- **◇ A6, C11 comparison.** Reported, not a rule: the sign of E19's C11 coefficient against A3's.

## 5. Outcomes

Nothing has run.

## Change log

- **2026-11-26, draft.** Rules written before the alert table was built or joined to presence.
  All four decisions taken by the author; state set to confirmed.
