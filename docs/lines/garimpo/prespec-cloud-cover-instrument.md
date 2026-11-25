---
type: prespec
state: recorded
updated: 2026-11-25
line: garimpo
step: 5
summary: "Step 5, lead 3: DETER cloud cover instruments IBAMA fines in 2006-2016, with next year's garimpo malaria against other malaria as the outcome"
---

# Lead 3: the cloud-cover instrument (Pre-Specification)

**Status.** Recorded 2026-11-25. The rules were fixed before any outcome (SIVEP garimpo or
other malaria) was loaded for this step; steps 1-4 were written after their results, this one
was not. The outcomes are in [`results.md`](results.md#e18-the-cloud-cover-instrument-for-enforcement).
It builds on [`prespec-enforcement-displacement.md`](prespec-enforcement-displacement.md),
which describes the idea in prose without rules.

**Outcome in one line:** clouds do not move IBAMA fines (F 0.002), so enforcement is not identified; clouds do move malaria, other malaria more than garimpo, so the reduced form is not about garimpo.

## 0. Decisions for the author

1. **Design.** Municipality-year panel of the Legal Amazon, t = 2006-2016. Instrument: the
   municipality's mean DETER cloud share over the PRODES year (`deter_cloud_share_prodes`).
   Endogenous variable: log(1 + all IBAMA fines in year t). Outcomes: log(1 + garimpo
   malaria cases in t+1) and log(1 + other malaria cases in t+1). Fixed effects: municipality
   and state × year. Clustering by Otto level-3 basin with the restricted wild-cluster
   bootstrap. First-stage F reported. **Decided 2026-11-25** (the author accepted this
   specification).
2. **Timing of the fines.** Fines are counted by calendar year and the PRODES-year cloud
   share ends in July of t, so the two windows overlap by seven months. Recommended: keep it
   (the authors' own yearly instrument); the calendar-year cloud share is a check (◇ A5).
   **Decided 2026-11-25:** accepted as recommended.
3. **Sample.** Recommended: all 772 Legal Amazon municipalities as the primary sample, with
   municipalities with any SGB gold occurrence as a check (◇ A5). Selecting on observed
   garimpo cases (as E15's 437 do) would select on the outcome. **Decided 2026-11-25:** accepted as
   recommended.
4. **Weak first stage.** Recommended: if F < 10, report the Anderson-Rubin test and the
   reduced form only (◇ A1, A4). **Decided 2026-11-25:** accepted as recommended.
5. **Climate control.** Recommended: municipality-year precipitation from `climate` in every
   spec, since rain moves both clouds and malaria transmission. **Decided 2026-11-25:** accepted as
   recommended, with the panel's own-municipality annual precipitation `local_tp` in years t and
   t+1 (the outcome is dated t+1); upstream precipitation is not used.

## 1. Questions

| Block | Question |
|---|---|
| A | Do clouds lower IBAMA fines, as in Assunção, Gandour & Rocha (2023)? |
| B | Does the cloud-driven part of enforcement move next year's garimpo malaria? |
| C | Is that effect specific to garimpo, or does it show up in other malaria too (rain)? |

It gives an enforcement effect that does not rest on the 2019 date, which E12 uses.

## 2. Data

- `adm2_panel` (`data/assembly/adm2_panel.parquet`): `deter_cloud_share_prodes`,
  `deter_cloud_share` (calendar year), `ibama_fines_all`, `inf_garimpo`, `inf_cases`
  (other malaria = `inf_cases - inf_garimpo`), the Legal Amazon flag, state and
  `otto_basin_l3`, the priority-list flags.
- [`docs/data/cloud_cover/`](../../data/cloud_cover/README.md): 13 months without a mask
  (most of the 2005-07 wet seasons) count as fully clouded, as INPE advises.
- [`docs/data/enforcement/`](../../data/enforcement/README.md): fines from 1996. Garimpo
  fines are 25 in 2019, so almost all fines in 2006-2016 are other IBAMA fines; the
  estimand is the effect of general enforcement intensity on garimpo, not of garimpo
  fines.
- [`docs/data/malaria/`](../../data/malaria/README.md): SIVEP infection-site counts. Garimpo
  cases are rare in most municipalities; see the coding breaks in the garimpo record's E5.
- After 2016 DETER's cloud masks are not in the pipeline, so this step stops at t = 2016
  (outcomes to 2017). The extension is not part of this step.

## 3. Specification

- **First stage (A).** log(1 + `ibama_fines_all`)ₘₜ on `deter_cloud_share_prodes`ₘₜ,
  `local_tp` in t and t+1, municipality FE and state × year FE.
- **Reduced form (B, C).** log(1 + `inf_garimpo`)ₘ,ₜ₊₁ and log(1 + other malaria)ₘ,ₜ₊₁ on the
  same right-hand side.
- **Second stage (B, C).** The same outcomes on the instrumented log fines, by 2SLS.
- **Sample.** Legal Amazon municipalities, t = 2006-2016 (the PRODES-year share is missing
  in 2005).
- **Inference.** Clusters by Otto level-3 basin; the restricted wild-cluster bootstrap in
  `analysis/core/inference.py`, checked against the cluster SE (few exposed units). Reported:
  the first-stage F, the Anderson-Rubin p-value, and the bootstrap p-value of the reduced
  form.
- **Not in the primary spec:** the local/incoming split of garimpo cases (exploratory,
  labelled as such, Holm-corrected over the two groups) and any trimming of municipalities
  by their garimpo cases.

## 4. ◇ Rules

- **◇ G1, construction (loads no outcome).** The estimation grid has 772 municipalities × 11
  years (2006-2016) with no missing cloud share, fines or state × year cell with a single
  municipality; the share of imputed (fully clouded) months in each year is reported. If a
  check fails, fix the build; the specs below do not change.
- **◇ G2, construction (loads no outcome).** The precipitation controls are `local_tp` in years t and t+1;
  a one-line check shows no municipality-year in 2006-2017 is missing.
- **◇ A1, first stage.** "Clouds lower IBAMA fines" is claimed only if the cloud-share
  coefficient is negative, the bootstrap p < 0.05 and the first-stage F ≥ 10. Otherwise the
  first stage is labelled weak, the second stage is not reported as a result, and A4 uses
  the Anderson-Rubin test only.
- **◇ A2, reduced form on garimpo.** "More cloud raises next year's garimpo malaria" is claimed
  only if the coefficient is positive and the bootstrap p < 0.05, with the cluster-SE p
  < 0.10. Otherwise labelled "no reduced-form effect"; a negative significant coefficient is
  reported as contradicting the sign and is not an enforcement result.
- **◇ A3, specificity.** The reduced form on other malaria is the check for rain. If it is
  significant at 0.10 (restricted wild-cluster bootstrap p) with the same sign as A2, the garimpo result is labelled "not specific
  to garimpo" and is not claimed as an enforcement effect.
- **◇ A4, the enforcement claim.** "More enforcement lowers garimpo" is claimed only if A1, A2
  and A3 hold and the second-stage coefficient on log fines is negative with the
  Anderson-Rubin p < 0.05 (both the cluster-robust p and the wild-cluster bootstrap p). Otherwise the enforcement effect is labelled "not identified by
  clouds".
- **◇ A5, robustness (stands if the first stage is negative, the garimpo reduced form positive and its bootstrap p < 0.10, otherwise "not robust").**
  Calendar-year cloud share in place of the PRODES-year share; municipalities with SGB gold
  occurrences only; municipality and year FE in place of state × year; municipalities ever
  on the Priority List or monitored list excluded.
- **◇ A6, no extension.** No claim is made for years after 2016.

## 5. Outcomes

Labels under the rules, from `output/analysis/garimpo/cloud_instrument/` (8,492
municipality-years, 772 municipalities, 143 basins):

| Rule | Label | Basis |
|---|---|---|
| G1, G2 | passed | 772 × 11 grid; imputed months 25% (2006), 42% (2007), 8% (2010), 0 otherwise |
| A1 | weak | first stage -0.006 (bootstrap p 0.97), F 0.002 |
| A2 | no reduced-form effect | garimpo -0.151 (bootstrap p 0.086), negative |
| A3 | not specific to garimpo | other malaria -0.678 (bootstrap p 0.009), same sign |
| A4 | not identified by clouds | needs A1-A3 |
| A5 | not robust (all four checks) | no check has a negative first stage with a positive reduced form |
| A6 | no claim after 2016 | |

After the run, one construction check that loads no outcome: fines are populated (6,100-10,700
a year, 51-75% of municipalities with any), the cloud share varies, and the within-municipality
correlation of log fines with the cloud share is -0.02 (with year FE), +0.11 across
municipalities. No build error was found; the fine dates were not re-derived.

## Change log

- **2026-11-25, draft.** Rules written before any SIVEP outcome was loaded for this step.
  All five decisions taken by the author; state set to confirmed.
- **2026-11-25, clarified before any outcome was loaded.** The estimator
  (`analysis/garimpo/cloud_instrument.py`) fixed three readings the rules left open, accepted
  by the author: ◇ A3 uses the bootstrap p-value; ◇ A4 requires both the cluster-robust and
  the bootstrap Anderson-Rubin p-values below 0.05; ◇ A5 judges each check on signs and the
  reduced-form bootstrap p-value only. The text of the three rules now says so.
- **2026-11-25, recorded.** Run once as specified; labels in section 5. No rule changed.
