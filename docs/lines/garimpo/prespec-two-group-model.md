---
type: prespec
state: recorded
updated: 2026-11-16
line: garimpo
step: 2
note: "written after results"
summary: "Lead 2: a two-group model of garimpo supply. First pass: residents do not respond to the shocks the model gives them"
---

# Lead 2: a two-group model of garimpo supply (Pre-Specification)

**Status.** Recorded, **written after results**. This lead was set out in the research design
while its evidence came in, so no rule was fixed before an outcome was loaded: every block is
descriptive. Its outcomes are recorded in [`results.md`](results.md) (E5, E12, E15).

**Question.** Is garimpo driven by outside crews moving to where enforcement is weak, or
by locals turning to mining as their traditional economy erodes, and how do the two
interact?

**Evidence so far.**

- SIVEP splits garimpo cases into local and incoming workers, who are different
  populations ([E5](results.md#e5-sivep-as-a-measure-of-garimpo-workers)).
- Prediction 5, first pass ([E15](results.md#e15-who-responds-to-what-local-and-incoming-workers)):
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

**Measurement with SIVEP** ([E5](results.md#e5-sivep-as-a-measure-of-garimpo-workers)).

- A garimpo case is a positive exam with activity "Garimpagem" in the prior 15 days. It is
  local if the patient lives in the infection municipality, and incoming if they live in
  another Brazilian municipality.
- The local share is mostly a fixed property of each mining hub. The tests therefore use
  local and incoming *counts* within a municipality over time, controlling for total
  positives or exams, not the local share.
- Local and incoming cases are different populations: local cases have less schooling
  and more Indigenous patients. Local cases cannot be verified, though. Without a patient
  identifier, a local case's infection site could be a default copy of the residence.

**Data by model block.** Status in brackets; see the [data inventory](notes/data-inventory.md).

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
  as controls. Garimpo cases move only weakly with testing ([E5](results.md#e5-sivep-as-a-measure-of-garimpo-workers)).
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

## Outcomes

See E5, E12, E15 in [`results.md`](results.md), and the evidence so far above.

## Change log

- **2026-11-17, recorded.** Carried over from the garimpo research-design note, where it was
  written after the results; no rule was fixed in advance.
