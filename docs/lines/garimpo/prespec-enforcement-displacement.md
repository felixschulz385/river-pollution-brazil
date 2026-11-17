---
type: prespec
state: recorded
updated: 2026-11-16
line: garimpo
step: 3
note: "written after results"
summary: "Lead 3: enforcement displacement. Garimpo rose where IBAMA's deterrence collapsed after 2019; neither single raids nor sustained raiding lowers it"
---

# Lead 3: enforcement displacement (Pre-Specification)

**Status.** Recorded, **written after results**. This lead was set out in the research design
while its evidence came in, so no rule was fixed before an outcome was loaded: every block is
descriptive. Its outcomes are recorded in [`results.md`](results.md) (E12, E14, E17).

**Question.** When enforcement shuts down mining in one territory, how much moves
elsewhere, where does it go, and does the health burden move with it?

**Evidence so far.**

- *The enforcement collapse* ([E12](results.md#e12-the-2019-20-shift-roraima-and-the-enforcement-collapse)): where IBAMA was present before 2015, fines fell
  after 2019 and garimpo cases rose, mostly among incoming crews. The result holds with
  deforestation-frontier and Priority List controls and through 2025, and is weakest
  with state×year FE. Fines in high-presence municipalities recover in 2023 only.
- *Single raids* ([E14](results.md#e14-raids-and-displacement)): no measurable effect at the raided municipality or in
  bordering ones within a year. The displacement ratio is not identified from single
  raids. Neighbours with garimpo before the raid are not deterred; garimpo appearing in
  neighbours without it is matched by other malaria.
- *Raid intensity* ([E17](results.md#e17-raid-intensity)): raids follow rising garimpo, and a year of raiding,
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
    ([E12](results.md#e12-the-2019-20-shift-roraima-and-the-enforcement-collapse));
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

## Outcomes

See E12, E14, E17 in [`results.md`](results.md), and the evidence so far above.

## Change log

- **2026-11-17, recorded.** Carried over from the garimpo research-design note, where it was
  written after the results; no rule was fixed in advance.
