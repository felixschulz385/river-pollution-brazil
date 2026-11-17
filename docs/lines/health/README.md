---
type: charter
state: complete
updated: 2026-11-17
line: health
branch: master
summary: "No measurable health effect of broad upstream land-cover change; the Amazon infant-mortality rise where mining appears upstream is robust but not about gold, and no gold design shows a credible effect"
---

# Health

**Question.** Does land-cover change upstream of a municipality, along its rivers, affect the
health of its residents?

**Why now.** It is the second link of the chain land cover → water quality → health, after the
[pollution line](../pollution/README.md).

**Scope.** 138,912 municipality-years, 2000–2024: hospitalizations (SIH), births (SINASC) and
deaths (SIM), with MapBiomas land cover and ERA5-Land climate along the river network. It
includes the health effects of gold mining (the upstream garimpo-gold share and
Moreno-Louzada's gold price × upstream deposits design), since a design belongs to the line of
its outcome.

**State.** Complete. The land-cover changes that move water quality do not translate into
measurable health effects at municipality level. Infant deaths rise where mining appears within
50 km upstream in the Amazon, robustly but without a dose-response and without gold; neither
mapped garimpo gold nor the price design shows a credible effect ([`results.md`](results.md)).
The garimpo line takes health as a consequence rather than its headline. **Next:** none
scheduled.

**Branch.** `master`.

## Documents

<!-- docs:begin docs dir=. recursive -->
| Doc | Type | State | Updated | Summary |
|---|---|---|---|---|
| [results](results.md) | results | final | 2026-10-27 | No measurable health effect of broad upstream land-cover change; the Amazon infant-mortality rise where mining appears upstream is robust but not about gold |
<!-- docs:end -->

## Related

- Code: `src/river_pollution_brazil/analysis/health/`
- Notebooks: `notebooks/health/`
- Tables: `output/analysis/health/`
