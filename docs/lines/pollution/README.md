---
type: charter
state: complete
updated: 2026-11-17
line: pollution
branch: master
summary: "Upstream land cover moves water quality only a little: agriculture raises COD, pasture raises lead and cadmium violations, mining raises lead violations; mercury is not measured in the Amazon"
---

# Pollution

**Question.** Does land-cover change upstream of a monitoring station (pasture, agriculture,
urbanization, mining) change the river's water quality?

**Why now.** It is the first link of the chain land cover → water quality → health, which the
[health line](../health/README.md) takes up downstream.

**Scope.** 183,608 water samples from 5,773 stations, 1985–2024; MapBiomas land cover
aggregated along the river network up to 200 km upstream; 11 continuous outcomes and 19
CONAMA violation indicators; station and biome × time fixed effects, clustered by Otto level-3
basin. Mining is estimated as a separate block, because few stations switch.

**State.** Complete. Identification rests on about 1% of the land-cover variation, so most
coefficients are imprecise nulls; the exceptions and their caveats are in
[`results.md`](results.md). The garimpo line uses its finding that the stations have almost no
mercury readings in the Amazon. **Next:** none scheduled.

**Branch.** `master`.

## Documents

<!-- docs:begin docs dir=. recursive -->
| Doc | Type | State | Updated | Summary |
|---|---|---|---|---|
| [results](results.md) | results | final | 2026-10-26 | Mostly imprecise nulls; upstream agriculture raises COD, pasture raises lead and cadmium violations, mining raises lead violations; no mercury readings in the Amazon |
<!-- docs:end -->

## Related

- Code: `src/river_pollution_brazil/analysis/pollution/`
- Notebooks: `notebooks/pollution/`
- Tables: `output/analysis/pollution/`
