---
type: source
state: current
updated: 2026-11-17
summary: "GADM 4.1 municipal boundaries for Brazil, simplified into the geopackage other sources share"
---

# GADM boundaries

**Source key:** `gadm`. **Module:** `src/river_pollution_brazil/data/sources/gadm/`.
**Steps:** preprocess. **Requires:** —.

## What it is and how to run it

GADM 4.1 boundaries for Brazil are placed by hand as `data/gadm/raw/gadm41_BRA.gpkg`;
the preprocess simplifies them into the geopackage that the biomes, river-network and
sensor-data sources share.

```bash
river_pollution_brazil data preprocess --source gadm
```

Output: `data/gadm/processed/gadm_simplified.gpkg`.
