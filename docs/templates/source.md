---
type: source
state: current
updated: {{date}}
summary: "{{key}}: what the dataset is, in one line"
---

# {{title}}

**What it is.** Producer, version, resolution, coverage, licence.

**Source key:** `{{key}}`. **Module:** `src/river_pollution_brazil/data/sources/{{key}}/`.
**Verbs:** fetch, preprocess. **Requires:** —.

## Running it

```bash
river_pollution_brazil data fetch --source {{key}}
river_pollution_brazil data preprocess --source {{key}} --slurm
```

## Where it lands

- raw: `data/{{key}}/raw/…`
- processed: `data/{{key}}/processed/…`

## Columns

| Column | Meaning | Units |
|---|---|---|

## Caveats

Facts that only a real run can confirm are marked **needs live data**.
