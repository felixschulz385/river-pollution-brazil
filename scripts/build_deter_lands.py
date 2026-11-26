#!/usr/bin/env python3
"""Build the land-year DETER-B mining-alert table of step 7 and check it against ◇ G1 (no presence joined).

Prints aggregates only. Run on a compute node from the project root: python -u scripts/build_deter_lands.py
"""

import glob
from pathlib import Path

import geopandas as gpd
import pandas as pd

from river_pollution_brazil.analysis.core.geography import legal_amazon, municipality_boundaries
from river_pollution_brazil.analysis.core.panels import ROOT_DIR
from river_pollution_brazil.analysis.garimpo.demarcation import land_table
from river_pollution_brazil.analysis.garimpo.deter_lands import land_alerts
from river_pollution_brazil.data.sources.biomes.constants import BRAZIL_PROJECTED_CRS
from river_pollution_brazil.data.sources.geology.constants import gpkg_path as geology_gpkg_path
from river_pollution_brazil.data.sources.geology.preprocess import load_gold_occurrences
from river_pollution_brazil.data.sources.protected_areas.constants import INDIGENOUS
from river_pollution_brazil.data.sources.protected_areas.preprocess import load_protected_areas

OUT = Path("output/analysis/garimpo/deter_lands/land_year_alerts.parquet")
root = Path(ROOT_DIR)

areas = load_protected_areas(root)
lands = land_table(areas, municipality_boundaries(root), load_gold_occurrences(geology_gpkg_path(root)))
lands = lands[lands["mun_id"].isin(legal_amazon())]
polygons = areas[(areas["kind"] == INDIGENOUS) & areas["area_id"].isin(lands["area_id"])]
print("lands:", len(lands), flush=True)

path = sorted(glob.glob("data/cloud_cover/raw/deter-amz-*.zip"))[-1]
alerts = gpd.read_file(f"zip://{path}", columns=["CLASSNAME", "VIEW_DATE"])
table = land_alerts(alerts, polygons)
OUT.parent.mkdir(parents=True, exist_ok=True)
table.to_parquet(OUT)

land_km2 = polygons.to_crs(BRAZIL_PROJECTED_CRS).set_index("area_id").area / 1e6
over = table.merge(land_km2.rename("land_km2"), left_on="area_id", right_index=True)
print("G1: negative areas:", int((table["deter_km2"] < 0).sum()),
      "| land-years with alert area above the land's area:", int((over["deter_km2"] > over["land_km2"]).sum()))
print("lands with any alert:", table["area_id"].nunique(), "of", len(lands))
print(table.groupby("year").agg(lands=("area_id", "nunique"), km2=("deter_km2", "sum")).round(2).to_string())
by_land = table.groupby("area_id")["deter_km2"].sum().sort_values(ascending=False)
print("share of alert area in the largest 3 lands:", round(by_land.head(3).sum() / by_land.sum(), 3))
