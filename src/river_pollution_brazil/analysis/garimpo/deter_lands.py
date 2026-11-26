"""DETER-B mining alerts inside Indigenous lands (lead 4, step 7): the outcome that runs past C11's 2020 step.

Pre-specified in `docs/lines/garimpo/prespec-deter-lands.md`. DETER-B (TerraBrasilis, from August 2016) flags new
mining (`MINERACAO`) as polygons; the pipeline keeps only municipal totals, so the raw alerts are overlaid on the
lands here. The land-year frame has the same keys as `demarcation.build_panel`, so `land_enforcement.land_frame`
joins presence to it unchanged.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd

from river_pollution_brazil.data.sources.biomes.constants import BRAZIL_PROJECTED_CRS

MINING_CLASS = "MINERACAO"
OUTCOME = "log1p_deter_ha"
KM2_TO_HA = 100.0


def land_alerts(alerts, lands, crs=BRAZIL_PROJECTED_CRS):
    """Mining-alert area (km2) inside each land and year: `area_id`, `year`, `deter_km2`.

    A polygon straddling a land boundary counts only for its part inside; the year is the image date's.
    """
    mining = alerts[alerts["CLASSNAME"] == MINING_CLASS][["VIEW_DATE", "geometry"]]
    pieces = gpd.overlay(lands[["area_id", "geometry"]].to_crs(crs), mining.to_crs(crs),
                         how="intersection", keep_geom_type=False)
    pieces["year"] = pd.to_datetime(pieces["VIEW_DATE"]).dt.year
    pieces["deter_km2"] = pieces.area / 1e6
    return pieces.groupby(["area_id", "year"], as_index=False)["deter_km2"].sum()


def deter_panel(panel, land_alert_table):
    """`panel` (one row per land and year) with the alert area and `OUTCOME`; lands without alerts get 0."""
    data = panel.merge(land_alert_table, on=["area_id", "year"], how="left")
    data["deter_km2"] = data["deter_km2"].fillna(0.0)
    data[OUTCOME] = np.log1p(data["deter_km2"] * KM2_TO_HA)
    return data
