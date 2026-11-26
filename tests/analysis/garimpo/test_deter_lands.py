import geopandas as gpd
import pandas as pd
from shapely.geometry import box

from river_pollution_brazil.analysis.garimpo.deter_lands import OUTCOME, deter_panel, land_alerts

CRS = "EPSG:5880"


def _alerts():
    # 2 km x 1 km mining alert, half inside land "a"; a second class and a land-free polygon are ignored
    return gpd.GeoDataFrame({
        "CLASSNAME": ["MINERACAO", "CICATRIZ_DE_QUEIMADA", "MINERACAO"],
        "VIEW_DATE": ["2018-05-10", "2018-05-10", "2019-01-01"],
        "geometry": [box(0, 0, 2000, 1000), box(0, 0, 2000, 1000), box(50000, 50000, 51000, 51000)],
    }, crs=CRS)


def test_land_alerts_clips_to_land_and_class():
    lands = gpd.GeoDataFrame({"area_id": ["a", "b"], "geometry": [box(1000, 0, 5000, 5000), box(9000, 9000, 9500, 9500)]}, crs=CRS)
    table = land_alerts(_alerts(), lands, crs=CRS)
    assert table.to_dict("records") == [{"area_id": "a", "year": 2018, "deter_km2": 1.0}]


def test_deter_panel_zero_fills():
    panel = pd.DataFrame({"area_id": ["a", "a", "b"], "year": [2018, 2019, 2018]})
    data = deter_panel(panel, pd.DataFrame({"area_id": ["a"], "year": [2018], "deter_km2": [1.0]}))
    assert data["deter_km2"].tolist() == [1.0, 0.0, 0.0]
    assert data[OUTCOME].iloc[0] > 4 and data[OUTCOME].iloc[1] == 0
