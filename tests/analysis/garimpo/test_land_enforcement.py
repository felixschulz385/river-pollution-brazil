"""Tests for the land-level enforcement-presence estimator (lead 4, step 6)."""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from river_pollution_brazil.analysis.core.defaults import CLUSTER, PRICE
from river_pollution_brazil.analysis.garimpo import land_enforcement as L
from river_pollution_brazil.data.sources.biomes.constants import BRAZIL_PROJECTED_CRS

PRESENCE = L.PRESENCE
N_LANDS, TRUE_EFFECT = 60, 0.5
CENTROIDS = [f"13{i:04d}" for i in range(10, 22)]


def _inputs(effect=TRUE_EFFECT, seed=7):
    """Two municipalities side by side (A: x 0-10, B: x 10-20) and N_LANDS lands: each land lies 70/30 or
    30/70 across them, so its presence mixes the two; garimpo in 2019 rises with that presence."""
    rng = np.random.default_rng(seed)
    boundaries = gpd.GeoDataFrame({"mun_id": ["130001", "130002"]},
                                  geometry=[box(0, 0, 10, 10), box(10, 0, 20, 10)], crs=BRAZIL_PROJECTED_CRS)
    lands = gpd.GeoDataFrame({"area_id": [f"ti:{i}" for i in range(N_LANDS)]},
                             geometry=[box(7, 0, 14, 1) if i % 2 else box(6, 0, 13, 1) for i in range(N_LANDS)],
                             crs=BRAZIL_PROJECTED_CRS)
    years = range(2015, 2020)
    frame = pd.DataFrame([{"mun_id": m, "year": y, PRESENCE: p, "presence_nonmining": p, "log1p_fines_all": p,
                           CLUSTER: m, PRICE: 0.1 * (y - 2015)}
                          for m, p in (("130001", -1.0), ("130002", 1.0)) for y in years]
                         + [{"mun_id": m, "year": y, PRESENCE: 0.0, "presence_nonmining": 0.0, "log1p_fines_all": 0.0,
                             CLUSTER: f"b{i}", PRICE: 0.1 * (y - 2015)}  # centroid municipalities, one basin each
                            for i, m in enumerate(CENTROIDS) for y in years])
    weights = L.land_weights(lands, boundaries)
    land_presence = weights.assign(p=weights["mun_id"].map({"130001": -1.0, "130002": 1.0}) * weights["weight"]
                                   ).groupby("area_id")["p"].sum()
    panel = pd.DataFrame([{
        "area_id": a, "year": y, "name": f"land{i}", "mun_id": CENTROIDS[i % len(CENTROIDS)], "state": "13",
        "gold_inside": int(i % 5 < 2),
        "log1p_garimpo_ha": rng.normal(0, 0.1) + (effect * land_presence[a] if y == 2019 else 0.0),
        "garimpo_pp": 0.0, "any_garimpo": 0.0} for i, a in enumerate(lands["area_id"]) for y in years])
    return lands, boundaries, weights, frame, panel


def test_weights_sum_to_one_and_follow_overlap():
    _, _, weights, _, _ = _inputs()
    assert weights.groupby("area_id")["weight"].sum().round(8).eq(1).all()
    first = weights[weights["area_id"] == "ti:0"].set_index("mun_id")["weight"]  # box(6..13): 4/7 in A, 3/7 in B
    assert first["130001"] == pytest.approx(4 / 7)


def test_land_frame_uses_land_id_and_standardised_presence():
    _, _, weights, frame, panel = _inputs()
    data = L.land_frame(panel, weights, frame)
    assert data["mun_id"].equals(data["area_id"]) and "land_mun" in data
    per_land = data.groupby("area_id")[PRESENCE].first()
    assert per_land.mean() == pytest.approx(0, abs=1e-8) and per_land.std() == pytest.approx(1)


def test_main_spec_recovers_the_effect_and_event_study_is_flat_before():
    _, _, weights, frame, panel = _inputs()
    data = L.land_frame(panel, weights, frame)
    row = L.run_spec(data, "log1p_garimpo_ha", bootstrap=False)
    assert row["estimate"] > 0 and row["p_basin"] < 0.05
    table, p_pre = L.event_study(data, "log1p_garimpo_ha")
    assert table["year"].tolist() == [2015, 2016, 2017, 2018, 2019] and p_pre > 0.10
    assert table.set_index("year").loc[2019, "estimate"] == pytest.approx(row["estimate"], rel=0.25)


def test_null_effect_is_not_detected():
    _, _, weights, frame, panel = _inputs(effect=0.0)
    row = L.run_spec(L.land_frame(panel, weights, frame), "log1p_garimpo_ha", bootstrap=False)
    assert row["p_basin"] > 0.05


def test_randomization_detects_the_effect_within_state():
    _, _, weights, frame, panel = _inputs()
    out = L.randomization(L.land_frame(panel, weights, frame), "log1p_garimpo_ha", draws=99)
    assert out["p_ri"] <= 0.05 and out["strata"] == "state"
