"""Enforcement presence and garimpo inside Indigenous lands (lead 4, step 6): E12's design at the land level.

Pre-specified in `docs/lines/garimpo/prespec-land-enforcement.md`. IBAMA fines are municipal, so a land's
presence is the mean of its municipalities' presence (`frame.PRESENCE`: log mean yearly fines 2010-2014, standardised
over municipalities) weighted by each municipality's share of the land's area, then standardised over the lands.
The outcome is C11 garimpo inside the land (`demarcation.build_panel`), 2015-2019 (C11 steps in 2020).

- *Main:* y_lt = b (presence_l x 1[t = 2019]) + gold-inside x price + land and year FE, base 2018. The first
  stage has the land-weighted log(1 + fines) as the outcome.
- *Inference:* Otto-3 basin of the land's centroid municipality, the restricted wild-cluster bootstrap and the
  randomization p-value (presence permuted across lands, within state).

The shared estimators key on `mun_id`, so the land frame stores the land id there; the centroid municipality is
`land_mun`.
"""

from __future__ import annotations

import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.stats import chi2

from river_pollution_brazil.analysis.core.defaults import CLUSTER, FE, PRICE, STATE_YEAR_FE
from river_pollution_brazil.analysis.core.estimation import estimate, interaction, term_row
from river_pollution_brazil.analysis.core.inference import PERMUTATION_DRAWS, permutation_p
from river_pollution_brazil.analysis.garimpo.frame import PRESENCE, standardised
from river_pollution_brazil.data.sources.biomes.constants import BRAZIL_PROJECTED_CRS

YEARS = (2015, 2019)
BASE = 2018
POST = "post2019"
PERIODS = {POST: lambda year: year.eq(2019).astype(float)}
GOLD_ANY = "gold_inside_any"
PRICE_CONTROL = interaction(GOLD_ANY, PRICE)
FINES = "log1p_fines_land"
OUTCOMES = {
    "log1p_garimpo_ha": "log(1 + garimpo hectares)",
    "garimpo_pp": "garimpo share of the land (pp)",
    "any_garimpo": "any garimpo in the land",
}
BIG_THREE = ("Kayapó", "Munduruku", "Yanomami")  # 82% of the garimpo inside lands in 2019 (E16)
PRESENCE_VARIANTS = {"area-weighted": PRESENCE, "centroid": "presence_centroid",
                     "non-mining fines": "presence_nonmining"}


def land_weights(lands, boundaries, crs=BRAZIL_PROJECTED_CRS):
    """Each land's share of its area in each municipality: `area_id`, `mun_id`, `weight` (sums to 1 per land)."""
    pieces = gpd.overlay(lands[["area_id", "geometry"]].to_crs(crs), boundaries[["mun_id", "geometry"]].to_crs(crs),
                         how="intersection", keep_geom_type=False)
    area = pieces.assign(area=pieces.area).groupby(["area_id", "mun_id"], as_index=False)["area"].sum()
    area["weight"] = area["area"] / area.groupby("area_id")["area"].transform("sum")
    return area[["area_id", "mun_id", "weight"]]


def weighted_mean(table, columns):
    """Weighted means of `columns` by (`area_id`, `year`); the weights are renormalised over the rows kept."""
    table = table.dropna(subset=columns)
    weight = table["weight"] / table.groupby(["area_id", "year"])["weight"].transform("sum")
    values = table[columns].mul(weight, axis=0).assign(area_id=table["area_id"], year=table["year"])
    return values.groupby(["area_id", "year"], as_index=False).sum()


def land_frame(panel, weights, frame, presence_columns=(PRESENCE, "presence_nonmining")):
    """The land-year frame: `panel` (`demarcation.build_panel`) with land presence, land-weighted fines, the
    gold-inside x price control, state-year keys and the clustering basin of the centroid municipality.

    Presence is standardised over lands. `mun_id` holds the land id and `land_mun` the centroid municipality.
    """
    columns = [*presence_columns, "log1p_fines_all"]
    municipal = frame[["mun_id", "year", *columns]].merge(weights, on="mun_id")
    land = weighted_mean(municipal, columns).rename(columns={"log1p_fines_all": FINES})
    # presence is constant over years: take it from the first year, then standardise over lands
    constant = land.groupby("area_id")[list(presence_columns)].first().apply(standardised)
    land = land.drop(columns=list(presence_columns)).merge(constant, left_on="area_id", right_index=True)
    centroid = panel[["area_id", "mun_id"]].drop_duplicates("area_id").set_index("area_id")["mun_id"]
    municipal_presence = frame.groupby("mun_id")[PRESENCE].first()
    land["presence_centroid"] = standardised(land["area_id"].map(centroid).map(municipal_presence))
    data = panel.merge(land, on=["area_id", "year"]).rename(columns={"mun_id": "land_mun"})
    data[CLUSTER] = data["land_mun"].map(frame.groupby("mun_id")[CLUSTER].first())
    data[PRICE] = data["year"].map(frame.groupby("year")[PRICE].first())
    data[GOLD_ANY] = (data["gold_inside"] > 0).astype(float)
    data[PRICE_CONTROL] = data[GOLD_ANY] * data[PRICE]
    data["state_year"] = data["state"] + "_" + data["year"].astype(str)
    data["mun_id"] = data["area_id"]
    return data


def spec_data(data, outcome, exposure=PRESENCE, years=YEARS, sample=None, drop_big=False):
    """Estimation rows of one spec: (data, exposure terms, controls). `sample` is a column restricting the rows to
    where it is positive; `drop_big` drops the three lands that hold most of the garimpo."""
    data = data[data["year"].between(*years)]
    if sample is not None:
        data = data[data[sample] > 0]
    if drop_big:
        data = data[~data["name"].isin(BIG_THREE)]
    data = data.assign(y=data[outcome], weight=1.0).dropna(subset=["y", CLUSTER, exposure]).reset_index(drop=True)
    terms = []
    for period, active in PERIODS.items():
        data[interaction(exposure, period)] = data[exposure] * active(data["year"])
        terms.append(interaction(exposure, period))
    return data, terms, [PRICE_CONTROL]


def specs():
    """Name -> keyword arguments of `spec_data` and `run_spec`, for the checks of ◇ A4."""
    return {
        "main": {},
        "centroid presence": {"exposure": PRESENCE_VARIANTS["centroid"]},
        "non-mining presence": {"exposure": PRESENCE_VARIANTS["non-mining fines"]},
        "state x year FE": {"fe": STATE_YEAR_FE},
        "gold lands only": {"sample": GOLD_ANY},
        "without the big three": {"drop_big": True},
    }


def run_spec(data, outcome, fe=FE, bootstrap=True, **kwargs):
    """Fit one spec and return the row of presence x post-2019 (estimate, basin SE and p, bootstrap p)."""
    rows, terms, controls = spec_data(data, outcome, **kwargs)
    model = estimate(rows, terms + controls, fe=fe, weighted=False)
    return {"outcome": outcome, "n_lands": rows["area_id"].nunique(), "n_basins": rows[CLUSTER].nunique(),
            **term_row(model, terms[0], bootstrap=bootstrap)}


def run_table(data, outcomes=tuple(OUTCOMES), spec_table=None, bootstrap=True):
    """`run_spec` for every spec x outcome (and the first stage, `FINES`)."""
    return pd.DataFrame([{"spec": name, **run_spec(data, outcome, bootstrap=bootstrap, **kwargs)}
                         for name, kwargs in (spec_table or specs()).items() for outcome in (FINES, *outcomes)])


def randomization(data, outcome, draws=PERMUTATION_DRAWS, strata="state", **kwargs):
    """Permutation p-value of presence x post-2019, presence permuted across lands within `strata`."""
    rows, terms, controls = spec_data(data, outcome, **kwargs)
    observed, p_values = permutation_p(rows, terms[0].split("__x__")[0], terms, controls, PERIODS, draws=draws,
                                       strata=strata)
    return {"outcome": outcome, "estimate": observed[0], "p_ri": p_values[0], "strata": strata or "none"}


def event_study(data, outcome, exposure=PRESENCE, years=YEARS, base=BASE):
    """Presence x year coefficients (base omitted), land and year FE, Otto-3 SEs; and the joint Wald p-value of
    the pre-period coefficients (◇ A2). Returns (table, p_pre)."""
    rows, _, controls = spec_data(data, outcome, exposure=exposure, years=years)
    terms = {}
    for year in range(years[0], years[1] + 1):
        if year != base:
            name = f"{exposure}__year_{year}"
            rows[name] = rows[exposure] * rows["year"].eq(year)
            terms[name] = year
    model = estimate(rows, list(terms) + controls, fe=FE, weighted=False)
    tidy = model.tidy()
    table = pd.DataFrame([{"year": base, "estimate": 0.0, "se": 0.0}] + [
        {"year": year, "estimate": tidy.loc[name, "Estimate"], "se": tidy.loc[name, "Std. Error"]}
        for name, year in terms.items()]).sort_values("year").reset_index(drop=True)
    pre = [name for name, year in terms.items() if year < base]
    index = [list(model._coefnames).index(name) for name in pre]
    beta = model.coef().loc[pre].to_numpy()
    covariance = np.asarray(model._vcov)[np.ix_(index, index)]
    rank = np.linalg.matrix_rank(covariance)  # a pre-period without variation (an all-zero outcome) lowers it
    if rank == 0:
        return table.assign(outcome=outcome), float("nan")
    return table.assign(outcome=outcome), float(chi2.sf(float(beta @ np.linalg.pinv(covariance) @ beta), rank))


def dose_response(data, outcome, bins=5, years=YEARS):
    """Presence quantile x post-2019 (lowest quantile omitted), land and year FE."""
    rows, _, controls = spec_data(data, outcome, years=years)
    quantile = rows["area_id"].map(pd.qcut(rows.groupby("area_id")[PRESENCE].first(), bins, labels=False,
                                           duplicates="drop"))
    terms = []
    for q in range(1, int(quantile.max()) + 1):
        rows[f"q{q}"] = (quantile == q) * PERIODS[POST](rows["year"])
        terms.append(f"q{q}")
    tidy = estimate(rows, terms + controls, fe=FE, weighted=False).tidy()
    return pd.DataFrame({"quantile": [0, *range(1, len(terms) + 1)],
                         "estimate": [0.0, *tidy.loc[terms, "Estimate"]],
                         "se": [0.0, *tidy.loc[terms, "Std. Error"]]}).assign(outcome=outcome)
