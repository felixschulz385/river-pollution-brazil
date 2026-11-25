"""Cloud-cover instrument for IBAMA enforcement (lead 3, step 5).

Implements the confirmed pre-specification in
`docs/lines/garimpo/prespec-cloud-cover-instrument.md`: DETER cloud cover over
the PRODES year instruments IBAMA fines in Legal Amazon municipalities over
2006-2016, with next year's garimpo malaria against other malaria as outcomes.

- *Specification (§3).*
  - First stage (Block A): `log(1 + ibama_fines_all)` in year t on
    `deter_cloud_share_prodes` in year t, `local_tp` in t and t+1, municipality
    FE and state x year FE.
  - Reduced form (Blocks B, C): `log(1 + inf_garimpo)` and
    `log(1 + other_malaria)` in year t+1 on the same right-hand side, where
    `other_malaria = (inf_cases - inf_garimpo).clip(lower=0)`.
  - Second stage (Blocks B, C): the same t+1 outcomes on instrumented
    `log(1 + ibama_fines_all)` by 2SLS.
  - Inference: clustered by Otto level-3 basin (`otto_basin_l3`) with the
    restricted wild-cluster bootstrap (`core.inference.wild_cluster_bootstrap`),
    first-stage F, and the Anderson-Rubin test and confidence set (grid
    inversion).
- *Rules (§4).* Construction checks ◇ G1 and ◇ G2 run on the municipality-year
  grid without requiring outcomes; claim labels ◇ A1-A5 are computed
  mechanically from the estimation rows by `rule_labels`.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyfixest as pf
from scipy import stats

from river_pollution_brazil.analysis.core.defaults import (
    BOOT_REPS,
    CLUSTER,
    FE,
    SEED,
    STATE_YEAR_FE,
)
from river_pollution_brazil.analysis.core.estimation import estimate, term_row
from river_pollution_brazil.analysis.core.inference import (
    fwl_residuals,
    wild_cluster_bootstrap,
)
from river_pollution_brazil.analysis.garimpo.frame import ALL_GOLD_EXPOSURE

YEARS = (2006, 2016)
INSTRUMENT = "deter_cloud_share_prodes"
CALENDAR_INSTRUMENT = "deter_cloud_share"
FINES = "ibama_fines_all"
ENDOGENOUS = "log1p_fines_all"
PRECIPITATION = "local_tp"
PRECIPITATION_NEXT = "local_tp_next"
CONTROLS = (PRECIPITATION, PRECIPITATION_NEXT)

OUTCOME_GARIMPO = "log1p_garimpo_next"
OUTCOME_OTHER = "log1p_other_malaria_next"
OUTCOMES = {
    OUTCOME_GARIMPO: "log(1 + garimpo cases) in t+1",
    OUTCOME_OTHER: "log(1 + other malaria cases) in t+1, placebo",
}

PRIMARY_FE = STATE_YEAR_FE
ALT_FE = FE
PRODES_FIRST_MONTH = 8  # PRODES year t runs August (t-1) through July (t)
CLOUD_IMPUTED_COLUMN = "deter_cloud_imputed"

# Fixed thresholds from pre-spec §4 (do not change).
FIRST_STAGE_F_MIN = 10.0
ALPHA_MAIN = 0.05
ALPHA_CHECK = 0.10

# Claim labels from pre-spec §4 (do not change).
A1_STRONG = "Clouds lower IBAMA fines"
A1_WEAK = "weak"
A2_POSITIVE = "More cloud raises next year's garimpo malaria"
A2_NULL = "no reduced-form effect"
A2_CONTRADICTS = "contradicts the sign"
A3_SPECIFIC = "specific to garimpo"
A3_NOT_SPECIFIC = "not specific to garimpo"
A4_IDENTIFIED = "More enforcement lowers garimpo"
A4_NOT_IDENTIFIED = "not identified by clouds"
A5_STANDS = "stands"
A5_NOT_ROBUST = "not robust"


# --- Frame construction & ◇ G1 / G2 checks --------------------------------------------

def imputed_month_share(monthly_clouds, years=YEARS, instrument=INSTRUMENT):
    """Share of imputed (fully clouded) months in each year of `years`.

    Uses PRODES years (August of t-1 through July of t) for `deter_cloud_share_prodes`
    and calendar years for `deter_cloud_share`.
    """
    required = {"year", "month", CLOUD_IMPUTED_COLUMN}
    missing = required - set(monthly_clouds.columns)
    if missing:
        raise ValueError(f"monthly_clouds is missing columns: {sorted(missing)}")
    clouds = monthly_clouds[["year", "month", CLOUD_IMPUTED_COLUMN]].copy()
    if instrument == INSTRUMENT:
        clouds["period_year"] = clouds["year"] + (clouds["month"] >= PRODES_FIRST_MONTH).astype(int)
    else:
        clouds["period_year"] = clouds["year"]
    # Collapse to unique (year, month) when mun_id rows are passed, preserving exact month shares.
    per_month = clouds.groupby(["period_year", "year", "month"], as_index=False)[CLOUD_IMPUTED_COLUMN].mean()
    year_range = list(range(years[0], years[1] + 1))
    shares = per_month.groupby("period_year")[CLOUD_IMPUTED_COLUMN].mean().reindex(year_range)
    shares.index.name = "year"
    return shares.rename("imputed_month_share")


def check_g1(frame, instrument=INSTRUMENT, years=YEARS, monthly_clouds=None, expected_municipalities=None):
    """Pre-spec ◇ G1 check (loads no outcome): grid balance, non-missing cloud share and fines,
    and no one-municipality state x year cell.

    Returns a summary dict, including `imputed_month_share` (Series by year) when `monthly_clouds`
    is given. Raises `ValueError` on any violation.
    """
    grid = frame[frame["year"].between(*years)].copy()
    if grid.empty:
        raise ValueError(f"G1 failed: no rows in years {years}.")
    if "state_year" not in grid.columns:
        grid["state_year"] = grid["mun_id"].astype(str).str[:2] + "_" + grid["year"].astype(str)

    expected_years = set(range(years[0], years[1] + 1))
    observed_years = set(grid["year"].unique())
    if observed_years != expected_years:
        raise ValueError(f"G1 failed: expected years {sorted(expected_years)}, found {sorted(observed_years)}.")

    if grid.duplicated(subset=["mun_id", "year"]).any():
        n_dup = int(grid.duplicated(subset=["mun_id", "year"]).sum())
        raise ValueError(f"G1 failed: {n_dup} duplicate (mun_id, year) rows in {years}.")

    n_municipalities = int(grid["mun_id"].nunique())
    n_years = len(expected_years)
    if expected_municipalities is not None and n_municipalities != expected_municipalities:
        raise ValueError(f"G1 failed: expected {expected_municipalities} municipalities, found {n_municipalities}.")
    if len(grid) != n_municipalities * n_years:
        raise ValueError(
            f"G1 failed: unbalanced grid ({len(grid)} rows vs {n_municipalities} x {n_years})."
        )

    for column, label in ((instrument, "cloud share"), (FINES, "IBAMA fines")):
        if column not in grid.columns:
            raise ValueError(f"G1 failed: missing required column {column!r} ({label}).")
        n_missing = int(grid[column].isna().sum())
        if n_missing > 0:
            raise ValueError(f"G1 failed: {n_missing} missing {label} ({column}) values in {years}.")

    cell_sizes = grid.groupby("state_year")["mun_id"].nunique()
    singletons = cell_sizes[cell_sizes <= 1]
    if not singletons.empty:
        raise ValueError(
            f"G1 failed: {len(singletons)} state x year cell(s) have a single municipality: "
            f"{sorted(singletons.index)[:5]}."
        )

    shares = imputed_month_share(monthly_clouds, years=years, instrument=instrument) if monthly_clouds is not None else None
    return {
        "n_municipalities": n_municipalities,
        "n_years": n_years,
        "n_obs": len(grid),
        "min_state_year_size": int(cell_sizes.min()),
        "imputed_month_share": shares,
    }


def check_g2(frame, years=YEARS):
    """Pre-spec ◇ G2 check (loads no outcome): no municipality-year in t .. t+1 (2006-2017) is missing `local_tp`."""
    span = (years[0], years[1] + 1)
    if PRECIPITATION not in frame.columns:
        raise ValueError(f"G2 failed: missing precipitation column {PRECIPITATION!r}.")
    window = frame[frame["year"].between(*span)]
    expected_years = set(range(span[0], span[1] + 1))
    observed_years = set(window["year"].unique())
    if observed_years != expected_years:
        raise ValueError(
            f"G2 failed: expected precipitation years {sorted(expected_years)}, found {sorted(observed_years)}."
        )
    if window.duplicated(subset=["mun_id", "year"]).any():
        n_dup = int(window.duplicated(subset=["mun_id", "year"]).sum())
        raise ValueError(f"G2 failed: {n_dup} duplicate (mun_id, year) rows in {span}.")
    n_municipalities = int(window["mun_id"].nunique())
    if len(window) != n_municipalities * len(expected_years):
        raise ValueError(
            f"G2 failed: incomplete municipality-year precipitation grid in {span} "
            f"({len(window)} rows vs {n_municipalities} x {len(expected_years)})."
        )
    n_missing = int(window[PRECIPITATION].isna().sum())
    if n_missing > 0:
        raise ValueError(f"G2 failed: {n_missing} missing {PRECIPITATION!r} values in {span}.")
    return {"n_missing_tp": 0, "years": span}


def build_estimation_frame(
    frame,
    years=YEARS,
    instrument=INSTRUMENT,
    monthly_clouds=None,
    check=True,
    expected_municipalities=None,
):
    """Build the 2006-2016 municipality-year estimation frame from a municipality-year panel.

    Shifts `local_tp`, `log1p(inf_garimpo)` and `log1p(other_malaria)` forward by one exact
    calendar year within each municipality (`t+1` aligned onto row `t`), builds
    `log1p_fines_all` and `state_year`, restricts to `years`, and runs the ◇ G1 and ◇ G2
    checks (raising `ValueError` on missing cloud share, fines, precipitation or a
    one-municipality `state_year` cell). Outcome columns are optional so G1/G2 can run
    without loading outcomes.
    """
    panel = frame.copy()
    panel["mun_id"] = panel["mun_id"].astype(str)
    panel["year"] = panel["year"].astype(int)
    panel = panel.sort_values(["mun_id", "year"]).reset_index(drop=True)

    if check:
        g1 = check_g1(
            panel,
            instrument=instrument,
            years=years,
            monthly_clouds=monthly_clouds,
            expected_municipalities=expected_municipalities,
        )
        g2 = check_g2(panel, years=years)
    else:
        g1 = {
            "imputed_month_share": (
                imputed_month_share(monthly_clouds, years=years, instrument=instrument)
                if monthly_clouds is not None
                else None
            )
        }
        g2 = None

    panel["state"] = panel["mun_id"].str[:2]
    panel["state_year"] = panel["state"] + "_" + panel["year"].astype(str)
    panel[ENDOGENOUS] = np.log1p(panel[FINES])

    # Exact calendar-year shift (t+1 values aligned onto row t via merge on mun_id, year).
    lead_columns = {PRECIPITATION: PRECIPITATION_NEXT}
    if "inf_garimpo" in panel.columns:
        panel["_log1p_garimpo"] = np.log1p(panel["inf_garimpo"])
        lead_columns["_log1p_garimpo"] = OUTCOME_GARIMPO
    if {"inf_cases", "inf_garimpo"} <= set(panel.columns):
        other_malaria = (panel["inf_cases"] - panel["inf_garimpo"]).clip(lower=0)
        panel["_log1p_other_malaria"] = np.log1p(other_malaria)
        lead_columns["_log1p_other_malaria"] = OUTCOME_OTHER

    next_year = panel[["mun_id", "year", *lead_columns]].copy()
    next_year["year"] = next_year["year"] - 1
    next_year = next_year.rename(columns=lead_columns)

    # Derive A5 sample indicators if source columns are present and indicators are not.
    if ALL_GOLD_EXPOSURE not in panel.columns and "gold_occurrences" in panel.columns:
        panel[ALL_GOLD_EXPOSURE] = panel["gold_occurrences"].fillna(0).gt(0).astype(float)
    if "priority_ever" not in panel.columns and {"priority_list", "priority_monitored"} <= set(panel.columns):
        listed = panel[["priority_list", "priority_monitored"]].max(axis=1).groupby(panel["mun_id"]).max()
        panel["priority_ever"] = panel["mun_id"].map(listed)

    data = panel[panel["year"].between(*years)].drop(
        columns=["_log1p_garimpo", "_log1p_other_malaria", *lead_columns.values()],
        errors="ignore",
    )
    data = data.merge(next_year, on=["mun_id", "year"], how="left").reset_index(drop=True)

    if check and data[PRECIPITATION_NEXT].isna().any():
        n_missing = int(data[PRECIPITATION_NEXT].isna().sum())
        raise ValueError(f"G2 failed: {n_missing} missing {PRECIPITATION_NEXT!r} values after shifting.")

    if g1.get("imputed_month_share") is not None:
        data["imputed_month_share"] = data["year"].map(g1["imputed_month_share"])

    data.attrs["g1"] = g1
    data.attrs["g2"] = g2
    return data


# --- Estimation: first stage, reduced forms, 2SLS, OLS --------------------------------

def _clean_sample(data, columns, cluster=CLUSTER):
    return data.dropna(subset=[*columns, cluster]).reset_index(drop=True)


def first_stage(
    data,
    instrument=INSTRUMENT,
    controls=CONTROLS,
    fe=PRIMARY_FE,
    cluster=CLUSTER,
    bootstrap=True,
    reps=BOOT_REPS,
    seed=SEED,
):
    """First stage (Block A): `log1p_fines_all` on cloud cover, precipitation controls and FE."""
    sample = _clean_sample(data, [ENDOGENOUS, instrument, *controls], cluster)
    model = estimate(sample, [instrument, *controls], fe=fe, weighted=False, vcov={"CRV1": cluster}, outcome=ENDOGENOUS)
    tidy = model.tidy().loc[instrument]
    row = {
        "stage": "first_stage",
        "outcome": ENDOGENOUS,
        "term": instrument,
        **term_row(model, instrument, bootstrap=bootstrap, cluster=cluster, reps=reps, seed=seed),
        "f_stat": float(tidy["t value"] ** 2),
        "n_obs": int(model._N),
        "n_municipalities": int(model._data["mun_id"].nunique()),
        "n_basins": int(model._data[cluster].nunique()),
    }
    return row


def reduced_form(
    data,
    outcome,
    instrument=INSTRUMENT,
    controls=CONTROLS,
    fe=PRIMARY_FE,
    cluster=CLUSTER,
    bootstrap=True,
    reps=BOOT_REPS,
    seed=SEED,
):
    """Reduced form (Blocks B, C): `outcome` on cloud cover, precipitation controls and FE."""
    sample = _clean_sample(data, [outcome, instrument, *controls], cluster)
    model = estimate(sample, [instrument, *controls], fe=fe, weighted=False, vcov={"CRV1": cluster}, outcome=outcome)
    row = {
        "stage": "reduced_form",
        "outcome": outcome,
        "term": instrument,
        **term_row(model, instrument, bootstrap=bootstrap, cluster=cluster, reps=reps, seed=seed),
        "n_obs": int(model._N),
        "n_municipalities": int(model._data["mun_id"].nunique()),
        "n_basins": int(model._data[cluster].nunique()),
    }
    return row


def second_stage(
    data,
    outcome,
    instrument=INSTRUMENT,
    endogenous=ENDOGENOUS,
    controls=CONTROLS,
    fe=PRIMARY_FE,
    cluster=CLUSTER,
):
    """Second stage (2SLS): `outcome` on instrumented `log1p_fines_all`, clustered by Otto-3 basin."""
    sample = _clean_sample(data, [outcome, endogenous, instrument, *controls], cluster)
    rhs = " + ".join(controls) if controls else "1"
    formula = f"{outcome} ~ {rhs} | {fe} | {endogenous} ~ {instrument}"
    model = pf.feols(formula, data=sample, vcov={"CRV1": cluster})
    tidy = model.tidy().loc[endogenous]
    return {
        "stage": "second_stage",
        "outcome": outcome,
        "term": endogenous,
        "estimate": float(tidy["Estimate"]),
        "se_basin": float(tidy["Std. Error"]),
        "p_basin": float(tidy["Pr(>|t|)"]),
        "f_stat": float(model._f_stat_1st_stage),
        "n_obs": int(model._N),
        "n_municipalities": int(model._data["mun_id"].nunique()),
        "n_basins": int(model._data[cluster].nunique()),
    }


def ols(
    data,
    outcome,
    endogenous=ENDOGENOUS,
    controls=CONTROLS,
    fe=PRIMARY_FE,
    cluster=CLUSTER,
    bootstrap=False,
    reps=BOOT_REPS,
    seed=SEED,
):
    """OLS benchmark of `outcome` on `log1p_fines_all`, precipitation controls and FE."""
    sample = _clean_sample(data, [outcome, endogenous, *controls], cluster)
    model = estimate(sample, [endogenous, *controls], fe=fe, weighted=False, vcov={"CRV1": cluster}, outcome=outcome)
    return {
        "stage": "ols",
        "outcome": outcome,
        "term": endogenous,
        **term_row(model, endogenous, bootstrap=bootstrap, cluster=cluster, reps=reps, seed=seed),
        "n_obs": int(model._N),
        "n_municipalities": int(model._data["mun_id"].nunique()),
        "n_basins": int(model._data[cluster].nunique()),
    }


# --- Anderson-Rubin test & confidence set by grid inversion ---------------------------

def _ar_grid_bounds(pi_rf, pi_fs, s_rf, s_fs, zz, ssc, f_crit, grid_size):
    """Default evaluation grid for AR inversion, sized from the exact Fieller quadratic."""
    scale = f_crit * ssc / (zz ** 2)
    a = pi_fs ** 2 - scale * float((s_fs ** 2).sum())
    b = -2.0 * pi_rf * pi_fs + 2.0 * scale * float((s_rf * s_fs).sum())
    c = pi_rf ** 2 - scale * float((s_rf ** 2).sum())
    disc = b ** 2 - 4.0 * a * c
    bounded = a > 0

    if bounded and disc >= 0:
        root_lo = (-b - np.sqrt(disc)) / (2.0 * a)
        root_hi = (-b + np.sqrt(disc)) / (2.0 * a)
        span = max(root_hi - root_lo, 1e-3)
        grid = np.linspace(root_lo - 0.5 * span, root_hi + 0.5 * span, grid_size)
    elif not bounded and a < 0 and disc > 0:
        # Disjoint unbounded set (-inf, r1] U [r2, inf); cover the rejected interior and 0.
        root_lo = (-b + np.sqrt(disc)) / (2.0 * a)
        root_hi = (-b - np.sqrt(disc)) / (2.0 * a)
        lo, hi = min(root_lo, root_hi), max(root_lo, root_hi)
        span = max(hi - lo, 1.0)
        grid = np.linspace(min(lo, 0.0) - span, max(hi, 0.0) + span, grid_size)
    else:
        center = pi_rf / pi_fs if abs(pi_fs) > 1e-12 and abs(pi_rf / pi_fs) < 1e3 else 0.0
        grid = np.linspace(center - 10.0, center + 10.0, grid_size)
    return grid, bounded


def _accepted_intervals(grid, accepted, bounded, custom_grid):
    """Contiguous accepted (lo, hi) intervals from a boolean grid mask."""
    if not accepted.any():
        return []
    if not bounded and not custom_grid and accepted.all():
        return [(-np.inf, np.inf)]

    idx = np.flatnonzero(accepted)
    breaks = np.where(np.diff(idx) > 1)[0]
    starts = np.r_[idx[0], idx[breaks + 1]]
    ends = np.r_[idx[breaks], idx[-1]]
    intervals = [(float(grid[s]), float(grid[e])) for s, e in zip(starts, ends)]

    if not bounded and not custom_grid:
        if accepted[0]:
            intervals[0] = (-np.inf, intervals[0][1])
        if accepted[-1]:
            intervals[-1] = (intervals[-1][0], np.inf)
    return intervals


def anderson_rubin(
    data,
    outcome,
    instrument=INSTRUMENT,
    endogenous=ENDOGENOUS,
    controls=CONTROLS,
    fe=PRIMARY_FE,
    cluster=CLUSTER,
    alpha=ALPHA_MAIN,
    grid=None,
    grid_size=2001,
    bootstrap=True,
    reps=BOOT_REPS,
    seed=SEED,
):
    """Anderson-Rubin test of H0: beta = 0 and (1 - alpha) AR confidence set by grid inversion.

    With one instrument, the AR test of beta = 0 equals the reduced-form test of `instrument`
    on `outcome` (reported with both clustered SE and the restricted wild-cluster bootstrap).
    For general beta_0, the clustered AR statistic on `Y - beta_0 * D` is evaluated across a
    grid using Frisch-Waugh-Lovell residuals (`core.inference.fwl_residuals`), matching
    `pyfixest`'s CRV1 small-sample correction.
    """
    sample = _clean_sample(data, [outcome, endogenous, instrument, *controls], cluster)
    rf = estimate(sample, [instrument, *controls], fe=fe, weighted=False, vcov={"CRV1": cluster}, outcome=outcome)
    tidy_rf = rf.tidy().loc[instrument]
    t_ar = float(tidy_rf["t value"])
    p_ar = float(tidy_rf["Pr(>|t|)"])
    p_ar_wcb = (
        float(wild_cluster_bootstrap(rf, instrument, cluster, reps=reps, seed=seed)["p_wcb"])
        if bootstrap
        else None
    )

    # Use rf._data so FE singletons dropped by pyfixest are matched exactly.
    est_data = rf._data
    cols = est_data[[outcome, endogenous, instrument]].to_numpy(dtype=np.float64)
    resid = fwl_residuals(cols, est_data, fe, np.ones(len(est_data)), controls)
    y_t, d_t, z_t = resid[:, 0], resid[:, 1], resid[:, 2]

    zz = float(z_t @ z_t)
    pi_rf = float(z_t @ y_t) / zz
    pi_fs = float(z_t @ d_t) / zz
    u_rf = y_t - pi_rf * z_t
    u_fs = d_t - pi_fs * z_t

    clusters = pd.factorize(est_data[cluster])[0]
    n_clusters = int(clusters.max()) + 1
    s_rf = np.bincount(clusters, weights=z_t * u_rf, minlength=n_clusters)
    s_fs = np.bincount(clusters, weights=z_t * u_fs, minlength=n_clusters)

    sum_s_rf_sq = float((s_rf ** 2).sum())
    if sum_s_rf_sq > 0:
        ssc = (float(tidy_rf["Std. Error"]) * zz) ** 2 / sum_s_rf_sq
    else:
        fs = estimate(est_data, [instrument, *controls], fe=fe, weighted=False, vcov={"CRV1": cluster}, outcome=endogenous)
        sum_s_fs_sq = float((s_fs ** 2).sum())
        ssc = (float(fs.tidy().loc[instrument, "Std. Error"]) * zz) ** 2 / sum_s_fs_sq if sum_s_fs_sq > 0 else 1.0

    df_t = n_clusters - 1
    t_crit = float(stats.t.ppf(1.0 - alpha / 2.0, df=df_t))
    f_crit = t_crit ** 2

    custom_grid = grid is not None
    if custom_grid:
        beta_grid = np.asarray(grid, dtype=np.float64)
        scale = f_crit * ssc / (zz ** 2)
        bounded = bool((pi_fs ** 2 - scale * float((s_fs ** 2).sum())) > 0)
    else:
        beta_grid, bounded = _ar_grid_bounds(pi_rf, pi_fs, s_rf, s_fs, zz, ssc, f_crit, grid_size)

    pi_b = pi_rf - beta_grid * pi_fs
    s_b = s_rf[:, None] - s_fs[:, None] * beta_grid[None, :]
    se_b = np.sqrt(ssc * (s_b ** 2).sum(axis=0)) / zz
    with np.errstate(divide="ignore", invalid="ignore"):
        t_grid = np.where(se_b > 0, pi_b / se_b, np.where(pi_b == 0, 0.0, np.inf))
    p_grid = 2.0 * stats.t.sf(np.abs(t_grid), df=df_t)
    accepted = p_grid >= alpha
    intervals = _accepted_intervals(beta_grid, accepted, bounded, custom_grid)

    if len(intervals) == 1:
        ci_low, ci_high = intervals[0]
    elif intervals:
        ci_low, ci_high = intervals[0][0], intervals[-1][1]
    else:
        ci_low, ci_high = np.nan, np.nan

    return {
        "outcome": outcome,
        "ar_stat": t_ar ** 2,
        "t_ar": t_ar,
        "p_ar": p_ar,
        "p_ar_wcb": p_ar_wcb,
        "alpha": float(alpha),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "intervals": intervals,
        "bounded": bool(bounded),
        "n_obs": int(rf._N),
        "n_municipalities": int(est_data["mun_id"].nunique()),
        "n_basins": n_clusters,
    }


# --- Specs, full runner & ◇ A1-A5 rule labels -----------------------------------------

def specs():
    """Baseline and the four ◇ A5 robustness specifications."""
    return {
        "baseline": {},
        "calendar-year cloud share": {"instrument": CALENDAR_INSTRUMENT},
        "gold municipalities only": {"gold_only": True},
        "municipality and year FE": {"fe": ALT_FE},
        "without listed municipalities": {"drop_listed": True},
    }


def spec_data(data, gold_only=False, drop_listed=False):
    """Apply the optional ◇ A5 sample filters to an estimation frame."""
    sample = data
    if gold_only:
        if ALL_GOLD_EXPOSURE not in sample.columns:
            raise ValueError(f"Column {ALL_GOLD_EXPOSURE!r} required for gold_only=True.")
        sample = sample[sample[ALL_GOLD_EXPOSURE] > 0]
    if drop_listed:
        if "priority_ever" not in sample.columns:
            raise ValueError("Column 'priority_ever' required for drop_listed=True.")
        sample = sample[sample["priority_ever"] == 0]
    return sample.reset_index(drop=True)


def _a1_holds(fs_row):
    p_wcb = fs_row.get("p_wcb")
    if p_wcb is None or not np.isfinite(p_wcb):
        raise ValueError("A1 rule requires wild-cluster bootstrap p-value ('p_wcb').")
    return bool(
        fs_row["estimate"] < 0
        and p_wcb < ALPHA_MAIN
        and fs_row["f_stat"] >= FIRST_STAGE_F_MIN
    )


def run_spec(
    data,
    spec="baseline",
    instrument=INSTRUMENT,
    fe=PRIMARY_FE,
    gold_only=False,
    drop_listed=False,
    bootstrap=True,
    reps=BOOT_REPS,
    seed=SEED,
    alpha=ALPHA_MAIN,
    grid_size=2001,
):
    """Run first stage, reduced forms, Anderson-Rubin test/CS, and (if A1 holds) 2SLS for one spec.

    Per ◇ A1, when the first stage is weak, no `second_stage` rows are reported; the reduced
    forms and Anderson-Rubin test are still returned.
    """
    sample = spec_data(data, gold_only=gold_only, drop_listed=drop_listed)
    fs = first_stage(sample, instrument=instrument, fe=fe, bootstrap=bootstrap, reps=reps, seed=seed)
    rf_garimpo = reduced_form(
        sample, OUTCOME_GARIMPO, instrument=instrument, fe=fe, bootstrap=bootstrap, reps=reps, seed=seed
    )
    rf_other = reduced_form(
        sample, OUTCOME_OTHER, instrument=instrument, fe=fe, bootstrap=bootstrap, reps=reps, seed=seed
    )
    ar_garimpo = anderson_rubin(
        sample,
        OUTCOME_GARIMPO,
        instrument=instrument,
        fe=fe,
        alpha=alpha,
        grid_size=grid_size,
        bootstrap=bootstrap,
        reps=reps,
        seed=seed,
    )
    ar_fields = {
        "ar_stat": ar_garimpo["ar_stat"],
        "p_ar": ar_garimpo["p_ar"],
        "p_ar_wcb": ar_garimpo["p_ar_wcb"],
        "ar_ci_low": ar_garimpo["ci_low"],
        "ar_ci_high": ar_garimpo["ci_high"],
        "ar_bounded": ar_garimpo["bounded"],
        "ar_intervals": ar_garimpo["intervals"],
    }
    rf_garimpo = {**rf_garimpo, **ar_fields}

    rows = [fs, rf_garimpo, rf_other]
    strong_first_stage = (
        _a1_holds(fs)
        if bootstrap
        else bool(fs["estimate"] < 0 and fs["p_basin"] < ALPHA_MAIN and fs["f_stat"] >= FIRST_STAGE_F_MIN)
    )
    if strong_first_stage:
        ss_garimpo = {**second_stage(sample, OUTCOME_GARIMPO, instrument=instrument, fe=fe), **ar_fields}
        ss_other = second_stage(sample, OUTCOME_OTHER, instrument=instrument, fe=fe)
        rows.extend([ss_garimpo, ss_other])

    return pd.DataFrame([{"spec": spec, **row} for row in rows])


def run_table(data, spec_table=None, bootstrap=True, reps=BOOT_REPS, seed=SEED, alpha=ALPHA_MAIN, grid_size=2001):
    """Run the baseline and all ◇ A5 robustness specifications."""
    frames = [
        run_spec(
            data,
            spec=name,
            bootstrap=bootstrap,
            reps=reps,
            seed=seed,
            alpha=alpha,
            grid_size=grid_size,
            **kwargs,
        )
        for name, kwargs in (spec_table or specs()).items()
    ]
    return pd.concat(frames, ignore_index=True)


def _single_row(frame, stage, outcome=None, required=True):
    mask = frame["stage"] == stage
    if outcome is not None:
        mask &= frame["outcome"] == outcome
    matched = frame[mask]
    if matched.empty:
        if required:
            raise ValueError(f"Missing result row for stage={stage!r}, outcome={outcome!r}.")
        return None
    if len(matched) > 1:
        raise ValueError(f"Expected one row for stage={stage!r}, outcome={outcome!r}; found {len(matched)}.")
    return matched.iloc[0].to_dict()


def _require_finite(row, key, rule):
    value = row.get(key)
    if value is None or not np.isfinite(value):
        raise ValueError(f"{rule} rule requires a finite {key!r} value.")
    return float(value)


def rule_labels(results, baseline="baseline"):
    """Assign the pre-specified ◇ A1-A5 claim labels from a result table (`run_spec` or `run_table`).

    - A1: `"Clouds lower IBAMA fines"` iff first-stage estimate < 0, `p_wcb < 0.05` and `f_stat >= 10`;
      otherwise `"weak"`.
    - A2: `"More cloud raises next year's garimpo malaria"` iff reduced-form estimate > 0,
      `p_wcb < 0.05` and `p_basin < 0.10`; `"contradicts the sign"` if estimate < 0 with
      `p_wcb < 0.05` and `p_basin < 0.10`; otherwise `"no reduced-form effect"`.
    - A3: `"not specific to garimpo"` iff other-malaria reduced form has the same sign as A2 and
      `p_wcb < 0.10`; otherwise `"specific to garimpo"`.
    - A4: `"More enforcement lowers garimpo"` iff A1, A2 and A3 hold, the second-stage estimate on
      log fines is negative, and the Anderson-Rubin p-value < 0.05 (`p_ar` and `p_ar_wcb`);
      otherwise `"not identified by clouds"`.
    - A5: dict mapping each non-baseline robustness spec in `results` to `"stands"` (first stage
      negative, garimpo reduced form positive and `p_wcb < 0.10`) or `"not robust"`.
    """
    table = pd.DataFrame(results) if not isinstance(results, pd.DataFrame) else results
    base = table[table["spec"] == baseline] if "spec" in table.columns else table
    if base.empty:
        raise ValueError(f"No rows found for baseline spec {baseline!r}.")

    fs = _single_row(base, "first_stage")
    rf_garimpo = _single_row(base, "reduced_form", OUTCOME_GARIMPO)
    rf_other = _single_row(base, "reduced_form", OUTCOME_OTHER)
    ss_garimpo = _single_row(base, "second_stage", OUTCOME_GARIMPO, required=False)

    # ◇ A1: first stage
    a1_ok = _a1_holds(fs)
    label_a1 = A1_STRONG if a1_ok else A1_WEAK

    # ◇ A2: reduced form on garimpo
    rf_g_est = _require_finite(rf_garimpo, "estimate", "A2")
    rf_g_pwcb = _require_finite(rf_garimpo, "p_wcb", "A2")
    rf_g_pbasin = _require_finite(rf_garimpo, "p_basin", "A2")
    a2_sig = rf_g_pwcb < ALPHA_MAIN and rf_g_pbasin < ALPHA_CHECK
    if rf_g_est > 0 and a2_sig:
        label_a2 = A2_POSITIVE
    elif rf_g_est < 0 and a2_sig:
        label_a2 = A2_CONTRADICTS
    else:
        label_a2 = A2_NULL

    # ◇ A3: specificity (reduced form on other malaria)
    rf_o_est = _require_finite(rf_other, "estimate", "A3")
    rf_o_pwcb = _require_finite(rf_other, "p_wcb", "A3")
    same_sign = (rf_o_est * rf_g_est) > 0
    if same_sign and rf_o_pwcb < ALPHA_CHECK:
        label_a3 = A3_NOT_SPECIFIC
    else:
        label_a3 = A3_SPECIFIC

    # ◇ A4: enforcement claim
    p_ar = rf_garimpo.get("p_ar")
    p_ar_wcb = rf_garimpo.get("p_ar_wcb")
    if p_ar is None or not np.isfinite(p_ar):
        p_ar = rf_g_pbasin
    if p_ar_wcb is None or not np.isfinite(p_ar_wcb):
        p_ar_wcb = rf_g_pwcb
    a4_ok = (
        label_a1 == A1_STRONG
        and label_a2 == A2_POSITIVE
        and label_a3 == A3_SPECIFIC
        and ss_garimpo is not None
        and ss_garimpo["estimate"] < 0
        and p_ar < ALPHA_MAIN
        and p_ar_wcb < ALPHA_MAIN
    )
    label_a4 = A4_IDENTIFIED if a4_ok else A4_NOT_IDENTIFIED

    # ◇ A5: robustness specs (any spec other than baseline)
    label_a5 = {}
    if "spec" in table.columns:
        for spec_name in dict.fromkeys(table["spec"]):
            if spec_name == baseline:
                continue
            sub = table[table["spec"] == spec_name]
            sub_fs = _single_row(sub, "first_stage")
            sub_rf = _single_row(sub, "reduced_form", OUTCOME_GARIMPO)
            sub_pwcb = _require_finite(sub_rf, "p_wcb", "A5")
            stands = sub_fs["estimate"] < 0 and sub_rf["estimate"] > 0 and sub_pwcb < ALPHA_CHECK
            label_a5[spec_name] = A5_STANDS if stands else A5_NOT_ROBUST

    return {
        "A1": label_a1,
        "A2": label_a2,
        "A3": label_a3,
        "A4": label_a4,
        "A5": label_a5,
    }
