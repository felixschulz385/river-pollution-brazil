"""Tests for the cloud-cover instrument estimator (lead 3, step 5)."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pyfixest as pf
import pytest

from river_pollution_brazil.analysis.garimpo import cloud_instrument as C

TEST_REPS = 499


def _synthetic_panel(
    n_municipalities=60,
    n_basins=12,
    years=range(2005, 2018),
    first_stage_effect=-1.5,
    true_beta=-0.6,
    confounder_fines=0.8,
    confounder_garimpo=1.0,
    unmeasured_rain_clouds=0.0,
    unmeasured_rain_garimpo=0.0,
    unmeasured_rain_other=0.0,
    seed=2026,
):
    """Synthetic municipality-year panel (60 municipalities in 12 basins, 3 states, 2005-2017).

    Generates PRODES and calendar-year cloud shares, `local_tp`, `ibama_fines_all`,
    `inf_garimpo` and `inf_cases` so outcomes in year t+1 respond to year-t fines with
    structural coefficient `true_beta`, while an unobserved confounder biases OLS.
    """
    rng = np.random.default_rng(seed)
    states = ("13", "15", "51")
    years = list(years)
    n_years = len(years)
    year_index = {year: idx for idx, year in enumerate(years)}

    mun_ids = [f"{states[i % len(states)]}{i:04d}" for i in range(n_municipalities)]
    basins = [f"b{i % n_basins}" for i in range(n_municipalities)]
    gold = [1 if i % 2 == 0 else 0 for i in range(n_municipalities)]
    listed = [1 if i < 6 else 0 for i in range(n_municipalities)]

    # Municipality and state-year fixed effects.
    fe_fines_m = rng.normal(0.0, 0.3, n_municipalities)
    fe_garimpo_m = rng.normal(0.0, 0.3, n_municipalities)
    fe_other_m = rng.normal(0.0, 0.3, n_municipalities)
    fe_fines_st = {(s, y): rng.normal(0.0, 0.2) for s in states for y in years}
    fe_garimpo_st = {(s, y): rng.normal(0.0, 0.2) for s in states for y in years}
    fe_other_st = {(s, y): rng.normal(0.0, 0.2) for s in states for y in years}

    local_tp = np.empty((n_municipalities, n_years))
    cloud_prodes = np.empty((n_municipalities, n_years))
    cloud_cal = np.empty((n_municipalities, n_years))
    confounder = np.empty((n_municipalities, n_years))
    unmeasured_rain = np.empty((n_municipalities, n_years))
    log_fines = np.empty((n_municipalities, n_years))
    log_garimpo = np.full((n_municipalities, n_years), 3.0)
    log_other = np.full((n_municipalities, n_years), 3.0)

    for i in range(n_municipalities):
        state = states[i % len(states)]
        for t, year in enumerate(years):
            rain = 2.0 + rng.normal(0.0, 0.5)
            u = rng.normal(0.0, 1.0)
            w = rng.normal(0.0, 1.0)
            z = np.clip(0.5 + 0.12 * (rain - 2.0) + unmeasured_rain_clouds * w + rng.normal(0.0, 0.2), 0.02, 0.98)
            local_tp[i, t] = rain
            cloud_prodes[i, t] = np.nan if year == 2005 else z
            cloud_cal[i, t] = np.clip(0.9 * z + 0.1 * rng.uniform(0.0, 1.0), 0.02, 0.98)
            confounder[i, t] = u
            unmeasured_rain[i, t] = w
            lf = (
                4.5
                + fe_fines_m[i]
                + fe_fines_st[(state, year)]
                + first_stage_effect * z
                + 0.25 * rain
                + confounder_fines * u
                + rng.normal(0.0, 0.2)
            )
            log_fines[i, t] = max(lf, 0.05)

    for i in range(n_municipalities):
        state = states[i % len(states)]
        for t, year in enumerate(years):
            if year + 1 not in year_index:
                continue
            t_next = year_index[year + 1]
            lg = (
                6.0
                + fe_garimpo_m[i]
                + fe_garimpo_st[(state, year)]
                + true_beta * log_fines[i, t]
                + 0.2 * local_tp[i, t]
                + 0.3 * local_tp[i, t_next]
                + confounder_garimpo * confounder[i, t]
                + unmeasured_rain_garimpo * unmeasured_rain[i, t]
                + rng.normal(0.0, 0.2)
            )
            lo = (
                5.0
                + fe_other_m[i]
                + fe_other_st[(state, year)]
                + 0.2 * local_tp[i, t]
                + 0.35 * local_tp[i, t_next]
                + unmeasured_rain_other * unmeasured_rain[i, t]
                + rng.normal(0.0, 0.2)
            )
            log_garimpo[i, t_next] = max(lg, 0.05)
            log_other[i, t_next] = max(lo, 0.05)

    rows = []
    for i, mun_id in enumerate(mun_ids):
        for t, year in enumerate(years):
            inf_garimpo = float(np.expm1(log_garimpo[i, t]))
            other_malaria = float(np.expm1(log_other[i, t]))
            rows.append(
                {
                    "mun_id": mun_id,
                    "year": year,
                    C.CLUSTER: basins[i],
                    C.INSTRUMENT: cloud_prodes[i, t],
                    C.CALENDAR_INSTRUMENT: cloud_cal[i, t],
                    C.FINES: float(np.expm1(log_fines[i, t])),
                    C.PRECIPITATION: local_tp[i, t],
                    "inf_garimpo": inf_garimpo,
                    "inf_cases": inf_garimpo + other_malaria,
                    "gold_occurrences": gold[i],
                    "priority_list": listed[i] if year >= 2008 else 0,
                    "priority_monitored": 0,
                }
            )
    return pd.DataFrame(rows)


def test_2sls_recovers_true_effect_while_ols_is_biased_and_other_malaria_is_null():
    panel = _synthetic_panel(first_stage_effect=-1.5, true_beta=-0.6, confounder_fines=0.8, confounder_garimpo=1.0)
    data = C.build_estimation_frame(panel)

    assert data["year"].min() == 2006 and data["year"].max() == 2016
    assert len(data) == 60 * 11

    results = C.run_spec(data, reps=TEST_REPS)
    labels = C.rule_labels(results)

    fs = results[results["stage"] == "first_stage"].iloc[0]
    rf_g = results[(results["stage"] == "reduced_form") & (results["outcome"] == C.OUTCOME_GARIMPO)].iloc[0]
    rf_o = results[(results["stage"] == "reduced_form") & (results["outcome"] == C.OUTCOME_OTHER)].iloc[0]
    ss_g = results[(results["stage"] == "second_stage") & (results["outcome"] == C.OUTCOME_GARIMPO)].iloc[0]
    ols_g = C.ols(data, C.OUTCOME_GARIMPO)

    # First stage: clouds lower fines strongly.
    assert fs["estimate"] == pytest.approx(-1.5, abs=0.25)
    assert fs["f_stat"] >= 10.0 and fs["p_wcb"] < 0.05

    # Reduced form: more cloud raises next year's garimpo; null on other malaria.
    assert rf_g["estimate"] == pytest.approx(0.9, abs=0.35)
    assert rf_g["p_wcb"] < 0.05 and rf_g["p_basin"] < 0.10
    assert rf_o["p_wcb"] > 0.10 and rf_o["p_basin"] > 0.10

    # 2SLS recovers the true beta = -0.6 while OLS is biased upward (positive) by the confounder.
    assert ss_g["estimate"] == pytest.approx(-0.6, abs=0.2)
    assert ols_g["estimate"] > 0.0
    assert abs(ols_g["estimate"] - (-0.6)) > 0.5

    # AR test at beta=0 equals reduced form; bounded AR confidence set covers -0.6 and excludes 0.
    assert rf_g["p_ar"] == pytest.approx(rf_g["p_basin"], abs=1e-12)
    assert rf_g["p_ar_wcb"] == pytest.approx(rf_g["p_wcb"], abs=1e-12)
    assert rf_g["ar_bounded"]
    assert rf_g["ar_ci_low"] < -0.6 < rf_g["ar_ci_high"] < 0.0

    # Rule labels A1-A4 all hold.
    assert labels["A1"] == C.A1_STRONG
    assert labels["A2"] == C.A2_POSITIVE
    assert labels["A3"] == C.A3_SPECIFIC
    assert labels["A4"] == C.A4_IDENTIFIED


def test_weak_instrument_gets_weak_label_and_no_second_stage_result():
    panel = _synthetic_panel(first_stage_effect=0.0, true_beta=-0.6, seed=101)
    data = C.build_estimation_frame(panel)

    results = C.run_spec(data, reps=TEST_REPS)
    labels = C.rule_labels(results)

    fs = results[results["stage"] == "first_stage"].iloc[0]
    assert fs["f_stat"] < 10.0
    assert "second_stage" not in set(results["stage"])
    assert labels["A1"] == C.A1_WEAK
    assert labels["A4"] == C.A4_NOT_IDENTIFIED

    # AR test and confidence set are still reported even when the first stage is weak.
    rf_g = results[(results["stage"] == "reduced_form") & (results["outcome"] == C.OUTCOME_GARIMPO)].iloc[0]
    assert np.isfinite(rf_g["p_ar"]) and np.isfinite(rf_g["p_ar_wcb"])
    assert not rf_g["ar_bounded"]


def test_g1_and_g2_checks_raise_on_violations_and_report_imputed_share():
    panel = _synthetic_panel()

    # Missing cloud share in estimation years raises ValueError.
    bad_cloud = panel.copy()
    bad_cloud.loc[(bad_cloud["mun_id"] == bad_cloud["mun_id"].iloc[0]) & (bad_cloud["year"] == 2010), C.INSTRUMENT] = np.nan
    with pytest.raises(ValueError, match="cloud share"):
        C.build_estimation_frame(bad_cloud)

    # Missing fines raises ValueError.
    bad_fines = panel.copy()
    bad_fines.loc[(bad_fines["mun_id"] == bad_fines["mun_id"].iloc[0]) & (bad_fines["year"] == 2012), C.FINES] = np.nan
    with pytest.raises(ValueError, match="IBAMA fines"):
        C.check_g1(bad_fines)

    # One-municipality state x year cell raises ValueError.
    singleton = panel.copy()
    first_mun = singleton["mun_id"].iloc[0]
    singleton.loc[singleton["mun_id"] == first_mun, "mun_id"] = "990001"
    with pytest.raises(ValueError, match="single municipality"):
        C.check_g1(singleton)

    # Missing local_tp in 2017 (year t+1 for t=2016) fails G2.
    bad_tp = panel.copy()
    bad_tp.loc[(bad_tp["mun_id"] == bad_tp["mun_id"].iloc[0]) & (bad_tp["year"] == 2017), C.PRECIPITATION] = np.nan
    with pytest.raises(ValueError, match="G2 failed"):
        C.build_estimation_frame(bad_tp)

    # Imputed-month share is returned per PRODES year when monthly_clouds is given.
    imputed_months = {(2005, 11), (2005, 12), (2006, 2), (2009, 12)}
    monthly = pd.DataFrame(
        [
            {"year": year, "month": month, C.CLOUD_IMPUTED_COLUMN: (year, month) in imputed_months}
            for year in range(2005, 2017)
            for month in range(1, 13)
        ]
    )
    g1 = C.check_g1(panel, monthly_clouds=monthly)
    assert g1["imputed_month_share"].loc[2006] == pytest.approx(3 / 12)
    assert g1["imputed_month_share"].loc[2010] == pytest.approx(1 / 12)
    assert g1["imputed_month_share"].loc[2011] == pytest.approx(0.0)

    data = C.build_estimation_frame(panel, monthly_clouds=monthly)
    assert data.loc[data["year"] == 2006, "imputed_month_share"].iloc[0] == pytest.approx(3 / 12)


def test_rain_confounding_both_clouds_and_other_malaria_flags_not_specific_to_garimpo():
    # Unmeasured rain raises clouds, garimpo malaria and other malaria alike.
    panel = _synthetic_panel(
        first_stage_effect=-1.5,
        true_beta=-0.6,
        unmeasured_rain_clouds=0.25,
        unmeasured_rain_garimpo=0.6,
        unmeasured_rain_other=0.8,
        seed=303,
    )
    data = C.build_estimation_frame(panel)
    results = C.run_spec(data, reps=TEST_REPS)
    labels = C.rule_labels(results)

    assert labels["A1"] == C.A1_STRONG
    assert labels["A2"] == C.A2_POSITIVE
    assert labels["A3"] == C.A3_NOT_SPECIFIC
    assert labels["A4"] == C.A4_NOT_IDENTIFIED


def test_anderson_rubin_grid_matches_direct_pyfixest_and_a5_robustness_labels():
    panel = _synthetic_panel(first_stage_effect=-1.5, true_beta=-0.6, seed=2026)
    data = C.build_estimation_frame(panel)

    # Check AR grid inversion matches direct pyfixest regression at candidate beta_0 values.
    ar = C.anderson_rubin(data, C.OUTCOME_GARIMPO, reps=TEST_REPS)
    for b0 in (ar["ci_low"], ar["ci_high"]):
        check = data.copy()
        check["y_b0"] = check[C.OUTCOME_GARIMPO] - b0 * check[C.ENDOGENOUS]
        fit = pf.feols(
            f"y_b0 ~ {C.INSTRUMENT} + {C.PRECIPITATION} + {C.PRECIPITATION_NEXT} | {C.PRIMARY_FE}",
            data=check,
            vcov={"CRV1": C.CLUSTER},
        )
        assert float(fit.tidy().loc[C.INSTRUMENT, "Pr(>|t|)"]) == pytest.approx(0.05, abs=0.01)

    # Full table with baseline + four A5 robustness checks.
    table = C.run_table(data, reps=TEST_REPS)
    labels = C.rule_labels(table)
    expected_checks = set(C.specs()) - {"baseline"}
    assert set(labels["A5"]) == expected_checks
    assert all(value == C.A5_STANDS for value in labels["A5"].values())


def test_rule_labels_cover_all_decision_branches():
    def _rows(fs_est=-1.0, fs_pwcb=0.01, fs_f=25.0, rfg_est=0.5, rfg_pwcb=0.01, rfg_pbasin=0.02,
              rfo_est=0.05, rfo_pwcb=0.50, ss_est=-0.5, include_ss=True, rob_rfg_est=0.4, rob_rfg_pwcb=0.04):
        rows = [
            {"spec": "baseline", "stage": "first_stage", "outcome": C.ENDOGENOUS,
             "estimate": fs_est, "p_wcb": fs_pwcb, "p_basin": fs_pwcb, "f_stat": fs_f},
            {"spec": "baseline", "stage": "reduced_form", "outcome": C.OUTCOME_GARIMPO,
             "estimate": rfg_est, "p_wcb": rfg_pwcb, "p_basin": rfg_pbasin,
             "p_ar": rfg_pbasin, "p_ar_wcb": rfg_pwcb},
            {"spec": "baseline", "stage": "reduced_form", "outcome": C.OUTCOME_OTHER,
             "estimate": rfo_est, "p_wcb": rfo_pwcb, "p_basin": rfo_pwcb},
        ]
        if include_ss:
            rows.append({"spec": "baseline", "stage": "second_stage", "outcome": C.OUTCOME_GARIMPO,
                         "estimate": ss_est, "p_basin": 0.01, "f_stat": fs_f})
        rows.extend([
            {"spec": "calendar-year cloud share", "stage": "first_stage", "outcome": C.ENDOGENOUS,
             "estimate": -0.9, "p_wcb": 0.02, "p_basin": 0.02, "f_stat": 18.0},
            {"spec": "calendar-year cloud share", "stage": "reduced_form", "outcome": C.OUTCOME_GARIMPO,
             "estimate": rob_rfg_est, "p_wcb": rob_rfg_pwcb, "p_basin": rob_rfg_pwcb},
        ])
        return pd.DataFrame(rows)

    # Wrong-sign first stage is weak even with high F.
    assert C.rule_labels(_rows(fs_est=1.0, fs_f=50.0))["A1"] == C.A1_WEAK
    # Negative significant reduced form contradicts the sign.
    neg = C.rule_labels(_rows(rfg_est=-0.5, rfg_pwcb=0.01, rfg_pbasin=0.02))
    assert neg["A2"] == C.A2_CONTRADICTS and neg["A4"] == C.A4_NOT_IDENTIFIED
    # Cluster-SE p >= 0.10 fails A2 even when bootstrap p < 0.05.
    assert C.rule_labels(_rows(rfg_pwcb=0.03, rfg_pbasin=0.12))["A2"] == C.A2_NULL
    # Significant other malaria with opposite sign does not fail A3.
    opp = C.rule_labels(_rows(rfo_est=-0.4, rfo_pwcb=0.01))
    assert opp["A3"] == C.A3_SPECIFIC and opp["A4"] == C.A4_IDENTIFIED
    # AR p >= 0.05 blocks A4 even when A1-A3 hold.
    assert C.rule_labels(_rows(rfg_pwcb=0.02, rfg_pbasin=0.07))["A4"] == C.A4_NOT_IDENTIFIED
    # Robustness check fails when sign flips or p >= 0.10.
    assert C.rule_labels(_rows(rob_rfg_est=-0.2, rob_rfg_pwcb=0.01))["A5"]["calendar-year cloud share"] == C.A5_NOT_ROBUST
    assert C.rule_labels(_rows(rob_rfg_est=0.4, rob_rfg_pwcb=0.15))["A5"]["calendar-year cloud share"] == C.A5_NOT_ROBUST

