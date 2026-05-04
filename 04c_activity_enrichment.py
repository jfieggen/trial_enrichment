#!/usr/bin/env python3
"""
04c_activity_enrichment.py — REAL-WORLD (observed-HR) activity-enrichment
analysis. Accelerometer-measured physical activity vs all-cause mortality
across CAD prognostic enrichment strata.

Paradigm: observed stratum-specific Cox HRs for high-vs-low MVPA tertile,
fed into the same Schoenfeld log-rank sample-size framework as 03b /
04b / 04d. Cumulative incidence and N/arm helpers come from
_shared_enrichment.py.
"""

# ============================================================================
# Step 0 — Imports and constants
# ============================================================================
import os
import sys
import time as _time
import warnings
import importlib.metadata
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from lifelines import CoxPHFitter

# Shared methodology (KM cumulative incidence + Schoenfeld N/arm + strata)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_enrichment import (
    km_cumulative_incidence,
    n_per_arm_schoenfeld,
    REAL_WORLD_STRATA,
    KM_HORIZON_PRIMARY,
    ADMIN_CENSOR as SHARED_ADMIN_CENSOR,
)

np.random.seed(42)
warnings.filterwarnings("ignore")

_SCRIPT_START = _time.time()

# ── Paths ────────────────────────────────────────────────────────────────────
BASE         = ""
PHENO_DIR    = os.path.join(BASE, "output", "01_phenotypes")
SCORE_DIR    = os.path.join(BASE, "output", "02_scores")
OUT_DIR      = os.path.join(BASE, "output", "04c_activity_enrichment")
FIG_DIR      = os.path.join(OUT_DIR, "figures")
INTER_DIR    = os.path.join(OUT_DIR, "intermediate")

HES_PATH         = ""
SHOWCASE_PATH    = ""
DEATH_PATH       = ""
WITHDRAWALS_PATH = ""

for d in [OUT_DIR, FIG_DIR, INTER_DIR]:
    os.makedirs(d, exist_ok=True)

#  Analysis parameters 
# Administrative censoring is harmonised across the entire pipeline via
# _shared_enrichment.ADMIN_CENSOR (= 2022-05-31, the latest date for which
# HES outcome ascertainment is considered complete).
ADMIN_CENSOR   = SHARED_ADMIN_CENSOR
LANDMARK_DAYS  = 730                           # 2-year landmark
AGE_MIN        = 40
AGE_MAX        = 80
MIN_WEAR_DAYS  = 3      # Category 1011 completeness: require 3 complete days
# Fields 40046-40049 are PROPORTIONS of wear time (0–1), not minutes/day.
# Use 0.10 as the increment (HR per 10 percentage-point change in proportion).
MVPA_INCREMENT  = 0.10   # proportion of wear time
SED_INCREMENT   = 0.10   # proportion of wear time
LIGHT_INCREMENT = 0.10   # proportion of wear time

# CAD ICD-10 patterns (same definition as 01_phenotyping.py)
CAD_ICD10      = [r"^I21", r"^I22", r"^I23", r"^I25"]
CAD_ICD10_EXCL = [r"^I252"]

# Enrichment strata — REAL_WORLD_STRATA (All / 75% / 50% / 25%) shared with
# 04b and 04d; the deeper 10% / 5% strata are reserved for the theoretical
# fixed-HR analysis in 03b.
STRATA = REAL_WORLD_STRATA
SCORE_TYPES = ["PRS", "ProRS", "Combined"]

#  Figure style (matches 04b) 
SCORE_COLORS = {"PRS": "#2166ac", "ProRS": "#d73027", "Combined": "#1a9641"}
plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
})


# Step 1 — Load data
def load_withdrawals():
    wd = pd.read_csv(WITHDRAWALS_PATH, header=None)
    col = wd.columns[0]
    return set(wd[col].astype(str).str.strip())


def load_showcase_fields():
    """
    Read only the columns we need from the large showcase CSV.
    Returns a DataFrame with renamed, typed columns.
    """
    fields = {
        "eid":        "eid",
        "31-0.0":     "sex",
        "34-0.0":     "birth_year",
        "52-0.0":     "birth_month",
        "53-0.0":     "baseline_date",
        "191-0.0":    "date_lost_followup",
        "21000-0.0":  "ethnicity",
        "22189-0.0":  "townsend",
        "20116-0.0":  "smoking",
        "21001-0.0":  "bmi",
        # Comorbidities
        "2443-0.0":   "self_report_diabetes",
        "6150-0.0":   "vascular0",
        "6150-0.1":   "vascular1",
        "6150-0.2":   "vascular2",
        "6150-0.3":   "vascular3",
        # Accelerometer
        "90010-0.0":  "accel_start_date",
        "90015-0.0":  "accel_good_wear",
        "90016-0.0":  "accel_good_calib",
        "90019-0.0":  "accel_wear_hours",
        # Activity exposures
        "40049-0.0":  "mvpa_avg",
        "40048-0.0":  "light_avg",
        "40047-0.0":  "sedentary_avg",
        "40046-0.0":  "sleep_avg",
    }

    raw_cols = list(fields.keys())

    print("  Loading showcase fields…")

    header_df = pd.read_csv(SHOWCASE_PATH, nrows=0)
    all_cols   = header_df.columns.tolist()
    sr_ill_cols = [c for c in all_cols if c.startswith("20002-0.")]
    usecols = ["eid"] + [c for c in raw_cols if c != "eid"] + sr_ill_cols

    df = pd.read_csv(SHOWCASE_PATH, usecols=usecols, low_memory=False)

    # Rename known fields
    rename_map = {k: v for k, v in fields.items() if k != "eid"}
    df.rename(columns=rename_map, inplace=True)

    # Parse dates
    df["baseline_date"]      = pd.to_datetime(df["baseline_date"],      errors="coerce")
    df["date_lost_followup"] = pd.to_datetime(df["date_lost_followup"], errors="coerce")
    df["accel_start_date"]   = pd.to_datetime(df["accel_start_date"],   errors="coerce")

    # Derive sex_binary (1=male) and age at accelerometer
    df["sex_binary"]  = pd.to_numeric(df["sex"], errors="coerce")  # 1=male,0=female in UKB field 31

    # Prevalent CAD self-report from field 6150: value 1 = heart attack
    # Values: 1=Heart attack, 2=Angina, 3=Stroke, 4=High blood pressure, -7/-3=prefer not/NA
    vascular_cols = [c for c in df.columns if c.startswith("vascular")]
    df["sr_cad"] = df[vascular_cols].isin([1, 2]).any(axis=1).astype(int)

    # Prevalent diabetes self-report (field 2443): 1=yes
    df["sr_diabetes"] = (pd.to_numeric(df["self_report_diabetes"], errors="coerce") == 1).astype(int)

    # Prevalent cancer self-report from 20002: codes 1000-1099 range are cancers
    sr_ill_cols_renamed = [c for c in df.columns if c.startswith("20002-")]
    def _has_cancer(row):
        vals = pd.to_numeric(row, errors="coerce").dropna()
        return int(any((v >= 1000) & (v <= 1099) for v in vals))
    if sr_ill_cols_renamed:
        df["sr_cancer_prev"] = df[sr_ill_cols_renamed].apply(_has_cancer, axis=1)
    else:
        df["sr_cancer_prev"] = 0

    # Season of wear (derived from accel_start_date month)
    df["season_wear"] = df["accel_start_date"].dt.month.map(
        lambda m: 0 if m in [12, 1, 2] else       # winter
                  1 if m in [3, 4, 5] else          # spring
                  2 if m in [6, 7, 8] else           # summer
                  3                                   # autumn
    )

    return df


def load_hes():
    print("  Loading HES…")
    hes = pd.read_feather(HES_PATH)
    hes["ICD10"] = hes["ICD10"].astype(str).str.strip()
    hes["date"]  = pd.to_datetime(hes["date"], errors="coerce")
    return hes


def load_deaths():
    print("  Loading death records…")
    d = pd.read_csv(DEATH_PATH, low_memory=False)
    id_col = "participant$eid" if "participant$eid" in d.columns else "eid"
    d = d.rename(columns={id_col: "eid"})
    d["eid"] = pd.to_numeric(d["eid"], errors="coerce")
    d["death_date"] = pd.to_datetime(d["date_of_death"], errors="coerce")
    return (
        d[["eid", "death_date"]]
        .dropna(subset=["eid", "death_date"])
        .groupby("eid")["death_date"].min()
        .reset_index()
    )


def load_scores():
    """Merge ProRS + Combined scores from train/test splits."""
    frames = []
    for sp in ["scores_train.csv", "scores_test.csv"]:
        p = os.path.join(SCORE_DIR, sp)
        if os.path.exists(p):
            frames.append(pd.read_csv(p, low_memory=False))
    if not frames:
        raise FileNotFoundError("No score files found in output/02_scores/")
    sc = pd.concat(frames, ignore_index=True).drop_duplicates("eid")
    return sc


def load_prs():
    p = os.path.join(PHENO_DIR, "prs_values.csv")
    return pd.read_csv(p, low_memory=False)


# ============================================================================
# Step 2 — Cohort construction and eligibility
# ============================================================================
def find_first_hes_cad(hes, eid_series):
    """Return Series: eid → earliest CAD ICD-10 date (NaT if none)."""
    import re
    cad_hes = hes[hes["ICD10"].apply(
        lambda x: any(re.match(p, x) for p in CAD_ICD10)
                  and not any(re.match(p, x) for p in CAD_ICD10_EXCL)
    )].copy()
    first = cad_hes.groupby("eid")["date"].min().reset_index()
    first.columns = ["eid", "first_cad_date_hes"]
    return first


def compute_age_at_accel(df):
    """Age at accelerometer wear start, using birth_year + birth_month."""
    birth_approx = pd.to_datetime(
        df["birth_year"].astype(str) + "-" +
        df["birth_month"].fillna(6).astype(int).astype(str) + "-15",
        errors="coerce"
    )
    return (df["accel_start_date"] - birth_approx).dt.days / 365.25


def build_cohort(showcase, hes, deaths, withdrawn_eids, log_lines):
    """
    Apply eligibility criteria and return analysis cohort.
    Also returns cohort_flow list of dicts for the exclusion cascade.
    """
    flow = []

    sc = showcase.copy()
    flow.append({"step": "Total UKB participants",    "n": len(sc)})

    # Remove withdrawals
    sc = sc[~sc["eid"].astype(str).isin(withdrawn_eids)]
    flow.append({"step": "After withdrawal exclusion", "n": len(sc)})

    # Restrict to those with an accelerometer start date (i.e. participated)
    sc = sc[sc["accel_start_date"].notna()]
    flow.append({"step": "Has accelerometer start date", "n": len(sc)})

    # QC: good wear flag == 1 (Category 1011 field 90015)
    sc = sc[pd.to_numeric(sc["accel_good_wear"], errors="coerce") == 1]
    flow.append({"step": "Passes QC (good_wear == 1)", "n": len(sc)})

    # QC: good calibration flag == 1 (Category 1011 field 90016)
    sc = sc[pd.to_numeric(sc["accel_good_calib"], errors="coerce") == 1]
    flow.append({"step": "Passes QC (good_calib == 1)", "n": len(sc)})

    # Age at accelerometer 40–80
    sc["age_at_accel"] = compute_age_at_accel(sc)
    sc = sc[sc["age_at_accel"].between(AGE_MIN, AGE_MAX)]
    flow.append({"step": f"Age at accel {AGE_MIN}–{AGE_MAX}", "n": len(sc)})

    # Prevalent CAD at t0 (accelerometer date)
    # Use HES: any CAD code with date ≤ accel_start_date
    # Also use self-report at baseline (conservative: any sr_cad = 1)
    cad_first = find_first_hes_cad(hes, sc["eid"])
    sc = sc.merge(cad_first, on="eid", how="left")
    sc["prevalent_cad_hes"] = (
        sc["first_cad_date_hes"].notna() &
        (sc["first_cad_date_hes"] <= sc["accel_start_date"])
    ).astype(int)
    sc["prevalent_cad"] = ((sc["prevalent_cad_hes"] == 1) | (sc["sr_cad"] == 1)).astype(int)
    sc = sc[sc["prevalent_cad"] == 0]
    flow.append({"step": "No prevalent CAD at t0", "n": len(sc)})

    # Merge death dates
    sc = sc.merge(deaths, on="eid", how="left")

    # Compute follow-up censor date (min of death, lost-to-fu, admin censor)
    sc["censor_date"] = sc[["death_date", "date_lost_followup"]].min(axis=1)
    sc["censor_date"] = sc["censor_date"].fillna(ADMIN_CENSOR).clip(upper=ADMIN_CENSOR)

    # All-cause mortality outcome relative to accel_start_date
    sc["acm_event"]  = sc["death_date"].notna().astype(float)
    sc["acm_time_d"] = (sc["censor_date"] - sc["accel_start_date"]).dt.days
    sc = sc[sc["acm_time_d"] > 0]

    # Incident CAD outcome (post-t0)
    sc["incident_cad_date"] = sc["first_cad_date_hes"].where(
        sc["first_cad_date_hes"] > sc["accel_start_date"], other=pd.NaT
    )
    sc["cad_event"]  = sc["incident_cad_date"].notna().astype(float)
    sc["cad_censor"] = sc[["incident_cad_date", "censor_date"]].min(axis=1)
    sc["cad_time_d"] = (sc["cad_censor"] - sc["accel_start_date"]).dt.days

    # Activity exposures — coerce to numeric (fields 40046-40049 are proportions 0-1)
    for col in ["mvpa_avg", "light_avg", "sedentary_avg", "sleep_avg"]:
        sc[col] = pd.to_numeric(sc[col], errors="coerce")

    # Category 1011 completeness: require all four proportion fields present
    # and their sum to be within [0.90, 1.10] (they partition wear time).
    # "No imputation has been carried out" — missing sum indicates incomplete recording.
    sc = sc[sc[["mvpa_avg", "light_avg", "sedentary_avg", "sleep_avg"]].notna().all(axis=1)]
    sc["_prop_sum"] = sc["mvpa_avg"] + sc["light_avg"] + sc["sedentary_avg"] + sc["sleep_avg"]
    sc = sc[sc["_prop_sum"].between(0.90, 1.10)]
    sc = sc.drop(columns=["_prop_sum"])
    flow.append({"step": "Activity proportions complete, sum ∈ [0.90, 1.10]", "n": len(sc)})

    # Covariates
    sc["bmi"]      = pd.to_numeric(sc["bmi"],      errors="coerce")
    sc["smoking"]  = pd.to_numeric(sc["smoking"],  errors="coerce")
    sc["townsend"] = pd.to_numeric(sc["townsend"], errors="coerce")
    sc["ethnicity"]= pd.to_numeric(sc["ethnicity"],errors="coerce")

    return sc, flow


def merge_scores(cohort, prs, scores):
    """Attach PRS_CAD, ProRS_CAD, Combined_CAD; drop rows missing any score."""
    # Drop PRS columns from scores to avoid collision
    scores_clean = scores.drop(
        columns=[c for c in scores.columns if c.startswith("PRS_")], errors="ignore"
    )
    df = cohort.merge(prs[["eid", "PRS_CAD"]], on="eid", how="left")
    df = df.merge(scores_clean[["eid", "ProRS_CAD", "Combined_CAD"]], on="eid", how="left")
    return df


def apply_landmark(df, landmark_days, flow):
    """
    Landmark analysis: exclude participants who die within landmark_days of t0.
    Reset time zero to landmark date.
    """
    pre_lm = len(df)
    # Exclude deaths within landmark window
    died_early = (df["death_date"].notna() &
                  ((df["death_date"] - df["accel_start_date"]).dt.days <= landmark_days))
    df = df[~died_early].copy()
    flow.append({"step": f"Survives {landmark_days//365}-year landmark", "n": len(df)})

    # Reset time: subtract landmark from all times
    df["acm_time_yr"]  = (df["acm_time_d"] - landmark_days) / 365.25
    df["cad_time_yr"]  = (df["cad_time_d"] - landmark_days) / 365.25
    df = df[df["acm_time_yr"] > 0]

    # Re-check events: deaths before landmark already excluded; events within
    # landmark window for CAD become prevalent (exclude)
    cad_before_lm = (df["incident_cad_date"].notna() &
                     ((df["incident_cad_date"] - df["accel_start_date"]).dt.days <= landmark_days))
    df.loc[cad_before_lm, "cad_event"] = 0.0
    df.loc[df["cad_time_yr"] <= 0, "cad_time_yr"] = np.nan

    return df, flow



# Step 3 — Score standardisation and enrichment strata

def standardise_scores(df):
    """Z-score PRS/ProRS/Combined within the analysis cohort."""
    for col in ["PRS_CAD", "ProRS_CAD", "Combined_CAD"]:
        if col in df.columns:
            mu = df[col].mean()
            sd = df[col].std() or 1.0
            df[col] = (df[col] - mu) / sd
    return df


def assign_mvpa_tertiles(df):
    """Assign MVPA tertiles (seeded for tie-breaking)."""
    df["mvpa_tertile"] = pd.qcut(
        df["mvpa_avg"], q=3, labels=["Low", "Mid", "High"], duplicates="drop"
    )
    return df


def assign_light_tertiles(df):
    df["light_tertile"] = pd.qcut(
        df["light_avg"], q=3, labels=["Low", "Mid", "High"], duplicates="drop"
    )
    return df


def assign_sed_tertiles(df):
    df["sed_tertile"] = pd.qcut(
        df["sedentary_avg"], q=3, labels=["Low", "Mid", "High"], duplicates="drop"
    )
    return df


def get_stratum(df, score_col, q_lower):
    """Return subset of df where score_col >= quantile q_lower."""
    if q_lower == 0.0:
        return df.copy()
    thr = df[score_col].quantile(q_lower)
    return df[df[score_col] >= thr].copy()



# Step 4 — Cox modelling

COVARIATES = ["age_at_accel", "sex_binary", "ethnicity", "townsend",
              "smoking", "bmi", "sr_diabetes", "season_wear", "sleep_avg"]

# Remove bmi, sr_diabetes, and sleep_avg to prevent over-adjustment/mediation
COVARIATES = ["age_at_accel", "sex_binary", "season_wear"]


def _available_covars(df):
    return [c for c in COVARIATES if c in df.columns and df[c].notna().sum() > 100]


def cox_per_increment(df, time_col, event_col, exposure_col, increment,
                      extra_covars=None):
    """
    Fit Cox model: HR per `increment` units of continuous exposure.
    Returns dict or None.
    """
    covars = _available_covars(df)
    if extra_covars:
        covars = [c for c in covars if c not in extra_covars] + extra_covars
    all_cols = [time_col, event_col, exposure_col] + covars
    sub = df[[c for c in all_cols if c in df.columns]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    if len(sub) < 100 or int(sub[event_col].sum()) < 10:
        return None

    # Scale exposure so coefficient = HR per `increment`
    sub["exp_scaled"] = sub[exposure_col] / increment
    formula_terms = ["exp_scaled"] + covars
    formula = " + ".join(formula_terms)
    try:
        cph = CoxPHFitter()
        cph.fit(sub[[time_col, event_col] + formula_terms],
                duration_col=time_col, event_col=event_col, formula=formula)
        ci = cph.confidence_intervals_.loc["exp_scaled"]
        # Schoenfeld residual test
        ph_pval = np.nan
        try:
            ph = cph.check_assumptions(sub[[time_col, event_col] + formula_terms],
                                        p_value_threshold=1.0, show_plots=False,
                                        advice=False)
        except Exception:
            pass
        return {
            "n":          len(sub),
            "events":     int(sub[event_col].sum()),
            "person_years": round(sub[time_col].sum(), 2),
            "hr":         float(cph.hazard_ratios_["exp_scaled"]),
            "ci_lower":   float(np.exp(ci.iloc[0])),
            "ci_upper":   float(np.exp(ci.iloc[1])),
            "p_value":    float(cph.summary.loc["exp_scaled", "p"]),
        }
    except Exception as e:
        return None


def cox_tertile_contrast(df, time_col, event_col, tertile_col,
                         ref_level="Low", contrast_level="High"):
    """
    Fit Cox model with tertile as categorical (ref = Low).
    Returns dict for the requested contrast or None.
    """
    covars = _available_covars(df)
    sub = df[[c for c in [time_col, event_col, tertile_col] + covars
              if c in df.columns]].dropna().copy()
    sub = sub[sub[time_col] > 0]

    # Encode tertile dummies
    sub["mid_vs_low"]  = (sub[tertile_col].astype(str) == "Mid").astype(float)
    sub["high_vs_low"] = (sub[tertile_col].astype(str) == "High").astype(float)

    if len(sub) < 100 or int(sub[event_col].sum()) < 10:
        return None
    if int((sub[tertile_col].astype(str) == contrast_level).sum()) < 5:
        return None

    dummy_col = "high_vs_low" if contrast_level == "High" else "mid_vs_low"
    formula_terms = ["mid_vs_low", "high_vs_low"] + covars
    formula = " + ".join(formula_terms)
    try:
        cph = CoxPHFitter()
        cph.fit(sub[[time_col, event_col] + formula_terms],
                duration_col=time_col, event_col=event_col, formula=formula)
        ci = cph.confidence_intervals_.loc[dummy_col]
        return {
            "n":        len(sub),
            "events":   int(sub[event_col].sum()),
            "hr":       float(cph.hazard_ratios_[dummy_col]),
            "ci_lower": float(np.exp(ci.iloc[0])),
            "ci_upper": float(np.exp(ci.iloc[1])),
            "p_value":  float(cph.summary.loc[dummy_col, "p"]),
        }
    except Exception:
        return None


def schoenfeld_pvalue(df, time_col, event_col, exposure_col, increment):
    """Return Schoenfeld residual p-value for the scaled exposure term."""
    covars = _available_covars(df)
    all_cols = [time_col, event_col, exposure_col] + covars
    sub = df[[c for c in all_cols if c in df.columns]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    if len(sub) < 100 or int(sub[event_col].sum()) < 10:
        return np.nan
    sub["exp_scaled"] = sub[exposure_col] / increment
    formula_terms = ["exp_scaled"] + covars
    formula = " + ".join(formula_terms)
    try:
        cph = CoxPHFitter()
        cph.fit(sub[[time_col, event_col] + formula_terms],
                duration_col=time_col, event_col=event_col, formula=formula)
        # lifelines returns test_assumptions as a dataframe; access p for exp_scaled
        from lifelines.statistics import proportional_hazard_test
        results = proportional_hazard_test(cph,
                    sub[[time_col, event_col] + formula_terms],
                    time_transform="rank")
        row = results.summary[results.summary.index == "exp_scaled"]
        if not row.empty:
            return float(row["p"].values[0])
    except Exception:
        pass
    return np.nan


# ============================================================================
# Step 5 — Run all models across strata
# ============================================================================
def run_continuous_models(df, time_col, event_col, exposure_col, increment,
                          score_col_map, label):
    """
    For each score type × stratum, fit the per-increment Cox model.
    Returns list of result dicts.
    """
    rows = []
    for score_label, score_col in score_col_map.items():
        if score_col not in df.columns:
            continue
        sv = df[df[score_col].notna()].copy()
        for stratum_label, q in STRATA:
            stratum = get_stratum(sv, score_col, q)
            if len(stratum) < 50:
                continue
            res = cox_per_increment(stratum, time_col, event_col,
                                    exposure_col, increment)
            if res is None:
                continue
            rows.append({
                "score":    score_label,
                "stratum":  stratum_label,
                "exposure": label,
                "increment": increment,
                **res,
            })
    return rows


def run_tertile_models(df, time_col, event_col, tertile_col,
                       score_col_map):
    """
    For each score × stratum, fit Cox with tertile contrast (mid vs low, high vs low).
    Returns list of result dicts.
    """
    rows = []
    for score_label, score_col in score_col_map.items():
        if score_col not in df.columns:
            continue
        sv = df[df[score_col].notna() & df[tertile_col].notna()].copy()
        for stratum_label, q in STRATA:
            stratum = get_stratum(sv, score_col, q)
            for contrast in ["Mid", "High"]:
                res = cox_tertile_contrast(stratum, time_col, event_col,
                                           tertile_col, ref_level="Low",
                                           contrast_level=contrast)
                if res is None:
                    continue
                rows.append({
                    "score":    score_label,
                    "stratum":  stratum_label,
                    "contrast": f"{contrast.lower()}_vs_low",
                    **res,
                })
    return rows


def compute_activity_arm_risks(df, time_col, event_col, tertile_col,
                               score_col_map, horizon=KM_HORIZON_PRIMARY):
    """
    KM cumulative incidence at `horizon` years for high/low MVPA tertile arms
    within each score × stratum. Uses the shared km_cumulative_incidence
    helper (caps at min(horizon, max observed follow-up)) so the estimate is
    computed identically here, in 04b carriers, and in 04d treated/control.
    """
    rows = []
    for score_label, score_col in score_col_map.items():
        if score_col not in df.columns:
            continue
        sv = df[df[score_col].notna() & df[tertile_col].notna()].copy()
        for stratum_label, q in STRATA:
            stratum = get_stratum(sv, score_col, q)
            for arm_name, arm_val in [("high", "High"), ("low", "Low")]:
                arm = stratum[stratum[tertile_col].astype(str) == arm_val].copy()
                arm = arm.dropna(subset=[time_col, event_col])
                arm = arm[arm[time_col] > 0]
                n       = len(arm)
                events  = int(arm[event_col].sum()) if n > 0 else 0
                py      = float(arm[time_col].sum()) if n > 0 else 0.0
                cum_inc = km_cumulative_incidence(
                    arm[time_col], arm[event_col], horizon
                )
                rows.append({
                    "score":        score_label,
                    "stratum":      stratum_label,
                    "arm":          arm_name,
                    "n":            n,
                    "events":       events,
                    "person_years": round(py, 2),
                    "cum_inc_10yr": round(cum_inc, 6) if pd.notna(cum_inc) else np.nan,
                })
    return pd.DataFrame(rows)


def run_ph_checks(df, score_col_map):
    """Schoenfeld test for MVPA term in each score x All stratum model."""
    rows = []
    for score_label, score_col in score_col_map.items():
        if score_col not in df.columns:
            continue
        sv = df[df[score_col].notna()].copy()
        p = schoenfeld_pvalue(sv, "acm_time_yr", "acm_event", "mvpa_avg", MVPA_INCREMENT)
        rows.append({"score": score_label, "stratum": "All",
                     "term": "mvpa_avg", "schoenfeld_p": p,
                     "ph_violated": int(pd.notna(p) and p < 0.01)})
    return rows


# ============================================================================
# Step 6 — Descriptive tables
# ============================================================================
def make_table1(df):
    """Table 1 stratified by MVPA tertile."""
    rows = []
    for tert in ["Low", "Mid", "High"]:
        g = df[df["mvpa_tertile"].astype(str) == tert]
        rows.append({
            "mvpa_tertile":          tert,
            "n":                     len(g),
            "pct_female":            round(100 * (1 - g["sex_binary"].mean()), 1) if g["sex_binary"].notna().any() else np.nan,
            "age_mean":              round(g["age_at_accel"].mean(), 1),
            "age_sd":                round(g["age_at_accel"].std(), 1),
            "bmi_mean":              round(g["bmi"].mean(), 1),
            "bmi_sd":                round(g["bmi"].std(), 1),
            "townsend_mean":         round(g["townsend"].mean(), 2),
            "mvpa_median":           round(g["mvpa_avg"].median(), 1),
            "mvpa_q25":              round(g["mvpa_avg"].quantile(0.25), 1),
            "mvpa_q75":              round(g["mvpa_avg"].quantile(0.75), 1),
            "light_median":          round(g["light_avg"].median(), 1),
            "sedentary_median":      round(g["sedentary_avg"].median(), 1),
            "pct_current_smoker":    round(100 * (g["smoking"] == 2).mean(), 1),
            "pct_diabetes":          round(100 * g["sr_diabetes"].mean(), 1),
            "acm_events":            int(g["acm_event"].sum()),
            "acm_events_pct":        round(100 * g["acm_event"].mean(), 2),
            "person_years":          round(g["acm_time_yr"].sum(), 1),
        })
    return pd.DataFrame(rows)


def make_strata_descriptives(df, score_col_map):
    """n, events, person-years, median MVPA by score × stratum."""
    rows = []
    for score_label, score_col in score_col_map.items():
        if score_col not in df.columns:
            continue
        sv = df[df[score_col].notna()].copy()
        for stratum_label, q in STRATA:
            stratum = get_stratum(sv, score_col, q)
            rows.append({
                "score":          score_label,
                "stratum":        stratum_label,
                "n":              len(stratum),
                "acm_events":     int(stratum["acm_event"].sum()),
                "person_years":   round(stratum["acm_time_yr"].sum(), 1),
                "mvpa_median":    round(stratum["mvpa_avg"].median(), 1),
                "mvpa_q25":       round(stratum["mvpa_avg"].quantile(0.25), 1),
                "mvpa_q75":       round(stratum["mvpa_avg"].quantile(0.75), 1),
                "underpowered":   int(stratum["acm_event"].sum() < 50),
            })
    return pd.DataFrame(rows)


# ============================================================================
# Step 7 — Sanity checks
# ============================================================================
def sanity_checks(df, log):
    ok = True

    # Check 1: MVPA distribution (field 40049 is proportion of wear time, 0–1)
    # The distribution is zero-inflated (many sedentary participants have 0 MVPA);
    # check the mean, which should be in the 0.5–15% range for a general population.
    mn  = df["mvpa_avg"].mean()
    sd  = df["mvpa_avg"].std()
    q75 = df["mvpa_avg"].quantile(0.75)
    log.append(
        f"SANITY CHECK 1 — MVPA proportion: mean={mn:.4f}, sd={sd:.4f}, "
        f"q75={q75:.4f} (proportion of wear time; zero-inflation is expected)"
    )
    if not (0.003 <= mn <= 0.25):
        log.append("  WARNING: MVPA mean outside expected range (0.003-0.25). Check field coding.")
        print("  WARNING: MVPA mean proportion outside expected range — investigate")
        ok = False
    else:
        log.append("  PASS")

    # Check 2: Overall MVPA → mortality HR (high vs low tertile)
    df2 = assign_mvpa_tertiles(df.copy())
    res = cox_tertile_contrast(df2, "acm_time_yr", "acm_event", "mvpa_tertile",
                               ref_level="Low", contrast_level="High")
    if res:
        hr = res["hr"]
        log.append(f"SANITY CHECK 2 — Overall MVPA high-vs-low HR={hr:.3f} (expect 0.50-0.70)")
        if not (0.35 <= hr <= 0.85):
            log.append("  WARNING: HR outside expected 0.35-0.85 range. Check sign/coding.")
            print(f"  WARNING: Overall MVPA→mortality HR={hr:.3f} outside expected range")
            ok = False
        else:
            log.append("  PASS")
    else:
        log.append("SANITY CHECK 2 — Could not fit overall model")

    # Check 3: Cohort size
    n_accel = len(df)
    log.append(f"SANITY CHECK 3 — Landmark cohort size: N={n_accel:,}")
    print(f"  Landmark cohort: N={n_accel:,} (expect ~30-95k with valid accel+scores)")
    if n_accel < 5000:
        log.append("  WARNING: Cohort smaller than expected — check eligibility")
        ok = False
    else:
        log.append("  PASS")

    return ok


# ============================================================================
# Step 8 — Figures
# ============================================================================
STRATUM_ORDER  = ["All", "Top 75%", "Top 50%", "Top 25%"]
STRATUM_X      = {s: i for i, s in enumerate(STRATUM_ORDER)}
STRATUM_XLABELS = ["All", "Top\n75%", "Top\n50%", "Top\n25%"]


def _forest_row(ax, results_df, score_types, y_offset=0):
    """
    Plot horizontal forest plot from a results DataFrame.
    results_df must have: score, stratum, hr, ci_lower, ci_upper.
    Returns (y_ticks, y_labels).
    """
    n_st = len(score_types)
    y_ticks, y_labels = [], []

    for s_idx, stratum in enumerate(STRATUM_ORDER):
        for st_idx, st in enumerate(score_types):
            row = results_df[
                (results_df["score"] == st) & (results_df["stratum"] == stratum)
            ]
            if row.empty:
                continue
            hr = float(row["hr"].values[0])
            lo = float(row["ci_lower"].values[0])
            hi = float(row["ci_upper"].values[0])
            n_events = int(row["events"].values[0]) if "events" in row.columns else None
            y = y_offset + s_idx * (n_st + 1) + st_idx

            lw = 1.6
            alpha = 1.0
            if n_events is not None and n_events < 50:
                lw = 0.8
                alpha = 0.45  # grey-out underpowered cells

            ax.plot([lo, hi], [y, y], color=SCORE_COLORS[st], lw=lw, alpha=alpha)
            ax.scatter(hr, y, color=SCORE_COLORS[st], s=35, zorder=3, alpha=alpha)
            if n_events is not None and n_events < 50:
                ax.scatter(hr, y, color=SCORE_COLORS[st], s=35, zorder=3,
                           marker="o", edgecolors="grey", facecolors="none", alpha=0.7)

            if st_idx == 0:
                y_ticks.append(y + (n_st - 1) / 2.0)
                y_labels.append(stratum)

    ax.axvline(1.0, ls="--", lw=0.8, color="#999999")
    xlim = ax.get_xlim()
    right = max(xlim[1], 1.05)
    ax.axvspan(1.0, right, color="#fee8e8", alpha=0.35, zorder=0)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.grid(axis="x", alpha=0.2, lw=0.5)
    return y_ticks, y_labels


def generate_fig6(top_df, bot_df, score_types, out_dir, fig_dir):
    """
    Two-row figure:
      Row 0 — HR per 30 min/day MVPA (continuous, per increment)
      Row 1 — HR for high-vs-low MVPA tertile
    One column per score type (PRS / ProRS / Combined).
    """
    n_col = len(score_types)
    fig, axes = plt.subplots(
        2, n_col,
        figsize=(4.5 * n_col, 8.5),
        gridspec_kw={"height_ratios": [1, 1], "hspace": 0.50},
    )
    if n_col == 1:
        axes = axes.reshape(2, 1)

    row_titles = [
        "HR per 10pp MVPA proportion (continuous)",
        "HR: High vs Low MVPA tertile",
    ]

    for col, st in enumerate(score_types):
        for row_idx, (result_df, title_suffix) in enumerate([
            (top_df[top_df["score"] == st], row_titles[0]),
            (bot_df[(bot_df["score"] == st) & (bot_df["contrast"] == "high_vs_low")], row_titles[1]),
        ]):
            ax = axes[row_idx][col]
            if result_df.empty:
                ax.set_visible(False)
                continue

            _forest_row(ax, result_df.assign(score=st), [st])
            ax.set_xlabel("Hazard ratio", fontsize=8)
            if col == 0:
                ax.set_title(f"{title_suffix}\n({st})", pad=4, fontsize=9)
            else:
                ax.set_title(f"({st})", pad=4, fontsize=9)

    # Score colour legend (top)
    score_handles = [mpatches.Patch(color=SCORE_COLORS[st], label=st)
                     for st in score_types]
    fig.legend(handles=score_handles, loc="upper center", ncol=n_col,
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))

    # Note on greyed-out cells
    grey_handle = Line2D([0], [0], color="grey", lw=0.8, alpha=0.45,
                         label="<50 events (underpowered)")
    fig.legend(handles=[grey_handle], loc="lower center", frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.02))

    fig.suptitle(
        "Physical activity-mortality association across CAD enrichment strata\n"
        "Pink shading = null or harmful zone (HR ≥ 1). "
        "Faded markers = <50 events.",
        fontsize=9.5, y=1.05,
    )
    fig.tight_layout(rect=[0, 0.03, 1, 0.97])

    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig6_activity_enrichment.{ext}"),
                    bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig6_activity_enrichment")


# ============================================================================
# Step 9 — Cohort flow diagram
# ============================================================================
def plot_flow_diagram(flow, fig_dir):
    fig, ax = plt.subplots(figsize=(7, len(flow) * 0.85 + 1))
    ax.axis("off")
    y = len(flow)
    box_w, box_h = 0.80, 0.55
    x = 0.1

    for i, row in enumerate(flow):
        yi = y - i
        rect = mpatches.FancyBboxPatch(
            (x, yi - box_h / 2), box_w, box_h,
            boxstyle="round,pad=0.05", linewidth=1,
            edgecolor="#2166ac", facecolor="#e8f4fd"
        )
        ax.add_patch(rect)
        ax.text(x + box_w / 2, yi,
                f"{row['step']}\n(N={row['n']:,})",
                ha="center", va="center", fontsize=8.5, wrap=True)
        if i < len(flow) - 1:
            ax.annotate("", xy=(x + box_w / 2, yi - box_h / 2 - 0.02),
                        xytext=(x + box_w / 2, yi - box_h / 2),
                        arrowprops=dict(arrowstyle="->", color="#555555", lw=1.2))

    ax.set_xlim(0, 1)
    ax.set_ylim(0, y + 1)
    ax.set_title("Cohort flow — accelerometer physical activity analysis", fontsize=10)
    fig.tight_layout()
    fig.savefig(os.path.join(fig_dir, "cohort_flow_diagram.png"),
                bbox_inches="tight", dpi=200)
    plt.close(fig)
    print("  Saved cohort_flow_diagram.png")


# ============================================================================
# Main entry point
# ============================================================================
def main():
    print("=" * 70)
    print("STEP 4c: ACTIVITY ENRICHMENT ANALYSIS (physical activity → mortality)")
    print("=" * 70)

    log = []
    log.append(f"Script: 04c_activity_enrichment.py")
    log.append(f"Run date: {pd.Timestamp.now()}")

    # Package versions
    for pkg in ["pandas", "numpy", "lifelines", "matplotlib"]:
        try:
            v = importlib.metadata.version(pkg)
        except Exception:
            v = "unknown"
        log.append(f"  {pkg}=={v}")
    log.append(f"Random seed: 42")
    log.append("")

    # ── Load data ─────────────────────────────────────────────────────────────
    print("\n[1] Loading data…")
    withdrawn = load_withdrawals()
    log.append(f"Withdrawals: {len(withdrawn):,}")

    showcase = load_showcase_fields()
    log.append(f"Showcase loaded: {len(showcase):,} rows")

    hes    = load_hes()
    deaths = load_deaths()
    prs    = load_prs()
    scores = load_scores()

    log.append(f"HES records: {len(hes):,}")
    log.append(f"Death records: {len(deaths):,}")
    log.append(f"PRS rows: {len(prs):,}")
    log.append(f"ProRS/Combined rows: {len(scores):,}")

    # ── Build cohort ──────────────────────────────────────────────────────────
    print("\n[2] Building eligibility cohort…")
    cohort, flow = build_cohort(showcase, hes, deaths, withdrawn, log_lines=[])
    log.append("")
    for f in flow:
        log.append(f"  {f['step']}: N={f['n']:,}")

    # Merge scores
    cohort = merge_scores(cohort, prs, scores)

    scores_available = cohort[["PRS_CAD", "ProRS_CAD", "Combined_CAD"]].notna().all(axis=1)
    cohort_scores = cohort[scores_available].copy()
    flow.append({"step": "All scores available", "n": len(cohort_scores)})
    log.append(f"  All scores available: N={len(cohort_scores):,}")

    # Save pre-landmark cohort
    cohort_scores.reset_index(drop=True).to_feather(
        os.path.join(INTER_DIR, "cohort_accel.feather")
    )

    # ── Landmark ──────────────────────────────────────────────────────────────
    print(f"\n[3] Applying {LANDMARK_DAYS}-day landmark…")
    cohort_lm, flow = apply_landmark(cohort_scores, LANDMARK_DAYS, flow)
    log.append(f"  After landmark: N={len(cohort_lm):,}")

    # Standardise scores within analysis cohort
    cohort_lm = standardise_scores(cohort_lm)

    # Assign tertiles
    cohort_lm = assign_mvpa_tertiles(cohort_lm)
    cohort_lm = assign_light_tertiles(cohort_lm)
    cohort_lm = assign_sed_tertiles(cohort_lm)

    cohort_lm.reset_index(drop=True).to_feather(
        os.path.join(INTER_DIR, "cohort_landmark.feather")
    )

    # ── Sanity checks ─────────────────────────────────────────────────────────
    print("\n[4] Sanity checks…")
    ok = sanity_checks(cohort_lm, log)
    if not ok:
        print("  !! Some sanity checks failed — review analysis_log.txt before proceeding")

    # Print per-stratum cell counts
    score_col_map = {
        "PRS":      "PRS_CAD",
        "ProRS":    "ProRS_CAD",
        "Combined": "Combined_CAD",
    }
    print("\n  Per-stratum event counts:")
    for score_label, score_col in score_col_map.items():
        if score_col not in cohort_lm.columns:
            continue
        sv = cohort_lm[cohort_lm[score_col].notna()]
        for sl, q in STRATA:
            s = get_stratum(sv, score_col, q)
            n_ev = int(s["acm_event"].sum())
            flag = " *** UNDERPOWERED" if n_ev < 50 else ""
            print(f"    {score_label} {sl}: N={len(s):,}, events={n_ev}{flag}")
    log.append("")

    # ── Cox models ────────────────────────────────────────────────────────────
    print("\n[5] Fitting Cox models…")

    # Main: high-vs-low MVPA tertile → all-cause mortality
    # This is the single parameterisation used throughout (forest plot + N-per-arm).
    print("  Main: MVPA tertile (high vs low) → all-cause mortality")
    bot_rows = run_tertile_models(
        cohort_lm, "acm_time_yr", "acm_event", "mvpa_tertile", score_col_map
    )
    bot_df = pd.DataFrame(bot_rows)
    if not bot_df.empty:
        bot_df.to_csv(os.path.join(OUT_DIR, "fig6_bottom_row_source.csv"), index=False)
        print(f"    Saved fig6_bottom_row_source.csv ({len(bot_df)} rows)")

    # fig6_top_row_source.csv: high-vs-low contrast only — used by 05_combined_figure.py
    top_df = bot_df[bot_df["contrast"] == "high_vs_low"].copy() if not bot_df.empty else pd.DataFrame()
    if not top_df.empty:
        top_df.to_csv(os.path.join(OUT_DIR, "fig6_top_row_source.csv"), index=False)
        print(f"    Saved fig6_top_row_source.csv ({len(top_df)} rows, high-vs-low tertile)")

    # Secondary: continuous MVPA per 10 percentage-point — supplement only
    print("  Secondary: continuous MVPA per 10pp → all-cause mortality")
    cont_rows = run_continuous_models(
        cohort_lm, "acm_time_yr", "acm_event", "mvpa_avg", MVPA_INCREMENT,
        score_col_map, label="mvpa"
    )
    cont_df = pd.DataFrame(cont_rows)
    if not cont_df.empty:
        cont_df.to_csv(os.path.join(OUT_DIR, "fig6_continuous_mvpa.csv"), index=False)
        print(f"    Saved fig6_continuous_mvpa.csv ({len(cont_df)} rows, supplement only)")

    # Arm-level absolute risks for MVPA tertiles (used by 05_figure_5.py N-per-arm)
    print("  Arm absolute risks (high/low MVPA) → activity_arms.csv")
    arm_df = compute_activity_arm_risks(
        cohort_lm, "acm_time_yr", "acm_event", "mvpa_tertile", score_col_map
    )
    arm_df.to_csv(os.path.join(OUT_DIR, "activity_arms.csv"), index=False)
    print(f"    Saved activity_arms.csv ({len(arm_df)} rows)")

    # Secondary: sedentary (per 60 min/day)
    print("  Secondary: sedentary → all-cause mortality")
    sed_rows = run_continuous_models(
        cohort_lm, "acm_time_yr", "acm_event", "sedentary_avg", SED_INCREMENT,
        score_col_map, label="sedentary"
    )
    pd.DataFrame(sed_rows).to_csv(
        os.path.join(OUT_DIR, "fig6_secondary_sedentary.csv"), index=False
    )

    # Secondary: light activity (per 30 min/day)
    print("  Secondary: light activity → all-cause mortality")
    light_rows = run_continuous_models(
        cohort_lm, "acm_time_yr", "acm_event", "light_avg", LIGHT_INCREMENT,
        score_col_map, label="light"
    )
    pd.DataFrame(light_rows).to_csv(
        os.path.join(OUT_DIR, "fig6_secondary_light.csv"), index=False
    )

    # Sensitivity: incident CAD outcome
    print("  Sensitivity: MVPA → incident CAD")
    cad_lm = cohort_lm[cohort_lm["cad_time_yr"].notna() & (cohort_lm["cad_time_yr"] > 0)].copy()
    cad_rows = run_continuous_models(
        cad_lm, "cad_time_yr", "cad_event", "mvpa_avg", MVPA_INCREMENT,
        score_col_map, label="mvpa_cad_outcome"
    )
    pd.DataFrame(cad_rows).to_csv(
        os.path.join(OUT_DIR, "fig6_cad_outcome.csv"), index=False
    )

    # PH assumption checks
    print("  Proportional hazards checks…")
    ph_rows = run_ph_checks(cohort_lm, score_col_map)
    ph_df = pd.DataFrame(ph_rows)
    ph_df.to_csv(os.path.join(OUT_DIR, "proportional_hazards_check.csv"), index=False)
    for _, r in ph_df.iterrows():
        if r.get("ph_violated", 0) == 1:
            msg = f"    PH VIOLATION: {r['score']} MVPA term p={r['schoenfeld_p']:.4f}"
            print(msg)
            log.append(msg)

    # ── Descriptive tables ────────────────────────────────────────────────────
    print("\n[6] Descriptive tables…")
    t1 = make_table1(cohort_lm)
    t1.to_csv(os.path.join(OUT_DIR, "table1_by_mvpa_tertile.csv"), index=False)
    print("  Saved table1_by_mvpa_tertile.csv")

    strata_desc = make_strata_descriptives(cohort_lm, score_col_map)
    strata_desc.to_csv(os.path.join(OUT_DIR, "table_strata_descriptives.csv"), index=False)
    print("  Saved table_strata_descriptives.csv")

    # Cohort flow
    flow_df = pd.DataFrame(flow)
    flow_df.to_csv(os.path.join(OUT_DIR, "cohort_flow.csv"), index=False)
    print("  Saved cohort_flow.csv")

    # ── Figures ───────────────────────────────────────────────────────────────
    print("\n[7] Generating figures…")

    score_types_avail = [st for st in SCORE_TYPES
                         if not top_df.empty and st in top_df["score"].unique()]
    if not score_types_avail:
        score_types_avail = SCORE_TYPES

    # fig6: Row 0 = continuous HR per 10pp (supplement context),
    #         Row 1 = tertile high-vs-low
    cont_plot = cont_df.copy() if not cont_df.empty else pd.DataFrame()
    if not cont_plot.empty and not bot_df.empty:
        generate_fig6(cont_plot, bot_df, score_types_avail, OUT_DIR, FIG_DIR)
    elif not top_df.empty and not bot_df.empty:
        generate_fig6(top_df, bot_df, score_types_avail, OUT_DIR, FIG_DIR)
    else:
        print("  Insufficient results for fig6 — skipping")

    plot_flow_diagram(flow, FIG_DIR)

    # ── Write-up placeholder ──────────────────────────────────────────────────
    # (RESULTS_NOTES.md written by post-processing once we have real numbers)

    # ── Log ──────────────────────────────────────────────────────────────────
    elapsed = round(_time.time() - _SCRIPT_START, 1)
    log.append(f"\nRuntime: {elapsed}s")
    with open(os.path.join(OUT_DIR, "analysis_log.txt"), "w") as f:
        f.write("\n".join(log))
    print(f"\nDone — elapsed {elapsed}s")
    print(f"Outputs in: {OUT_DIR}")


if __name__ == "__main__":
    main()
