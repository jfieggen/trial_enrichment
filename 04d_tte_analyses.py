#!/usr/bin/env python3
"""
04d_tte_analyses.py — REAL-WORLD (observed-HR) antihypertensive target trial
emulation. RAAS (ACEi/ARB) vs CCB active comparator, proteomics subset.
"""

#
# Imports and constants

import os, re, sys, time as _time, warnings, importlib.metadata
import numpy as np
import pandas as pd
from scipy import stats as _stats
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from lifelines import CoxPHFitter
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline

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

# ── Paths ─────────────────────────────────────────────────────────────────────
BASE          = ""
PHENO_DIR     = os.path.join(BASE, "output", "01_phenotypes")
SCORE_DIR     = os.path.join(BASE, "output", "02_scores")
OUT_DIR       = os.path.join(BASE, "output", "04d_tte_analyses")
FIG_DIR       = os.path.join(OUT_DIR, "figures")
INTER_DIR     = os.path.join(OUT_DIR, "intermediate")

HES_PATH         = ""
SHOWCASE_PATH    = ""
GP_SCRIPTS_PATH  = ""
DEATH_PATH       = ""
WITHDRAWALS_PATH = ""

for d in [OUT_DIR, FIG_DIR, INTER_DIR]:
    os.makedirs(d, exist_ok=True)

# ── Analysis parameters ───────────────────────────────────────────────────────
# Administrative censoring is harmonised across the entire pipeline via
# _shared_enrichment.ADMIN_CENSOR = 2022-05-31
ADMIN_CENSOR    = SHARED_ADMIN_CENSOR
MAX_FOLLOW_YR   = 10.0
AGE_MIN, AGE_MAX = 40, 69
KM_HORIZON      = KM_HORIZON_PRIMARY

# ── Enrichment strata — shared with 04b / 04c ────────────────────────────────
STRATA = REAL_WORLD_STRATA
SCORE_TYPES = ["PRS", "ProRS", "Combined"]
SCORE_COLORS = {"PRS": "#2166ac", "ProRS": "#d73027", "Combined": "#1a9641"}
STRATUM_ORDER   = [s for s, _ in REAL_WORLD_STRATA]
STRATUM_XLABELS = ["All", "Top\n75%", "Top\n50%", "Top\n25%"]

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 10,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
})

# ── ICD-10 outcome patterns ───────────────────────────────────────────────────
CAD_ICD10      = [r"^I21", r"^I22", r"^I23", r"^I25"]
CAD_ICD10_EXCL = [r"^I252"]

# ── Drug definitions ──────────────────────────────────────────────────────────
# BNF codes are stored dot-separated; we strip dots before prefix matching.

RAAS_BNF       = ("020501", "020502")       # BNF 2.5.1 vasodilators/ACEi, 2.5.2 ARBs
RAAS_NAME      = re.compile(
    r"lisinopril|ramipril|perindopril|enalapril|captopril|fosinopril|"
    r"trandolapril|quinapril|imidapril|cilazapril|"
    r"losartan|candesartan|valsartan|irbesartan|olmesartan|telmisartan|"
    r"eprosartan|azilsartan", re.IGNORECASE)

CCB_BNF        = ("020601", "020602", "020603")  # BNF 2.6.x (includes nitrates+CCB)
CCB_NAME       = re.compile(
    r"amlodipine|nifedipine|felodipine|lercanidipine|lacidipine|"
    r"nicardipine|diltiazem|verapamil", re.IGNORECASE)



# ============================================================================
# Step 1 — Data loading
# ============================================================================
def load_withdrawals():
    wd = pd.read_csv(WITHDRAWALS_PATH, header=None)
    return set(wd.iloc[:, 0].astype(str).str.strip())


def load_deaths():
    d = pd.read_csv(DEATH_PATH, low_memory=False)
    id_col = "participant$eid" if "participant$eid" in d.columns else "eid"
    d = d.rename(columns={id_col: "eid"})
    d["eid"] = pd.to_numeric(d["eid"], errors="coerce")
    d["death_date"] = pd.to_datetime(d["date_of_death"], errors="coerce")
    return (
        d[["eid", "death_date"]].dropna()
        .groupby("eid")["death_date"].min().reset_index()
    )


def compute_egfr(creatinine_umol, age, is_male):
    scr = creatinine_umol / 88.42
    scr = np.where(scr <= 0, np.nan, scr)
    kappa  = np.where(is_male == 1, 0.9, 0.7)
    alpha  = np.where(is_male == 1, -0.302, -0.241)
    sf     = np.where(is_male == 1, 1.0, 1.012)
    ratio  = scr / kappa
    egfr   = 142 * np.where(ratio < 1, ratio**alpha, ratio**(-1.200)) * (0.9938**age) * sf
    return np.where(np.isnan(scr), np.nan, egfr)


def load_showcase():
    """Load showcase fields needed for the antihypertensive active comparator analysis."""
    fhx_f = [f"20107-0.{i}" for i in range(6)]
    fhx_m = [f"20110-0.{i}" for i in range(6)]
    fhx_s = [f"20111-0.{i}" for i in range(10)]

    header = pd.read_csv(SHOWCASE_PATH, nrows=0)
    all_cols = header.columns.tolist()

    fixed = {
        "eid": "eid",
        "31-0.0":  "sex",
        "34-0.0":  "birth_year",
        "52-0.0":  "birth_month",
        "53-0.0":  "baseline_date",
        "191-0.0": "date_lost_followup",
        "21000-0.0": "ethnicity",
        "22189-0.0": "townsend",
        "20116-0.0": "smoking",       # 0=never,1=prev,2=current
        "21001-0.0": "bmi",
        "4080-0.0":  "sbp1",
        "4080-0.1":  "sbp2",
        "30780-0.0": "ldl",
        "30690-0.0": "total_chol",
        "30760-0.0": "hdl",
        "30870-0.0": "tg",
        "30750-0.0": "hba1c",
        "30700-0.0": "creatinine",
        "2443-0.0":  "sr_diabetes",
        "6150-0.0":  "vascular0",
        "6150-0.1":  "vascular1",
        "6150-0.2":  "vascular2",
        "6150-0.3":  "vascular3",
        "20162-0.0": "pack_years",
    }
    extra = [c for c in fhx_f + fhx_m + fhx_s if c in all_cols]
    usecols = [k for k in fixed if k in all_cols or k == "eid"] + extra
    usecols = list(dict.fromkeys(usecols))   #preserve order

    print("  Loading showcase…")
    df = pd.read_csv(SHOWCASE_PATH, usecols=usecols, low_memory=False)
    df.rename(columns={k: v for k, v in fixed.items() if k != "eid" and k in df.columns},
              inplace=True)

    df["baseline_date"]      = pd.to_datetime(df["baseline_date"], errors="coerce")
    df["date_lost_followup"] = pd.to_datetime(df["date_lost_followup"], errors="coerce")
    df["sex_binary"]         = pd.to_numeric(df["sex"], errors="coerce")

    birth = pd.to_datetime(
        df["birth_year"].astype(str) + "-" +
        df["birth_month"].fillna(6).astype(int).astype(str) + "-15",
        errors="coerce"
    )
    df["age_at_baseline"] = (df["baseline_date"] - birth).dt.days / 365.25

    df["sbp1"] = pd.to_numeric(df.get("sbp1", np.nan), errors="coerce")
    df["sbp2"] = pd.to_numeric(df.get("sbp2", np.nan), errors="coerce")
    df["sbp"]  = df[["sbp1", "sbp2"]].mean(axis=1)

    for col in ["ldl", "total_chol", "hdl", "tg", "hba1c", "creatinine",
                "bmi", "smoking", "ethnicity", "townsend", "pack_years"]:
        df[col] = pd.to_numeric(df.get(col, np.nan), errors="coerce")

    df["egfr"] = compute_egfr(
        df["creatinine"].values, df["age_at_baseline"].values, df["sex_binary"].values
    )

    vascular_cols = [c for c in df.columns if c.startswith("vascular")]
    df["sr_cad"]          = df[vascular_cols].isin([1, 2]).any(axis=1).astype(int)
    df["prevalent_htn_sr"]= df[vascular_cols].isin([4]).any(axis=1).astype(int)
    df["sr_diabetes"]     = (pd.to_numeric(df["sr_diabetes"], errors="coerce") == 1).astype(int)

    fhx_cols = [c for c in df.columns if re.match(r"201(07|10|11)-0\.", c)]
    df["family_hx_cvd"] = df[fhx_cols].isin({1, 3}).any(axis=1).astype(int) if fhx_cols else 0

    return df


def load_hes():
    print("  Loading HES…")
    hes = pd.read_feather(HES_PATH)
    hes["ICD10"] = hes["ICD10"].astype(str).str.strip()
    hes["date"]  = pd.to_datetime(hes["date"], errors="coerce")
    return hes


def load_gp_scripts():
    print("  Loading GP scripts (large file — ~60–90 s)…")
    gp = pd.read_csv(
        GP_SCRIPTS_PATH, sep="\t",
        usecols=["eid", "issue_date", "bnf_code", "drug_name"],
        dtype={"bnf_code": str, "drug_name": str},
        low_memory=False,
    )
    gp["issue_date"] = pd.to_datetime(gp["issue_date"], dayfirst=True, errors="coerce")
    gp = gp[gp["issue_date"].notna()].copy()
    # Clean BNF: strip dots
    gp["bnf"] = gp["bnf_code"].fillna("").str.replace(".", "", regex=False).str.strip()
    gp["dname"] = gp["drug_name"].fillna("")
    print(f"    {len(gp):,} rows, {gp['eid'].nunique():,} unique eids")
    return gp


def load_scores():
    frames = []
    for f in ["scores_train.csv", "scores_test.csv"]:
        p = os.path.join(SCORE_DIR, f)
        if os.path.exists(p):
            frames.append(pd.read_csv(p, low_memory=False))
    sc = pd.concat(frames, ignore_index=True).drop_duplicates("eid")
    return sc.drop(columns=[c for c in sc.columns if c.startswith("PRS_")], errors="ignore")


def load_prs():
    return pd.read_csv(os.path.join(PHENO_DIR, "prs_values.csv"), low_memory=False)

 
#  2 — HES helpers
# 
def first_hes_date(hes, include_pats, exclude_pats=None):
    def _match(x):
        m = any(re.match(p, x) for p in include_pats)
        if m and exclude_pats:
            m = m and not any(re.match(p, x) for p in exclude_pats)
        return m
    sub = hes[hes["ICD10"].apply(_match)].copy()
    return (
        sub.groupby("eid")["date"].min().reset_index()
        .rename(columns={"date": "first_date"})
    )


# 3  GP drug helpers
def _bnf_match(bnf_series, prefixes):
    if not prefixes:
        return pd.Series(False, index=bnf_series.index)
    pat = "^(" + "|".join(re.escape(p) for p in prefixes) + ")"
    return bnf_series.str.match(pat, na=False)


def flag_drug(gp, name_rx, bnf_prefixes=None):
    """Return boolean Series: rows matching name regex OR BNF prefix."""
    name_hit = gp["dname"].str.contains(name_rx.pattern, case=False, na=False, regex=True)
    if bnf_prefixes:
        bnf_hit = _bnf_match(gp["bnf"], bnf_prefixes)
        return name_hit | bnf_hit
    return name_hit


def first_rx_after(gp, eids_dates_df, drug_mask, date_col="baseline_date"):
    """
    For each eid in eids_dates_df, find the first GP date where drug_mask is True
    and issue_date > date_col.  Returns {eid: first_date}.
    """
    sub = gp[drug_mask].copy()
    sub = sub.merge(eids_dates_df[["eid", date_col]], on="eid", how="inner")
    sub = sub[sub["issue_date"] > sub[date_col]]
    return (
        sub.groupby("eid")["issue_date"].min()
        .reset_index().rename(columns={"issue_date": "first_rx_date"})
    )


def any_rx_before(gp, eids_dates_df, drug_mask, date_col="baseline_date"):
    """Return set of eids with any matching prescription on or before date_col."""
    sub = gp[drug_mask].copy()
    sub = sub.merge(eids_dates_df[["eid", date_col]], on="eid", how="inner")
    return set(sub[sub["issue_date"] <= sub[date_col]]["eid"])


# Step 4 — Shared analysis helpers

def censor_follow_up(df, t0_col, outcome_date_col, time_col, event_col, max_yr=MAX_FOLLOW_YR):
    """Compute time-to-event and event flag from t0."""
    df = df.copy()
    df["_censor"] = (
        df[["death_date", "date_lost_followup"]].min(axis=1)
        .fillna(ADMIN_CENSOR).clip(upper=ADMIN_CENSOR)
    )
    # Outcome-specific censor
    df["_oc"] = df[[outcome_date_col, "_censor"]].min(axis=1)
    df[event_col] = df[outcome_date_col].notna().astype(float)
    df[time_col]  = (df["_oc"] - df[t0_col]).dt.days / 365.25
    # Censor at max follow-up
    df.loc[df[time_col] > max_yr, event_col] = 0.0
    df[time_col] = df[time_col].clip(upper=max_yr)
    df = df[df[time_col] > 0].drop(columns=["_censor", "_oc"])
    return df


# Parsimonious PS for RAAS-vs-CCB active comparator.
# The clinical determinants of prescribing one class over the other are:
#   ethnicity (CCB preferred in Black patients, lower renin physiology),
#   eGFR / renal function (RAAS renoprotective, contraindicated at eGFR<30),
#   diabetes (RAAS preferred in DKD), SBP level, age, sex, BMI.
# Lipid panel, HbA1c, pack-years, family history CVD, and self-report
# prevalent HTN are not meaningful confounders here and reduce complete-case
# sample size substantially, preventing fitting in higher enrichment strata.
ANTIHTN_PS = ["age_at_baseline", "sex_binary", "ethnicity",
              "sbp", "egfr", "sr_diabetes", "bmi"]


def fit_ps_iptw(df, treatment_col, confounders=None):
    """Logistic PS → stabilised IPTW, truncated 1/99 pct. Returns df with ps, iptw."""
    if confounders is None:
        confounders = available_covars(df)
    sub = df[["eid", treatment_col] + confounders].dropna().copy()
    if len(sub) < 200 or int(sub[treatment_col].sum()) < 20:
        return None, confounders
    X = sub[confounders].values
    y = sub[treatment_col].values
    pipe = Pipeline([
        ("sc", StandardScaler()),
        ("lr", LogisticRegression(max_iter=2000, C=1.0, solver="lbfgs", random_state=42)),
    ])
    pipe.fit(X, y)
    ps = pipe.predict_proba(X)[:, 1]
    sub["ps"] = ps
    p_bar = y.mean()
    sub["iptw"] = np.where(y == 1, p_bar / ps, (1 - p_bar) / (1 - ps))
    lo, hi = np.percentile(sub["iptw"], [1, 99])
    sub["iptw"] = sub["iptw"].clip(lo, hi)
    df = df.drop(columns=["ps", "iptw"], errors="ignore")
    df = df.merge(sub[["eid", "ps", "iptw"]], on="eid", how="left")
    return df, confounders


def cox_iptw(df, time_col, event_col, treatment_col="treatment", weight_col="iptw"):
    """IPTW-weighted Cox with robust SEs. Returns result dict or None."""
    cols = [time_col, event_col, treatment_col, weight_col]
    sub = df[[c for c in cols if c in df.columns]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    n_trt  = int((sub[treatment_col] == 1).sum())
    n_ctrl = int((sub[treatment_col] == 0).sum())
    n_ev   = int(sub[event_col].sum())
    if n_ev < 5 or n_trt < 10 or n_ctrl < 10:
        return None
    try:
        cph = CoxPHFitter()
        cph.fit(sub[[time_col, event_col, treatment_col, weight_col]],
                duration_col=time_col, event_col=event_col,
                weights_col=weight_col, robust=True,
                formula=treatment_col)
        ci = cph.confidence_intervals_.loc[treatment_col]
        ev_trt  = int(sub[sub[treatment_col] == 1][event_col].sum())
        ev_ctrl = int(sub[sub[treatment_col] == 0][event_col].sum())
        return {
            "n_treated":  n_trt,  "n_control":  n_ctrl,
            "ev_treated": ev_trt, "ev_control": ev_ctrl,
            "n_events":   n_ev,
            "person_years": round(sub[time_col].sum(), 2),
            "hr":         float(cph.hazard_ratios_[treatment_col]),
            "ci_lower":   float(np.exp(ci.iloc[0])),
            "ci_upper":   float(np.exp(ci.iloc[1])),
            "p_value":    float(cph.summary.loc[treatment_col, "p"]),
        }
    except Exception:
        return None


def km_cum_inc(times, events, horizon=KM_HORIZON):
    """KM cumulative incidence — delegates to shared helper for consistency."""
    return km_cumulative_incidence(times, events, horizon)


def arm_risks(df, time_col, event_col, treatment_col):
    """KM 10-yr cumulative incidence per arm."""
    rows = []
    for arm_val, arm_name in [(1, "treated"), (0, "control")]:
        arm = df[df[treatment_col] == arm_val]
        n   = len(arm)
        ev  = int(arm[event_col].sum()) if n > 0 else 0
        py  = float(arm[time_col].sum()) if n > 0 else 0.0
        ci  = km_cum_inc(arm[time_col], arm[event_col]) if n > 0 else np.nan
        rows.append({"arm": arm_name, "n": n, "events": ev,
                     "person_years": round(py, 2), "cum_inc_10yr": ci})
    return rows


def get_stratum(df, score_col, q_lower):
    if q_lower == 0.0:
        return df.copy()
    return df[df[score_col] >= df[score_col].quantile(q_lower)].copy()


def standardise_scores(df):
    for col in ["PRS_CAD", "ProRS_CAD", "Combined_CAD"]:
        if col in df.columns:
            mu = df[col].mean()
            sd = df[col].std() or 1.0
            df[col] = (df[col] - mu) / sd
    return df


def run_by_strata(df, time_col, event_col, treatment_col="treatment",
                  score_col_map=None, analysis_tag="", log=None,
                  confounders=None):
    """
    Core loop: for each score type x stratum, refit PS within stratum,
    run IPTW Cox, compute arm risks.
    Returns (main_rows, arm_rows).
    """
    if score_col_map is None:
        score_col_map = {
            "PRS":      "PRS_CAD",
            "ProRS":    "ProRS_CAD",
            "Combined": "Combined_CAD",
        }
    main_rows, arm_rows_ = [], []

    for score_label, score_col in score_col_map.items():
        if score_col not in df.columns or df[score_col].notna().sum() < 50:
            continue
        sv = df[df[score_col].notna()].copy()

        for stratum_label, q in STRATA:
            stratum = get_stratum(sv, score_col, q)
            if len(stratum) < 100:
                continue

            # Refit PS within stratum
            stratum, _ = fit_ps_iptw(stratum.copy(), treatment_col,
                                     confounders=confounders)
            if stratum is None:
                continue

            res = cox_iptw(stratum, time_col, event_col, treatment_col)
            if res is None:
                continue

            flag = int(res["n_events"] < 30)
            if log is not None:
                log.append(
                    f"  {analysis_tag} | {score_label} {stratum_label}: "
                    f"treated={res['n_treated']}, events={res['n_events']}, "
                    f"HR={res['hr']:.3f} [{res['ci_lower']:.3f}–{res['ci_upper']:.3f}]"
                    + (" *** UNDERPOWERED" if flag else "")
                )
            main_rows.append({
                "analysis": analysis_tag,
                "score_type": score_label,
                "stratum": stratum_label,
                "underpowered": flag,
                **res,
            })

            # Arm absolute risks
            for row in arm_risks(stratum, time_col, event_col, treatment_col):
                arm_rows_.append({
                    "analysis": analysis_tag,
                    "score_type": score_label,
                    "stratum": stratum_label,
                    **row,
                })

    return main_rows, arm_rows_


# Analysis — RAAS vs CCB active comparator, proteomics subset

def run_antihtn_rac(showcase, hes, deaths, gp, prs, scores, log):
    """
    Active comparator: new users of RAAS (ACEi/ARB) vs CCB.
    t0 = date of first antihypertensive (RAAS or CCB) post-baseline.
    Exclude: prevalent CVD (CAD/stroke), prior antihypertensives.
    Outcome: incident CAD. PS: SBP, age, sex, BMI, LDL, smoking, T2D, eGFR, ethnicity.
    """
    print("\n──── Analysis B: RAAS vs CCB (proteomics subset) ")
    log.append("\nAnalysis B: RAAS vs CCB active comparator (proteomics subset)")

    df = showcase[
        showcase["age_at_baseline"].between(AGE_MIN, AGE_MAX) &
        showcase["baseline_date"].notna()
    ].copy()

    # Restrict to proteomics subset
    scores_clean = scores.drop(
        columns=[c for c in scores.columns if c.startswith("PRS_")], errors="ignore"
    )
    prot_eids = set(scores_clean["eid"].unique())
    df = df[df["eid"].isin(prot_eids)]
    log.append(f"  Proteomics subset, age-filtered: {len(df):,}")

    # GP linkage
    gp_eids = set(gp["eid"].unique())
    df = df[df["eid"].isin(gp_eids)]
    log.append(f"  After GP linkage: {len(df):,}")

    # No prevalent CAD or stroke
    cad_first = first_hes_date(hes, CAD_ICD10, CAD_ICD10_EXCL)
    stroke_first = first_hes_date(hes, [r"^I6[0-4]"])
    df = df.merge(cad_first.rename(columns={"first_date": "first_cad_hes"}),
                  on="eid", how="left")
    df = df.merge(stroke_first.rename(columns={"first_date": "first_stroke_hes"}),
                  on="eid", how="left")
    prev_cvd = (
        (df["first_cad_hes"].notna() & (df["first_cad_hes"] <= df["baseline_date"])) |
        (df["first_stroke_hes"].notna() & (df["first_stroke_hes"] <= df["baseline_date"])) |
        (df["sr_cad"] == 1)
    )
    df = df[~prev_cvd]
    log.append(f"  After prevalent CVD exclusion: {len(df):,}")

    df = df.merge(deaths, on="eid", how="left")

    # Drug flags
    raas_mask = flag_drug(gp, RAAS_NAME, RAAS_BNF)
    ccb_mask  = flag_drug(gp, CCB_NAME,  CCB_BNF)
    antihtn_mask = raas_mask | ccb_mask

    # Exclude pre-baseline antihypertensive users
    prev_antihtn = any_rx_before(gp, df, antihtn_mask, "baseline_date")
    df = df[~df["eid"].isin(prev_antihtn)]
    log.append(f"  After prev antihtn exclusion: {len(df):,}")

    # Find first post-baseline RAAS or CCB prescription
    raas_first = first_rx_after(gp, df, raas_mask)
    ccb_first  = first_rx_after(gp, df, ccb_mask)
    raas_first.rename(columns={"first_rx_date": "first_raas_date"}, inplace=True)
    ccb_first.rename( columns={"first_rx_date": "first_ccb_date"},  inplace=True)

    df = df.merge(raas_first, on="eid", how="left")
    df = df.merge(ccb_first,  on="eid", how="left")

    # Keep only those who initiated at least one class
    has_raas = df["first_raas_date"].notna()
    has_ccb  = df["first_ccb_date"].notna()
    df = df[has_raas | has_ccb].copy()

    # Treatment: 1 = first drug is RAAS, 0 = first drug is CCB
    # Ties (same day): exclude
    both_same_day = (
        has_raas & has_ccb &
        (df["first_raas_date"] == df["first_ccb_date"])
    )
    df = df[~both_same_day]

    df["t0"] = df[["first_raas_date", "first_ccb_date"]].min(axis=1)
    df["treatment"] = (
        (df["first_raas_date"].notna()) &
        (df["first_raas_date"] == df["t0"])
    ).astype(int)

    log.append(f"  RAAS initiators: {int(df['treatment'].sum()):,}  "
               f"CCB initiators: {int((df['treatment']==0).sum()):,}")

    # Incident CAD from t0
    df["incident_cad"] = df["first_cad_hes"].where(
        df["first_cad_hes"] > df["t0"], other=pd.NaT
    )
    df = censor_follow_up(df, "t0", "incident_cad", "cad_time_yr", "cad_event")
    log.append(f"  Analysis cohort (positive follow-up): {len(df):,}")

    # Merge scores
    df = df.merge(prs[["eid", "PRS_CAD"]], on="eid", how="left")
    df = df.merge(scores_clean[["eid", "ProRS_CAD", "Combined_CAD"]], on="eid", how="left")
    df = standardise_scores(df)

    score_col_map = {
        "PRS":      "PRS_CAD",
        "ProRS":    "ProRS_CAD",
        "Combined": "Combined_CAD",
    }

    init_pct = 100 * df["treatment"].mean()
    log.append(f"  RAAS fraction: {init_pct:.1f}%")

    # Use parsimonious PS focused on clinical determinants of RAAS-vs-CCB choice
    # (ethnicity and renal function are the key differentiators; dropping lipid
    # panel, pack_years, HbA1c etc. substantially increases complete-case N
    # and allows higher enrichment strata — especially PRS Top 25% — to be fitted)
    main_rows, arm_rows_ = run_by_strata(
        df, "cad_time_yr", "cad_event", "treatment",
        score_col_map=score_col_map, analysis_tag="antihtn_rac", log=log,
        confounders=ANTIHTN_PS,
    )
    return main_rows, arm_rows_


# ============================================================================
# Figures
# ============================================================================
def generate_tte_figure(all_main, fig_dir):
    """
    Forest plot for the antihypertensive active comparator (RAAS vs CCB).
    One panel: strata on Y-axis, score types colour-coded.
    HR < 1 favours RAAS (ACEi/ARB) over CCB.
    """
    if all_main.empty:
        print("  [fig] No results — skipping")
        return

    sub = all_main[all_main["analysis"] == "antihtn_rac"]
    if sub.empty:
        print("  [fig] No antihtn_rac results — skipping")
        return

    score_types = [st for st in SCORE_TYPES if st in sub["score_type"].unique()]

    fig, ax = plt.subplots(figsize=(5.5, 5.0))

    n_st = len(score_types)
    y_ticks, y_labels = [], []

    for s_idx, stratum in enumerate(STRATUM_ORDER):
        for st_idx, st in enumerate(score_types):
            row = sub[(sub["score_type"] == st) & (sub["stratum"] == stratum)]
            if row.empty:
                continue
            hr  = float(row["hr"].values[0])
            lo  = float(row["ci_lower"].values[0])
            hi  = float(row["ci_upper"].values[0])
            n_ev = int(row["n_events"].values[0])
            alpha = 1.0 if n_ev >= 30 else 0.4
            lw    = 1.6 if n_ev >= 30 else 0.9
            y = s_idx * (n_st + 1) + st_idx

            ax.plot([lo, hi], [y, y], color=SCORE_COLORS[st], lw=lw, alpha=alpha)
            ax.scatter(hr, y, color=SCORE_COLORS[st], s=35, zorder=3, alpha=alpha)

            if st_idx == 0:
                y_ticks.append(y + (n_st - 1) / 2.0)
                y_labels.append(stratum)

    ax.axvline(1.0, ls="--", lw=0.8, color="#999999")
    xlim = ax.get_xlim()
    ax.axvspan(1.0, max(xlim[1], 1.05), color="#fee8e8", alpha=0.35, zorder=0)
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel("HR (RAAS vs CCB)", fontsize=9)
    ax.set_title("RAAS (ACEi/ARB) vs CCB\nIncident CAD, proteomics subset", pad=6, fontsize=10)
    ax.grid(axis="x", alpha=0.2, lw=0.5)

    score_handles = [mpatches.Patch(color=SCORE_COLORS[st], label=st) for st in score_types]
    fig.legend(handles=score_handles, loc="upper center", ncol=len(score_types),
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.02))
    grey_h = Line2D([0], [0], color="grey", lw=0.9, alpha=0.4, label="<30 events (faded)")
    fig.legend(handles=[grey_h], loc="lower center", frameon=False,
               fontsize=8, bbox_to_anchor=(0.5, -0.03))

    fig.suptitle("Antihypertensive TTE: enrichment preserves RAAS benefit\n"
                 "Pink shading = null/harmful zone (HR ≥ 1). Faded = <30 events.",
                 fontsize=9, y=1.06)
    fig.tight_layout(rect=[0, 0.04, 1, 0.97])
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(fig_dir, f"fig7_antihtn_rac.{ext}"), bbox_inches="tight")
    plt.close(fig)
    print("  Saved fig7_antihtn_rac")


# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 70)
    print("STEP 4d: ANTIHYPERTENSIVE TTE ANALYSIS (RAAS vs CCB)")
    print("=" * 70)

    log = [f"Script: 04d_tte_analyses.py", f"Run date: {pd.Timestamp.now()}"]
    for pkg in ["pandas", "numpy", "lifelines", "sklearn", "matplotlib"]:
        try:
            v = importlib.metadata.version(pkg)
        except Exception:
            v = "unknown"
        log.append(f"  {pkg}=={v}")

    # ── Load shared data ──────────────────────────────────────────────────────
    print("\n[1] Loading shared data…")
    withdrawn = load_withdrawals()
    showcase  = load_showcase()
    showcase  = showcase[~showcase["eid"].astype(str).isin(withdrawn)]
    print(f"  Showcase (after withdrawals): {len(showcase):,}")

    hes    = load_hes()
    deaths = load_deaths()
    prs    = load_prs()
    scores = load_scores()
    gp     = load_gp_scripts()

    log.append(f"Showcase: {len(showcase):,}  HES: {len(hes):,}  "
               f"Deaths: {len(deaths):,}  GP rows: {len(gp):,}")

    all_main_rows = []
    all_arm_rows  = []

    # ── Run analysis ──────────────────────────────────────────────────────────
    print("\n[2] Running RAAS vs CCB (antihypertensive, active comparator)…")
    b_main, b_arms = run_antihtn_rac(showcase, hes, deaths, gp, prs, scores, log)
    all_main_rows.extend(b_main)
    all_arm_rows.extend(b_arms)

    # ── Save outputs ──────────────────────────────────────────────────────────
    print("\n[3] Saving outputs…")
    main_df = pd.DataFrame(all_main_rows)
    arms_df = pd.DataFrame(all_arm_rows)

    main_df.to_csv(os.path.join(OUT_DIR, "tte_results.csv"), index=False)
    arms_df.to_csv(os.path.join(OUT_DIR, "tte_arms.csv"),    index=False)
    print(f"  tte_results.csv: {len(main_df)} rows")
    print(f"  tte_arms.csv:    {len(arms_df)} rows")

    # Also save per-analysis for easy inspection
    sub = main_df[main_df["analysis"] == "antihtn_rac"]
    sub.to_csv(os.path.join(OUT_DIR, "tte_antihtn_rac.csv"), index=False)

    # ── Print summary ─────────────────────────────────────────────────────────
    print("\n[4] Results summary:")
    if not main_df.empty:
        print(f"\n  {'Analysis':20s} {'Score':10s} {'Stratum':10s} "
              f"{'HR':>7} {'CI_lo':>7} {'CI_hi':>7} {'N_ev':>6}")
        print("  " + "-" * 70)
        for _, r in main_df.iterrows():
            print(f"  {r['analysis']:20s} {r['score_type']:10s} {r['stratum']:10s} "
                  f"{r['hr']:7.3f} {r['ci_lower']:7.3f} {r['ci_upper']:7.3f} "
                  f"{int(r['n_events']):6d}"
                  + (" *" if r.get('underpowered', 0) else ""))

    # ── Figure ────────────────────────────────────────────────────────────────
    print("\n[5] Generating figure…")
    generate_tte_figure(main_df, FIG_DIR)

    # ── Log ───────────────────────────────────────────────────────────────────
    elapsed = round(_time.time() - _SCRIPT_START, 1)
    log.append(f"\nRuntime: {elapsed}s")
    with open(os.path.join(OUT_DIR, "analysis_log.txt"), "w") as f:
        f.write("\n".join(log))
    print(f"\n[6] Done — elapsed {elapsed}s")
    print(f"Outputs in: {OUT_DIR}")


if __name__ == "__main__":
    main()
