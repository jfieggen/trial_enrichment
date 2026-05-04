#!/usr/bin/env python3
"""
08_sensitivity.py — Reviewer-facing sensitivity analyses for the trial-enrichment manuscript.

Primary analysis (run_clinical_model_sensitivity):
  Compares PRS, ProRS, Combined, age+sex, age+sex+BMI+smoking, and disease-specific
  clinical Cox models on three metrics in the held-out proteomics test set:
    1. C-index (with bootstrap 95% CI)
    2. Top-quartile 10-year KM cumulative incidence
    3. Theoretical sample-size reduction vs unselected population (fixed HR=0.80,
       Schoenfeld log-rank formula — identical assumptions to 03b main analysis)

Sensitivity analyses (A-E):
  A. Clinical model comparison (implemented above)
  B. PRS: full UKB vs UKB-PPP (implemented)
  D. Train/test stability of observed incidence by score decile (implemented)
  E. Early-event exclusion / 2-year landmark (implemented)

"""

from __future__ import annotations

import os
import sys
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

warnings.filterwarnings("ignore", category=FutureWarning)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_enrichment import (
    km_cumulative_incidence,
    n_per_arm_schoenfeld,
    ADMIN_CENSOR,
)

try:
    from lifelines import CoxPHFitter
    _LIFELINES_OK = True
except ImportError:
    CoxPHFitter = None
    _LIFELINES_OK = False
    print("WARNING: lifelines not installed — clinical Cox fitting will fail.")

try:
    from sksurv.metrics import concordance_index_censored as _sksurv_ci
    def _fast_ci(ev, t, r):
        return float(_sksurv_ci(ev.astype(bool), t, r)[0])
except ImportError:
    try:
        from lifelines.utils import concordance_index as _ll_ci
        def _fast_ci(ev, t, r):
            return float(_ll_ci(t, -r, ev))
    except ImportError:
        def _fast_ci(ev, t, r):
            raise RuntimeError("Neither sksurv nor lifelines available for C-index")


# ============================================================================
# PATHS
# ============================================================================
BASE         = ""
PHENO_DIR    = os.path.join(BASE, "output", "01_phenotypes")
SCORE_DIR    = os.path.join(BASE, "output", "02_scores")
OUT_DIR      = os.path.join(BASE, "output", "08_sensitivity")
FIG_DIR      = os.path.join(OUT_DIR, "figures")

SHOWCASE_PATH   = ""
PROT_TRAIN      = ""
PROT_TEST       = ""

SHOWCASE_CACHE  = os.path.join(OUT_DIR, "clinical_covariates_cache.csv")

os.makedirs(FIG_DIR, exist_ok=True)


# ============================================================================
# CONSTANTS
# ============================================================================
DISEASES = ["CAD", "T2D", "AF", "BC", "CRC", "PC", "CD", "VTE", "ISS", "AD"]
DISEASE_FULL = {
    "CAD": "Coronary artery\ndisease",
    "T2D": "Type 2\ndiabetes",
    "AF":  "Atrial\nfibrillation",
    "BC":  "Breast\ncancer",
    "CRC": "Colorectal\ncancer",
    "PC":  "Prostate\ncancer",
    "CD":  "Crohn's\ndisease",
    "VTE": "Venous\nthromboembolism",
    "ISS": "Ischaemic\nstroke",
    "AD":  "Alzheimer's\ndisease",
}
# Sex restriction for disease cohorts and models
SEX_RESTRICT = {"BC": "female", "PC": "male"}

SCORE_TYPES = ["PRS", "ProRS", "Combined"]

# Design parameters to match 03b_enrichment_survival_ss.py
HR_DESIGN = 0.80   # fixed target HR for theoretical sample-size calculation
ALPHA     = 0.05
POWER     = 0.80
KM_HORIZON = 10.0

N_BOOT = 300
SEED   = 42

# Minimum events for meaningful estimates
MIN_EVENTS = 10
MIN_N      = 50

# Landmark exclusion window for sensitivity E
EARLY_EXCLUSION_YEARS = 2.0

# Plotting style — mirrors 05_combined_figure.py
SCORE_COLORS = {"PRS": "#2166ac", "ProRS": "#d73027", "Combined": "#1a9641"}
MODEL_COLORS = {
    "PRS":               "#2166ac",
    "ProRS":             "#d73027",
    "Combined":          "#1a9641",
    "age_sex":           "#984ea3",
    "age_sex_bmi_smk":   "#ff7f00",
    "clinical":          "#a65628",
    "clinical_prs":      "#6baed6",
    "clinical_prors":    "#fc8d59",
    "clinical_combined": "#78c679",
}
MODEL_LABELS = {
    "PRS":               "PRS",
    "ProRS":             "ProRS",
    "Combined":          "Combined",
    "age_sex":           "Age + sex",
    "age_sex_bmi_smk":   "Age + sex + BMI + smoking",
    "clinical":          "Disease-specific clinical",
    "clinical_prs":      "Clinical + PRS",
    "clinical_prors":    "Clinical + ProRS",
    "clinical_combined": "Clinical + Combined",
}

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
})


# ============================================================================
# SHOWCASE FIELD MAPPING — fields not loaded by 01_phenotyping.py
# ============================================================================
CLINICAL_FIELDS = {
    "22189-0.0": "townsend",
    "4080-0.0":  "sbp",          # Systolic BP automated reading, baseline instance 0
    "30780-0.0": "ldl",          # LDL cholesterol (mmol/L)
    "30750-0.0": "hba1c",        # HbA1c (mmol/mol)
    "1558-0.0":  "alcohol_freq", # Alcohol intake frequency raw code (1=daily, 6=never)
    "2784-0.0":  "coc_ever",     # Ever taken combined oral contraceptive pill
    "2814-0.0":  "hrt_ever",     # Ever used hormone replacement therapy
}

# Family history: father (UKB 20107, indices 0–9), mother (20110, 0–10), siblings (20111, 0–10)
FH_FATHER_COLS  = [f"20107-0.{i}" for i in range(10)]
FH_MOTHER_COLS  = [f"20110-0.{i}" for i in range(11)]
FH_SIBLING_COLS = [f"20111-0.{i}" for i in range(11)]
ALL_FH_COLS     = FH_FATHER_COLS + FH_MOTHER_COLS + FH_SIBLING_COLS

# UKB family-history disease codes (fields 20107/20110/20111)
FH_TARGETS = {
    "fh_heart_disease":       1,
    "fh_stroke":              2,
    "fh_bowel_cancer":        4,
    "fh_breast_cancer":       5,
    "fh_diabetes":            9,
    "fh_alzheimers_dementia": 10,
    "fh_prostate_cancer":     13,
}

# Codes meaning "unknown" or "prefer not to answer" — not valid evidence of absence.
FH_UNKNOWN_CODES = frozenset({-11, -13, -21, -23})


#
# DATA LOADING
#

def _normalise_col(c: str) -> str:
    """Match 01_phenotyping.py normalisation: replace underscores --> hyphens."""
    return str(c).strip().replace("_", "-")


def load_showcase_clinical_fields() -> pd.DataFrame:
    """
    Efficiently read clinical variables and family-history arrays from the UKB showcase.
    Returns a DataFrame keyed by eid with clean column names.
    Only called if SHOWCASE_CACHE does not exist.
    """
    print("  Scanning showcase header for requested fields...")
    raw_header = pd.read_csv(SHOWCASE_PATH, nrows=0).columns.tolist()
    header_map = {_normalise_col(c): c for c in raw_header}  # normalised → raw

    target_norm = list(CLINICAL_FIELDS.keys()) + ALL_FH_COLS
    usecols_raw, missing = [], []
    for f in target_norm:
        if f in header_map:
            usecols_raw.append(header_map[f])
        else:
            missing.append(f)

    eid_raw = header_map.get("eid", "eid")
    if eid_raw not in usecols_raw:
        usecols_raw.insert(0, eid_raw)

    if missing:
        print(f"  WARNING: showcase fields not found: {missing}")

    print(f"  Reading {len(usecols_raw)} columns from showcase ({len(raw_header)} total)...")
    sc = pd.read_csv(SHOWCASE_PATH, usecols=usecols_raw, low_memory=False)
    sc.columns = [_normalise_col(c) for c in sc.columns]

    # Rename clinical fields
    sc = sc.rename(columns={f: n for f, n in CLINICAL_FIELDS.items() if f in sc.columns})
    print(f"  Showcase loaded: {len(sc):,} participants")
    return sc


def load_cached_showcase() -> pd.DataFrame:
    if os.path.exists(SHOWCASE_CACHE):
        print(f"  Loading cached showcase fields ({SHOWCASE_CACHE})...")
        sc = pd.read_csv(SHOWCASE_CACHE, low_memory=False)
        print(f"  Cache loaded: {len(sc):,} participants, {len(sc.columns)} columns")
        return sc

    print("  Cache not found — reading UKB showcase (55 GB, this takes time)...")
    sc = load_showcase_clinical_fields()
    sc = load_klk3(sc)
    sc.to_csv(SHOWCASE_CACHE, index=False)
    print(f"  Cached to {SHOWCASE_CACHE} ({os.path.getsize(SHOWCASE_CACHE)/1e6:.0f} MB)")
    return sc


def load_klk3(showcase_df: pd.DataFrame) -> pd.DataFrame:
    """Merge KLK3 (PSA proxy) from proteomics files into showcase_df."""
    frames = []
    for p in [PROT_TRAIN, PROT_TEST]:
        if not os.path.exists(p):
            continue
        hdr = pd.read_csv(p, nrows=0).columns.tolist()
        if "KLK3" in hdr:
            frames.append(
                pd.read_csv(p, usecols=["ID", "KLK3"]).rename(columns={"ID": "eid"})
            )
    if frames:
        klk3 = pd.concat(frames, ignore_index=True).drop_duplicates("eid")
        n_klk3 = int(klk3["KLK3"].notna().sum())
        print(f"  KLK3 found: {n_klk3:,} non-missing values")
        return showcase_df.merge(klk3[["eid", "KLK3"]], on="eid", how="left")
    else:
        print("  WARNING: KLK3 not found in proteomics files — PC model will run without it")
        showcase_df["KLK3"] = np.nan
        return showcase_df


def load_inputs():
    """
    Load the datasets needed by sensitivities B, D, and E.

    Returns
    -------
    df_full    : full UKB DataFrame (phenotypes + PRS, all ~500k participants)
    df_prot    : proteomics subset DataFrame (phenotypes + PRS + ProRS + Combined)
    train_eids : set of EIDs in proteomics train split
    test_eids  : set of EIDs in proteomics test split

    The showcase cache (clinical/family-history fields) is NOT loaded here.
    Sensitivity A loads it on demand via load_cached_showcase(), so B/D/E
    never pay the cost of the 55 GB showcase read.
    """
    print("[1] Loading phenotypes...")
    pheno = pd.read_csv(os.path.join(PHENO_DIR, "phenotypes.csv"), low_memory=False)
    print(f"  {len(pheno):,} participants")

    print("[2] Loading PRS values...")
    prs = pd.read_csv(os.path.join(PHENO_DIR, "prs_values.csv"), low_memory=False)

    print("[3] Loading ProRS / Combined scores...")
    score_frames = []
    for sp in ["scores_train.csv", "scores_test.csv"]:
        p = os.path.join(SCORE_DIR, sp)
        if os.path.exists(p):
            score_frames.append(pd.read_csv(p, low_memory=False))
    scores_df = None
    if score_frames:
        scores_df = pd.concat(score_frames, ignore_index=True).drop_duplicates("eid")
        dup_prs = [c for c in scores_df.columns if c.startswith("PRS_")]
        if dup_prs:
            scores_df = scores_df.drop(columns=dup_prs)

    print("[4] Identifying proteomics train / test splits...")
    train_eids: set = set()
    test_eids: set  = set()
    for path, eid_set in [(PROT_TRAIN, train_eids), (PROT_TEST, test_eids)]:
        if os.path.exists(path):
            eid_set.update(pd.read_csv(path, usecols=["ID"])["ID"].values)
    print(f"  Train: {len(train_eids):,}  |  Test: {len(test_eids):,}")

    df_full = pheno.merge(prs, on="eid", how="left")
    print(f"  Full UKB after merge: {len(df_full):,}")

    df_prot = df_full[df_full["has_proteomics"] == 1].copy()
    if scores_df is not None:
        df_prot = df_prot.merge(scores_df, on="eid", how="left")
    print(f"  Proteomics subset: {len(df_prot):,}")

    return df_full, df_prot, train_eids, test_eids


# ============================================================================
# CLINICAL VARIABLE DERIVATION
# ============================================================================

def define_clinical_variables(df: pd.DataFrame, showcase_df: pd.DataFrame) -> pd.DataFrame:
    """
    Merge and clean new clinical variables from the showcase into df.

    New columns
    -----------
    townsend       : Townsend deprivation index (22189-0.0), continuous
    sbp            : Systolic blood pressure, automated, baseline instance (4080-0.0)
    ldl            : LDL cholesterol, mmol/L (30780-0.0)
    hba1c          : HbA1c, mmol/mol (30750-0.0)
    alcohol_ordinal: Reverse-coded from field 1558-0.0.
                     Original coding: 1=daily, 2=3-4x/week, 3=1-2x/week,
                     4=1-3x/month, 5=special occasions, 6=never, -3=prefer not.
                     We set alcohol_ordinal = 6 - original_code so that:
                       0 = never  (original 6)
                       1 = special occasions  (5)
                       2 = 1-3 times per month  (4)
                       3 = 1-2 times per week  (3)
                       4 = 3-4 times per week  (2)
                       5 = daily  (1)
                     -3 (prefer not to answer) is set to NaN.
                     Higher value = more frequent alcohol use.
    smoking_prev   : 1 if smoking_status == 1 (previous), else 0; NaN if smoking unknown
    smoking_curr   : 1 if smoking_status == 2 (current),  else 0; NaN if smoking unknown
    hormone_vte    : 1 if ever used CoC (2784-0.0==1) OR ever used HRT (2814-0.0==1).
                     0 otherwise. NaN only if both CoC and HRT are missing/unknown.
                     Males (is_male==1) are coded 0 regardless of field values —
                     CoC/HRT are female-specific exposures; male values are near-absent
                     and clinically uninformative for VTE hormone risk.
    KLK3           : Merged from proteomics file (PSA proxy for prostate cancer model)
    """
    needed_sc_cols = ["eid"] + [n for n in CLINICAL_FIELDS.values()
                                  if n != "alcohol_freq"] + ["alcohol_freq", "KLK3"]
    sc = showcase_df[[c for c in needed_sc_cols if c in showcase_df.columns]].copy()
    out = df.merge(sc, on="eid", how="left")

    for col in ["townsend", "sbp", "ldl", "hba1c"]:
        if col in out.columns:
            out[col] = pd.to_numeric(out[col], errors="coerce")
        else:
            print(f"  WARNING: '{col}' not available — will be excluded from models requiring it")
            out[col] = np.nan

    # Alcohol ordinal: reverse-code so 0=never, 5=daily
    if "alcohol_freq" in out.columns:
        af = pd.to_numeric(out["alcohol_freq"], errors="coerce")
        af = af.where(af > 0, other=np.nan)   # -3 (prefer not) → NaN
        out["alcohol_ordinal"] = 6.0 - af
        out = out.drop(columns=["alcohol_freq"])
    else:
        out["alcohol_ordinal"] = np.nan

    # Smoking dummies from smoking_status already in phenotypes.csv
    ss = pd.to_numeric(out.get("smoking_status", pd.Series(np.nan, index=out.index)),
                       errors="coerce")
    out["smoking_prev"] = np.where(ss.isna(), np.nan, (ss == 1).astype(float))
    out["smoking_curr"] = np.where(ss.isna(), np.nan, (ss == 2).astype(float))

    # Hormone VTE variable
    coc = pd.to_numeric(out.get("coc_ever", pd.Series(np.nan, index=out.index)), errors="coerce")
    hrt = pd.to_numeric(out.get("hrt_ever", pd.Series(np.nan, index=out.index)), errors="coerce")
    # -1 (do not know) and -3 (prefer not to answer) → NaN
    coc = coc.where(coc.isin([0, 1]), other=np.nan)
    hrt = hrt.where(hrt.isin([0, 1]), other=np.nan)
    both_missing = coc.isna() & hrt.isna()
    out["hormone_vte"] = np.where(
        both_missing,
        np.nan,
        ((coc == 1) | (hrt == 1)).astype(float)
    )
    # Males coded as 0 (see docstring)
    if "is_male" in out.columns:
        out.loc[out["is_male"] == 1, "hormone_vte"] = 0.0

    for drop_col in ["coc_ever", "hrt_ever"]:
        if drop_col in out.columns:
            out = out.drop(columns=[drop_col])

    return out


def _fh_binary(df: pd.DataFrame, available_cols: list[str], target_code: int) -> pd.Series:
    """
    Build a binary family-history variable from wide-format UKB arrays.

    Logic
    -----
    For each participant, scan all family-history columns (father, mother, siblings):
      - 1  : any column equals target_code
      - 0  : target_code absent AND at least one column contains an informative value
             (i.e., any value that is not NaN and not in FH_UNKNOWN_CODES).
             "None of the above" codes (-17, -27) ARE informative — they confirm the
             participant responded and the condition was not reported for that relative.
      - NaN: all columns are NaN or contain only prefer-not-to-answer / do-not-know codes

    Parameters
    ----------
    df           : DataFrame with family-history columns already merged
    available_cols: list of FH column names present in df
    target_code  : the UKB disease code to flag (e.g. 1 for heart disease)
    """
    fh_cols = [c for c in available_cols if c in df.columns]
    if not fh_cols:
        return pd.Series(np.nan, index=df.index)

    data = df[fh_cols].copy()

    # Any column exactly equals the target code
    has_target = (data == target_code).any(axis=1)

    # A value is "informative" if non-NaN and not in FH_UNKNOWN_CODES
    informative = data.apply(
        lambda col: col.map(
            lambda x: not (pd.isna(x) or float(x) in FH_UNKNOWN_CODES)
            if pd.notna(x) else False
        )
    ).any(axis=1)

    result = pd.Series(np.nan, index=df.index)
    result[has_target] = 1.0
    result[~has_target & informative] = 0.0
    # Else: remains NaN (all missing / unknown)
    return result


def make_family_history_variables(df: pd.DataFrame, showcase_df: pd.DataFrame) -> pd.DataFrame:
    """
    Build binary family-history flag columns and merge into df.
    See FH_TARGETS for the mapping of variable names → UKB disease codes.
    """
    fh_available = [c for c in ALL_FH_COLS if c in showcase_df.columns]
    if not fh_available:
        print("  WARNING: no family-history columns found — all FH variables will be NaN")
        for var in FH_TARGETS:
            df[var] = np.nan
        return df

    fh_df = showcase_df[["eid"] + fh_available].copy()
    out = df.merge(fh_df, on="eid", how="left")

    print("  Family-history variables:")
    for var_name, code in FH_TARGETS.items():
        out[var_name] = _fh_binary(out, fh_available, code)
        n1 = (out[var_name] == 1).sum()
        n0 = (out[var_name] == 0).sum()
        nm = out[var_name].isna().sum()
        print(f"    {var_name}: positive={n1:,}, negative={n0:,}, missing={nm:,}")

    out = out.drop(columns=[c for c in fh_available if c in out.columns])
    return out


# ============================================================================
# CLINICAL MODEL SPECIFICATIONS
# ============================================================================

def get_clinical_model_specs() -> dict:
    """
    Return covariate lists for each model type and disease.

    Universal models apply to all diseases (with is_male dropped for sex-restricted).
    Disease-specific clinical models are tailored to each outcome.

    Prevalent hypertension is NOT included — replaced with SBP (field 4080-0.0)
    throughout, per manuscript decision.

    Breast cancer (BC): no reproductive variables currently available in the pipeline.
    Model uses age + BMI + fh_breast_cancer only. A warning is emitted at runtime.

    Prostate cancer (PC): KLK3 (field name "KLK3" in proteomics files) is used as
    a PSA proxy. Model is male-only; is_male is dropped as it is constant.
    """
    universal_age_sex = ["age_at_recruitment", "is_male"]
    universal_full    = ["age_at_recruitment", "is_male", "bmi", "smoking_prev", "smoking_curr"]

    clinical = {
        "CAD": [
            "age_at_recruitment", "is_male", "bmi",
            "smoking_prev", "smoking_curr",
            "sbp", "ldl", "T2D_prevalent", "fh_heart_disease",
        ],
        "T2D": [
            "age_at_recruitment", "is_male", "bmi",
            "hba1c", "fh_diabetes",
            "smoking_prev", "smoking_curr",
        ],
        # Prevalent hypertension removed; SBP used instead
        "AF": [
            "age_at_recruitment", "is_male", "bmi",
            "sbp", "alcohol_ordinal",
        ],
        "ISS": [
            "age_at_recruitment", "is_male",
            "sbp", "smoking_prev", "smoking_curr",
            "T2D_prevalent", "AF_prevalent", "fh_stroke",
        ],
        "VTE": [
            "age_at_recruitment", "is_male", "bmi",
            "smoking_prev", "smoking_curr", "hormone_vte",
        ],
        # BC: female-only
        "BC": [
            "age_at_recruitment", "bmi", "fh_breast_cancer",
        ],
        # PC: male-only; KLK3 = PSA proxy from proteomics
        "PC": [
            "age_at_recruitment", "fh_prostate_cancer", "KLK3",
        ],
        "CRC": [
            "age_at_recruitment", "is_male", "bmi",
            "smoking_prev", "smoking_curr",
            "alcohol_ordinal", "fh_bowel_cancer",
        ],
        "CD": [
            "age_at_recruitment", "is_male",
            "smoking_prev", "smoking_curr",
        ],
        "AD": [
            "age_at_recruitment", "is_male",
            "townsend", "fh_alzheimers_dementia",
        ],
    }

    return {
        "age_sex":         {d: list(universal_age_sex) for d in DISEASES},
        "age_sex_bmi_smk": {d: list(universal_full)    for d in DISEASES},
        "clinical":        clinical,
    }


#
# MODEL FITTING AND EVALUATION HELPERS

def c_index(times, events, risk) -> float:
    """C-index from sksurv or lifelines (matches 03b)."""
    clean = pd.DataFrame({"t": times, "e": events, "r": risk}).dropna()
    clean = clean[clean["t"] > 0]
    if len(clean) < MIN_N or clean["e"].sum() < MIN_EVENTS:
        return np.nan
    try:
        return _fast_ci(clean["e"].values, clean["t"].values, clean["r"].values)
    except Exception:
        return np.nan


def bootstrap_c_index(times, events, risk, n_boot: int = N_BOOT, seed: int = SEED):
    """Bootstrap 95% CI for C-index."""
    clean = pd.DataFrame({"t": times, "e": events, "r": risk}).dropna()
    clean = clean[clean["t"] > 0]
    n = len(clean)
    if n < MIN_N or clean["e"].sum() < MIN_EVENTS:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    boots = []
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        b = clean.iloc[idx]
        if b["e"].sum() < 5:
            continue
        try:
            boots.append(_fast_ci(b["e"].values, b["t"].values, b["r"].values))
        except Exception:
            pass
    if len(boots) < 10:
        return np.nan, np.nan
    return float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))


def fit_clinical_cox(train_df: pd.DataFrame, time_col: str, status_col: str,
                     covariates: list[str]):
    """
    Fit a penalised CoxPHFitter on complete cases in train_df.

    Covariates that are absent, entirely missing, or have zero variance in the
    training set are dropped with a warning. Complete-case analysis is used.

    Returns
    -------
    cph          : fitted CoxPHFitter, or None on failure
    covs_used    : list of covariates actually included
    n_train      : number of training complete cases used
    n_events_train: number of events in training complete cases
    """
    if not _LIFELINES_OK:
        return None, [], 0, 0

    usable = []
    for cov in covariates:
        if cov not in train_df.columns:
            print(f"      WARN: '{cov}' not in data — excluded")
            continue
        vals = train_df[cov].dropna()
        if len(vals) == 0:
            print(f"      WARN: '{cov}' all missing — excluded")
            continue
        if vals.nunique() < 2:
            print(f"      WARN: '{cov}' zero variance — excluded")
            continue
        usable.append(cov)

    if not usable:
        print("      WARN: no usable covariates")
        return None, [], 0, 0

    cc = train_df[[time_col, status_col] + usable].dropna()
    n_train  = len(cc)
    n_events = int((cc[status_col] == 1).sum())

    if n_train < MIN_N or n_events < MIN_EVENTS:
        print(f"      WARN: insufficient train data (n={n_train}, events={n_events})")
        return None, usable, n_train, n_events

    try:
        cph = CoxPHFitter(penalizer=0.1)
        cph.fit(cc, duration_col=time_col, event_col=status_col)
        return cph, usable, n_train, n_events
    except Exception as exc:
        print(f"      WARN: Cox fitting failed: {exc}")
        return None, usable, n_train, n_events


def score_from_cox(cph, test_df: pd.DataFrame, covs_used: list[str]) -> pd.Series:
    """
    Predict log-partial hazard for test_df participants.
    Returns NaN for participants with any missing covariate.
    """
    if cph is None or not covs_used:
        return pd.Series(np.nan, index=test_df.index)
    available = test_df[covs_used].dropna()
    result = pd.Series(np.nan, index=test_df.index, dtype=float)
    if len(available) > 0:
        try:
            preds = cph.predict_log_partial_hazard(available)
            result.loc[available.index] = preds.values
        except Exception as exc:
            print(f"      WARN: prediction failed: {exc}")
    return result


def evaluate_scores(test_df: pd.DataFrame, score_col: str,
                    time_col: str, status_col: str) -> tuple:
    """
    Compute C-index with bootstrap 95% CI in test_df.

    Returns (c_index, ci_lo, ci_hi, n_eval, n_events_eval)
    """
    ci = c_index(test_df[time_col], test_df[status_col], test_df[score_col])
    ci_lo, ci_hi = bootstrap_c_index(
        test_df[time_col], test_df[status_col], test_df[score_col])

    clean = test_df[[time_col, status_col, score_col]].dropna()
    clean = clean[clean[time_col] > 0]
    n_eval  = len(clean)
    n_events = int((clean[status_col] == 1).sum())
    return ci, ci_lo, ci_hi, n_eval, n_events


def calculate_top_quartile_cuminc(test_df: pd.DataFrame, score_col: str,
                                   time_col: str, status_col: str) -> tuple:
    """
    Define the top score quartile in test_df, compute KM 10-yr cumulative incidence.
    The quartile threshold is derived from test_df (evaluation set) only.

    Returns (n_all, events_all, p_all, n_topq, events_topq, p_topq)
    """
    clean = test_df[[time_col, status_col, score_col]].dropna()
    clean = clean[clean[time_col] > 0]

    n_all    = len(clean)
    ev_all   = int((clean[status_col] == 1).sum())
    p_all    = km_cumulative_incidence(clean[time_col], clean[status_col], KM_HORIZON)

    if n_all == 0:
        return n_all, ev_all, p_all, 0, 0, np.nan

    thr   = clean[score_col].quantile(0.75)
    topq  = clean[clean[score_col] >= thr]

    n_topq  = len(topq)
    ev_topq = int((topq[status_col] == 1).sum())
    p_topq  = km_cumulative_incidence(topq[time_col], topq[status_col], KM_HORIZON)

    return n_all, ev_all, p_all, n_topq, ev_topq, p_topq


def calculate_theoretical_ss_reduction(p_all: float, p_topq: float,
                                        hr: float = HR_DESIGN) -> tuple:
    """
    Theoretical sample-size reduction (%) from top-quartile enrichment using
    a fixed design HR (HR_DESIGN = 0.80), 80% power, two-sided alpha = 0.05.
    Identical assumptions to 03b_enrichment_survival_ss.py.

    Returns (n_per_arm_all, n_per_arm_topq, pct_reduction)
    pct_reduction = 100 x (1 - n_topq / n_all); positive = enrichment reduces SS.
    """
    n_all  = n_per_arm_schoenfeld(p_all,  hr, power=POWER, alpha=ALPHA)
    n_topq = n_per_arm_schoenfeld(p_topq, hr, power=POWER, alpha=ALPHA)

    if pd.isna(n_all) or pd.isna(n_topq) or n_all == 0:
        return n_all, n_topq, np.nan

    pct = round(100.0 * (1.0 - n_topq / n_all), 2)
    return n_all, n_topq, pct


# ============================================================================
# SENSITIVITY A: CLINICAL MODEL COMPARISON
# ============================================================================

def run_clinical_model_sensitivity(df: pd.DataFrame, train_eids: set, test_eids: set,
                                    out_dir: str,
                                    replot: bool = False) -> None:
    """
    Compare PRS / ProRS / Combined / clinical models on C-index, top-quartile
    cumulative incidence, and theoretical sample-size reduction.

    Fitting: clinical Cox models are fit in the proteomics TRAIN split.
    Evaluation: all metrics computed in the proteomics TEST split.

    The showcase clinical/family-history cache is loaded here on demand —
    only when outputs do not already exist.
    """
    print("\n" + "=" * 70)
    print("SENSITIVITY A: CLINICAL MODEL COMPARISON")
    print("=" * 70)

    out_paths = [
        os.path.join(out_dir, "sensitivity_clinical_models_cindex.csv"),
        os.path.join(out_dir, "sensitivity_clinical_models_top_quartile_incidence.csv"),
        os.path.join(out_dir, "sensitivity_clinical_models_sample_size_reduction.csv"),
    ]
    if replot or all(os.path.exists(p) for p in out_paths):
        print("  Outputs exist — skipping computation, regenerating figures.")
        _plot_ss_reduction_comparison(pd.read_csv(out_paths[2]), FIG_DIR)
        _plot_cindex_comparison(pd.read_csv(out_paths[0]), FIG_DIR)
        return

    print("\nLoading showcase clinical / family-history fields (cached)...")
    showcase_df = load_cached_showcase()

    print("\nDeriving clinical variables...")
    df = define_clinical_variables(df, showcase_df)
    df = make_family_history_variables(df, showcase_df)

    specs = get_clinical_model_specs()

    cindex_rows: list[dict] = []
    topq_rows:   list[dict] = []
    ss_rows:     list[dict] = []

    for disease in DISEASES:
        time_col   = f"{disease}_time"
        status_col = f"{disease}_status"

        if time_col not in df.columns or status_col not in df.columns:
            print(f"\n{disease}: SKIP — time/status missing")
            continue

        print(f"\n{'─'*60}\n{disease}")

        # Sex restriction
        sex_r = SEX_RESTRICT.get(disease)
        if sex_r == "female":
            ddf = df[df.get("is_female", pd.Series(1, index=df.index)) == 1].copy()
        elif sex_r == "male":
            ddf = df[df.get("is_male", pd.Series(1, index=df.index)) == 1].copy()
        else:
            ddf = df.copy()

        ddf = ddf[ddf[status_col].notna() & ddf[time_col].notna()].copy()

        train_df = ddf[ddf["eid"].isin(train_eids)]
        test_df  = ddf[ddf["eid"].isin(test_eids)]

        print(f"  Train n={len(train_df):,}  Test n={len(test_df):,}  "
              f"Test events={(test_df[status_col]==1).sum():,}")

        # Models to evaluate: (model_key, covariates_or_None, precomputed_score_col_or_None)
        models: list[tuple] = []

        # Genomic / proteomic scores — no fitting needed
        for st in SCORE_TYPES:
            sc_col = f"{st}_{disease}"
            if sc_col in ddf.columns:
                models.append((st, None, sc_col))
            else:
                print(f"  WARN: {sc_col} not in data — skipping")

        # Universal clinical models
        for mkey in ["age_sex", "age_sex_bmi_smk"]:
            covs = list(specs[mkey][disease])
            # Drop is_male for sex-restricted diseases (it is constant)
            if sex_r in ("female", "male") and "is_male" in covs:
                covs.remove("is_male")
            models.append((mkey, covs, None))

        # Disease-specific clinical model
        if disease in specs["clinical"]:
            clin_covs = list(specs["clinical"][disease])
            if disease == "BC":
                print("  NOTE (BC): no reproductive variables in pipeline — "
                      "model uses age + BMI + fh_breast_cancer only")
            models.append(("clinical", clin_covs, None))

            # Clinical + each score
            for st in SCORE_TYPES:
                sc_col_ext = f"{st}_{disease}"
                if sc_col_ext in ddf.columns:
                    models.append((f"clinical_{st.lower()}", clin_covs + [sc_col_ext], None))

        # Evaluate each model
        for model_key, covs, precomputed_col in models:
            if precomputed_col is not None:
                # Score already in DataFrame
                score_col    = precomputed_col
                n_train_cc   = int(train_df[precomputed_col].notna().sum())
                ev_train_cc  = int(
                    (train_df.loc[train_df[precomputed_col].notna(), status_col] == 1).sum()
                )
                test_eval    = test_df
            else:
                # Fit Cox in train set, score test set
                print(f"  Fitting {model_key}...")
                cph, covs_used, n_train_cc, ev_train_cc = fit_clinical_cox(
                    train_df, time_col, status_col, covs)

                if not covs_used:
                    continue

                tmp_col  = f"__score_{model_key}__"
                test_eval = test_df.copy()
                test_eval[tmp_col] = score_from_cox(cph, test_eval, covs_used)
                score_col = tmp_col

            # C-index
            ci, ci_lo, ci_hi, n_eval, ev_eval = evaluate_scores(
                test_eval, score_col, time_col, status_col)

            # Top-quartile cumulative incidence
            n_all, ev_all, p_all, n_topq, ev_topq, p_topq = calculate_top_quartile_cuminc(
                test_eval, score_col, time_col, status_col)

            # Theoretical SS reduction
            n_ss_all, n_ss_topq, pct_red = calculate_theoretical_ss_reduction(p_all, p_topq)

            label = f"{model_key:25s} C={ci:.3f}  topQ_cum_inc={p_topq:.3f}  SS_red={pct_red:.1f}%"
            print(f"    {label}")

            base = dict(disease=disease, model=model_key)

            cindex_rows.append({
                **base,
                "train_n": n_train_cc, "train_events": ev_train_cc,
                "test_n": n_eval, "test_events": ev_eval,
                "c_index": round(ci, 4) if pd.notna(ci) else np.nan,
                "c_index_lower": round(ci_lo, 4) if pd.notna(ci_lo) else np.nan,
                "c_index_upper": round(ci_hi, 4) if pd.notna(ci_hi) else np.nan,
            })

            topq_rows.append({
                **base,
                "eval_n": n_all, "eval_events": ev_all,
                "top_quartile_n": n_topq, "top_quartile_events": ev_topq,
                "unselected_10yr_cuminc": round(p_all, 4) if pd.notna(p_all) else np.nan,
                "top_quartile_10yr_cuminc": round(p_topq, 4) if pd.notna(p_topq) else np.nan,
            })

            ss_rows.append({
                **base,
                "unselected_10yr_cuminc": round(p_all, 4) if pd.notna(p_all) else np.nan,
                "top_quartile_10yr_cuminc": round(p_topq, 4) if pd.notna(p_topq) else np.nan,
                "theoretical_sample_size_unselected": int(n_ss_all) if pd.notna(n_ss_all) else np.nan,
                "theoretical_sample_size_top_quartile": int(n_ss_topq) if pd.notna(n_ss_topq) else np.nan,
                "theoretical_sample_size_reduction_percent": pct_red,
            })

    # Save CSVs
    for df_out, fname in [
        (pd.DataFrame(cindex_rows), "sensitivity_clinical_models_cindex.csv"),
        (pd.DataFrame(topq_rows),   "sensitivity_clinical_models_top_quartile_incidence.csv"),
        (pd.DataFrame(ss_rows),     "sensitivity_clinical_models_sample_size_reduction.csv"),
    ]:
        path = os.path.join(out_dir, fname)
        df_out.to_csv(path, index=False)
        print(f"\nSaved: {path}  ({len(df_out)} rows)")

    # Figures
    ss_df = pd.DataFrame(ss_rows)
    if not ss_df.empty:
        _plot_ss_reduction_comparison(ss_df, FIG_DIR)
        _plot_cindex_comparison(pd.DataFrame(cindex_rows), FIG_DIR)


# ============================================================================
# FIGURES
# ============================================================================

def _plot_ss_reduction_comparison(ss_df: pd.DataFrame, fig_dir: str) -> None:
    """
    Horizontal bar chart: theoretical sample-size reduction (%) by disease and model.
    Primary models shown: PRS, ProRS, Combined, age+sex, age+sex+bmi+smk, clinical.
    """
    primary_models = ["PRS", "ProRS", "Combined",
                      "age_sex", "age_sex_bmi_smk", "clinical"]

    plot_df = ss_df[ss_df["model"].isin(primary_models)].copy()
    diseases_present = [d for d in DISEASES
                        if d in plot_df["disease"].values]

    n_dis   = len(diseases_present)
    n_mod   = len(primary_models)
    bar_h   = 0.12
    group_h = bar_h * (n_mod + 1)
    fig_h   = max(5, n_dis * group_h * 1.6)

    fig, ax = plt.subplots(figsize=(8.5, fig_h))

    y_ticks, y_labels = [], []

    for d_idx, disease in enumerate(reversed(diseases_present)):
        group_centre = d_idx * group_h
        y_ticks.append(group_centre)
        y_labels.append(DISEASE_FULL.get(disease, disease))

        for m_idx, model_key in enumerate(primary_models):
            row = plot_df[(plot_df["disease"] == disease) & (plot_df["model"] == model_key)]
            if row.empty:
                continue
            val = float(row["theoretical_sample_size_reduction_percent"].values[0])
            if pd.isna(val):
                continue

            y = group_centre + (m_idx - n_mod / 2) * bar_h
            color = MODEL_COLORS.get(model_key, "#555555")
            ax.barh(y, val, height=bar_h * 0.85, color=color, alpha=0.85, left=0)

    ax.axvline(0, lw=0.8, color="#333333")
    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel("Theoretical sample-size reduction vs unselected (%)\n"
                  f"[fixed HR = {HR_DESIGN}, 80% power, 10-yr endpoint, top quartile]",
                  fontsize=8)
    ax.set_title("Enrichment efficiency: genomic vs clinical risk models", pad=8)

    handles = [mpatches.Patch(color=MODEL_COLORS[m], label=MODEL_LABELS[m])
               for m in primary_models if m in MODEL_COLORS]
    ax.legend(handles=handles, frameon=False, fontsize=7.5,
              loc="lower right", bbox_to_anchor=(1.0, 0.0))
    ax.grid(axis="x", alpha=0.2, lw=0.5)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(fig_dir, f"figS_ss_reduction_comparison.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved {path}")
    plt.close(fig)


def _plot_cindex_comparison(ci_df: pd.DataFrame, fig_dir: str) -> None:
    """Dot plot of C-index by disease and model (supplementary figure)."""
    primary_models = ["PRS", "ProRS", "Combined",
                      "age_sex", "age_sex_bmi_smk", "clinical"]

    plot_df = ci_df[ci_df["model"].isin(primary_models)].copy()
    diseases_present = [d for d in DISEASES if d in plot_df["disease"].values]

    n_dis = len(diseases_present)
    n_mod = len(primary_models)
    jitter = 0.12

    fig, ax = plt.subplots(figsize=(10, max(4, n_dis * 0.65)))

    for d_idx, disease in enumerate(diseases_present):
        for m_idx, model_key in enumerate(primary_models):
            row = plot_df[(plot_df["disease"] == disease) & (plot_df["model"] == model_key)]
            if row.empty:
                continue
            ci_val = float(row["c_index"].values[0])
            ci_lo  = float(row["c_index_lower"].values[0])
            ci_hi  = float(row["c_index_upper"].values[0])
            if pd.isna(ci_val):
                continue

            x     = d_idx + (m_idx - n_mod / 2) * jitter / n_mod
            color = MODEL_COLORS.get(model_key, "#555555")
            ax.scatter(x, ci_val, color=color, s=28, zorder=3)
            if pd.notna(ci_lo) and pd.notna(ci_hi):
                ax.plot([x, x], [ci_lo, ci_hi], color=color, lw=1.2, alpha=0.6)

    ax.axhline(0.5, ls=":", lw=0.8, color="#aaaaaa")
    ax.set_xticks(range(n_dis))
    ax.set_xticklabels([DISEASE_FULL.get(d, d) for d in diseases_present],
                       rotation=30, ha="right", fontsize=7.5)
    ax.set_ylabel("C-index (test set)", fontsize=8)
    ax.set_title("Discrimination: genomic vs clinical risk models", pad=8)

    handles = [mpatches.Patch(color=MODEL_COLORS[m], label=MODEL_LABELS[m])
               for m in primary_models if m in MODEL_COLORS]
    ax.legend(handles=handles, frameon=False, fontsize=7.5, ncol=2,
              loc="upper right")
    ax.grid(axis="y", alpha=0.2, lw=0.5)

    fig.tight_layout()
    for ext in ("png", "pdf"):
        path = os.path.join(fig_dir, f"figS_cindex_comparison.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved {path}")
    plt.close(fig)


# ============================================================================
# SENSITIVITY B: PRS FULL UKB vs UKB-PPP
# ============================================================================

OUT_3B = os.path.join(BASE, "output", "03b_enrichment")


def run_prs_full_ukb_vs_ukbppp_sensitivity(df_full: pd.DataFrame,
                                            out_dir: str,
                                            replot: bool = False) -> None:
    """
    Representativeness check: do PRS enrichment patterns in the full UKB match
    those in the UKB-PPP proteomics test set?

    Test-set metrics are read directly from 03b_enrichment outputs (already computed
    with bootstrap 95% CI using the same methodology). This avoids re-running any
    bootstrap calculation.

    Full-UKB metrics use point estimates only — no bootstrap. With n~500k the
    standard error on the C-index is <0.001, so a CI adds no interpretable information.

    Columns: disease, cohort, n, n_events, c_index, c_index_lower, c_index_upper,
             unselected_10yr_cuminc, top_quartile_10yr_cuminc,
             theoretical_ss_reduction_pct.
    c_index_lower/upper are NaN for full_ukb (point estimate only).
    """
    print("\n" + "=" * 70)
    print("SENSITIVITY B: PRS — FULL UKB vs UKB-PPP (test set)")
    print("=" * 70)

    out_path = os.path.join(out_dir, "sensitivity_prs_full_ukb_vs_ukbppp.csv")
    if replot or os.path.exists(out_path):
        print("  Output exists — skipping. (No figure for this sensitivity.)")
        return

    rows: list[dict] = []

    # ── Test-set rows: read from 03b outputs ─────────────────────────────────
    print("\n[B.1] Reading UKB-PPP test-set metrics from 03b outputs...")
    try:
        perf = pd.read_csv(os.path.join(OUT_3B, "score_performance.csv"))
        inc  = pd.read_csv(os.path.join(OUT_3B, "incidence_by_threshold.csv"))
        ss   = pd.read_csv(os.path.join(OUT_3B, "sample_size_by_threshold.csv"))

        for disease in DISEASES:
            pr = perf[(perf["disease"] == disease) & (perf["score_type"] == "PRS")]
            if pr.empty:
                continue
            r = pr.iloc[0]

            inc_all = inc[(inc["disease"] == disease) & (inc["score_type"] == "PRS") &
                          (inc["stratum"] == "All")]
            inc_topq = inc[(inc["disease"] == disease) & (inc["score_type"] == "PRS") &
                           (inc["stratum"] == "Top 25%")]
            ss_topq  = ss[(ss["disease"] == disease) & (ss["score_type"] == "PRS") &
                          (ss["stratum"] == "Top 25%") & (ss["horizon_years"] == 10.0)]

            p_all  = float(inc_all["cum_inc_10yr"].values[0])  if not inc_all.empty  else np.nan
            p_topq = float(inc_topq["cum_inc_10yr"].values[0]) if not inc_topq.empty else np.nan
            pct_red = float(ss_topq["sample_size_reduction_pct_vs_all_ref"].values[0]) \
                      if not ss_topq.empty else np.nan

            rows.append({
                "disease": disease, "cohort": "ukbppp_test",
                "n": int(r["n"]), "n_events": int(r["events"]),
                "c_index":       round(float(r["c_index"]),       4),
                "c_index_lower": round(float(r["c_index_ci_lo"]), 4),
                "c_index_upper": round(float(r["c_index_ci_hi"]), 4),
                "unselected_10yr_cuminc":       round(p_all,  4) if pd.notna(p_all)  else np.nan,
                "top_quartile_10yr_cuminc":     round(p_topq, 4) if pd.notna(p_topq) else np.nan,
                "theoretical_ss_reduction_pct": round(pct_red, 2) if pd.notna(pct_red) else np.nan,
            })
            print(f"  {disease:4s} ukbppp_test   n={int(r['n']):6,}  "
                  f"C={float(r['c_index']):.3f}  topQ={p_topq:.3f}  SS_red={pct_red:.1f}%")
    except Exception as exc:
        print(f"  WARNING: could not read 03b outputs — {exc}")

    # ── Full UKB rows: point estimates only ──────────────────────────────────
    print("\n[B.2] Computing full-UKB PRS point estimates (no bootstrap)...")
    for disease in DISEASES:
        time_col   = f"{disease}_time"
        status_col = f"{disease}_status"
        prs_col    = f"PRS_{disease}"

        if not all(c in df_full.columns for c in [time_col, status_col, prs_col]):
            print(f"  {disease}: SKIP — missing columns in df_full")
            continue

        sex_r = SEX_RESTRICT.get(disease)
        if sex_r == "female":
            base_df = df_full[df_full["is_female"] == 1] if "is_female" in df_full.columns \
                      else df_full
        elif sex_r == "male":
            base_df = df_full[df_full["is_male"] == 1] if "is_male" in df_full.columns \
                      else df_full
        else:
            base_df = df_full

        elig = base_df[base_df[status_col].notna() & base_df[time_col].notna()].copy()

        ci_val = c_index(elig[time_col], elig[status_col], elig[prs_col])
        n_all, ev_all, p_all, n_topq, ev_topq, p_topq = \
            calculate_top_quartile_cuminc(elig, prs_col, time_col, status_col)
        _, _, pct_red = calculate_theoretical_ss_reduction(p_all, p_topq)

        rows.append({
            "disease": disease, "cohort": "full_ukb",
            "n": n_all, "n_events": ev_all,
            "c_index":       round(ci_val, 4) if pd.notna(ci_val) else np.nan,
            "c_index_lower": np.nan,   # point estimate only; n~500k makes CI <0.001
            "c_index_upper": np.nan,
            "unselected_10yr_cuminc":       round(p_all,  4) if pd.notna(p_all)  else np.nan,
            "top_quartile_10yr_cuminc":     round(p_topq, 4) if pd.notna(p_topq) else np.nan,
            "theoretical_ss_reduction_pct": round(pct_red, 2) if pd.notna(pct_red) else np.nan,
        })
        print(f"  {disease:4s} full_ukb       n={n_all:6,}  "
              f"C={ci_val:.3f}  topQ={p_topq:.3f}  SS_red={pct_red:.1f}%")

    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}  ({len(rows)} rows)")


# ============================================================================
# SENSITIVITY D: TRAIN/TEST INCIDENCE STABILITY BY SCORE DECILE
# ============================================================================

def run_train_test_incidence_stability_sensitivity(df: pd.DataFrame,
                                                    train_eids: set,
                                                    test_eids: set,
                                                    out_dir: str,
                                                    replot: bool = False) -> None:
    """
    For ProRS, Combined (and PRS where available), compare observed 10-year KM
    cumulative incidence by score decile between the proteomics train and test splits.

    This shows that the incidence gradient is preserved in held-out data.
    NOTE: this is NOT calibration (no predicted risk vs observed risk comparison).
    It is observed incidence across score deciles.
    """
    print("\n" + "=" * 70)
    print("SENSITIVITY D: TRAIN/TEST INCIDENCE STABILITY BY SCORE DECILE")
    print("=" * 70)

    out_path = os.path.join(out_dir, "sensitivity_train_test_decile_incidence.csv")
    if replot or os.path.exists(out_path):
        print("  Output exists — skipping computation, regenerating figures.")
        _plot_decile_stability(pd.read_csv(out_path), FIG_DIR)
        return

    rows: list[dict] = []

    for disease in DISEASES:
        time_col   = f"{disease}_time"
        status_col = f"{disease}_status"
        if time_col not in df.columns:
            continue

        sex_r = SEX_RESTRICT.get(disease)
        if sex_r == "female":
            ddf = df[df.get("is_female", pd.Series(1, index=df.index)) == 1].copy()
        elif sex_r == "male":
            ddf = df[df.get("is_male", pd.Series(1, index=df.index)) == 1].copy()
        else:
            ddf = df.copy()

        ddf = ddf[ddf[status_col].notna() & ddf[time_col].notna()]

        for st in SCORE_TYPES:
            score_col = f"{st}_{disease}"
            if score_col not in ddf.columns:
                continue

            for split_label, split_eids in [("train", train_eids), ("test", test_eids)]:
                sdf = ddf[ddf["eid"].isin(split_eids)].copy()
                valid = sdf[[time_col, status_col, score_col]].dropna()
                valid = valid[valid[time_col] > 0]
                if len(valid) < MIN_N:
                    continue

                # Compute decile labels using quantile cut
                try:
                    valid["decile"] = pd.qcut(
                        valid[score_col], q=10, labels=False, duplicates="drop"
                    ) + 1   # 1–10
                except ValueError:
                    continue

                for dec in range(1, 11):
                    dec_df = valid[valid["decile"] == dec]
                    if len(dec_df) < 10:
                        continue
                    p = km_cumulative_incidence(
                        dec_df[time_col], dec_df[status_col], KM_HORIZON)
                    rows.append({
                        "disease":   disease,
                        "score":     st,
                        "split":     split_label,
                        "decile":    dec,
                        "n":         len(dec_df),
                        "events":    int((dec_df[status_col] == 1).sum()),
                        "cum_inc_10yr": round(p, 4) if pd.notna(p) else np.nan,
                    })

    out_path = os.path.join(out_dir, "sensitivity_train_test_decile_incidence.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"  Saved: {out_path}  ({len(rows)} rows)")

    # Optional figure: top decile and top quartile incidence, train vs test
    _plot_decile_stability(pd.DataFrame(rows), FIG_DIR)


def _plot_decile_stability(decile_df: pd.DataFrame, fig_dir: str) -> None:
    """Line plot of observed incidence by decile, train vs test, for ProRS."""
    if decile_df.empty:
        return

    diseases_present = [d for d in DISEASES if d in decile_df["disease"].values]
    n_dis = len(diseases_present)
    ncols = min(5, n_dis)
    nrows = int(np.ceil(n_dis / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * 3.2, nrows * 2.8),
                             squeeze=False)
    fig.suptitle("Observed 10-yr cumulative incidence by score decile: train vs test",
                 fontsize=10)

    for idx, disease in enumerate(diseases_present):
        ri, ci = divmod(idx, ncols)
        ax = axes[ri][ci]

        for st, ls in [("ProRS", "-"), ("Combined", "--"), ("PRS", ":")]:
            for split, color in [("train", "#e41a1c"), ("test", "#377eb8")]:
                sub = decile_df[
                    (decile_df["disease"] == disease) &
                    (decile_df["score"] == st) &
                    (decile_df["split"] == split)
                ].sort_values("decile")
                if sub.empty:
                    continue
                label = f"{st} ({split})" if st == "ProRS" else None
                ax.plot(sub["decile"], sub["cum_inc_10yr"] * 100,
                        color=color, ls=ls, lw=1.4, label=label)

        ax.set_title(DISEASE_FULL.get(disease, disease), fontsize=8)
        ax.set_xlabel("Score decile", fontsize=7)
        ax.set_ylabel("10-yr cum. inc. (%)", fontsize=7)
        ax.set_xticks([1, 5, 10])
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.15, lw=0.5)

    for idx in range(len(diseases_present), nrows * ncols):
        ri, ci = divmod(idx, ncols)
        axes[ri][ci].set_visible(False)

    # Shared legend
    handles = [
        plt.Line2D([0], [0], color="#e41a1c", lw=1.4, label="Train"),
        plt.Line2D([0], [0], color="#377eb8", lw=1.4, label="Test"),
        plt.Line2D([0], [0], color="#555555", lw=1.4, ls="-",  label="ProRS"),
        plt.Line2D([0], [0], color="#555555", lw=1.4, ls="--", label="Combined"),
        plt.Line2D([0], [0], color="#555555", lw=1.4, ls=":",  label="PRS"),
    ]
    fig.legend(handles=handles, frameon=False, fontsize=7.5, ncol=5,
               loc="lower center", bbox_to_anchor=(0.5, -0.02))

    fig.tight_layout(rect=[0, 0.03, 1, 0.97])
    for ext in ("png", "pdf"):
        path = os.path.join(fig_dir, f"figS_decile_stability.{ext}")
        fig.savefig(path, bbox_inches="tight")
        print(f"  Saved {path}")
    plt.close(fig)


# ============================================================================
# SENSITIVITY E: EARLY-EVENT EXCLUSION (2-YEAR LANDMARK)
# ============================================================================

def run_early_event_exclusion_sensitivity(df: pd.DataFrame,
                                           test_eids: set,
                                           out_dir: str,
                                           replot: bool = False) -> None:
    """
    Exclude test-set participants who experience the endpoint within
    EARLY_EXCLUSION_YEARS (= 2) years of baseline.  Recompute top-quartile
    cumulative incidence and theoretical sample-size reduction.

    This is NOT a formal landmark analysis (time origin is not shifted to 2 years).
    It assesses whether ProRS enrichment is driven by near-term / subclinical disease.

    Covariates: PRS, ProRS, Combined (no clinical model re-fitting).
    """
    print("\n" + "=" * 70)
    print(f"SENSITIVITY E: EARLY-EVENT EXCLUSION (excl. events within "
          f"{EARLY_EXCLUSION_YEARS:.0f} yrs)")
    print("=" * 70)

    out_path = os.path.join(out_dir, "sensitivity_early_event_exclusion.csv")
    if replot or os.path.exists(out_path):
        print("  Output exists — skipping computation. (No figure for this sensitivity.)")
        return

    rows: list[dict] = []

    for disease in DISEASES:
        time_col   = f"{disease}_time"
        status_col = f"{disease}_status"
        if time_col not in df.columns:
            continue

        sex_r = SEX_RESTRICT.get(disease)
        if sex_r == "female":
            ddf = df[df.get("is_female", pd.Series(1, index=df.index)) == 1].copy()
        elif sex_r == "male":
            ddf = df[df.get("is_male", pd.Series(1, index=df.index)) == 1].copy()
        else:
            ddf = df.copy()

        ddf = ddf[ddf[status_col].notna() & ddf[time_col].notna()]
        test_df = ddf[ddf["eid"].isin(test_eids)].copy()

        # Early-event exclusion mask
        early = (test_df[status_col] == 1) & (test_df[time_col] < EARLY_EXCLUSION_YEARS)
        test_excl = test_df[~early].copy()

        n_removed = early.sum()

        for st in SCORE_TYPES:
            score_col = f"{st}_{disease}"
            if score_col not in test_excl.columns:
                continue

            # Original (full test set)
            n_all_o, ev_all_o, p_all_o, n_topq_o, ev_topq_o, p_topq_o = \
                calculate_top_quartile_cuminc(test_df, score_col, time_col, status_col)
            _, _, pct_red_o = calculate_theoretical_ss_reduction(p_all_o, p_topq_o)

            # Early-excluded
            n_all_e, ev_all_e, p_all_e, n_topq_e, ev_topq_e, p_topq_e = \
                calculate_top_quartile_cuminc(test_excl, score_col, time_col, status_col)
            _, _, pct_red_e = calculate_theoretical_ss_reduction(p_all_e, p_topq_e)

            rows.append({
                "disease":   disease,
                "score":     st,
                "n_early_events_excluded": int(n_removed),
                # Original
                "original_unselected_10yr_cuminc":   round(p_all_o,  4) if pd.notna(p_all_o)  else np.nan,
                "original_top_quartile_10yr_cuminc": round(p_topq_o, 4) if pd.notna(p_topq_o) else np.nan,
                "original_ss_reduction_pct":         pct_red_o,
                # After exclusion
                "excl2yr_unselected_10yr_cuminc":    round(p_all_e,  4) if pd.notna(p_all_e)  else np.nan,
                "excl2yr_top_quartile_10yr_cuminc":  round(p_topq_e, 4) if pd.notna(p_topq_e) else np.nan,
                "excl2yr_ss_reduction_pct":          pct_red_e,
            })
            print(f"  {disease:4s} {st:9s}  excl={n_removed:4d}  "
                  f"SS_red: {pct_red_o:.1f}% → {pct_red_e:.1f}%")

    out_path = os.path.join(out_dir, "sensitivity_early_event_exclusion.csv")
    pd.DataFrame(rows).to_csv(out_path, index=False)
    print(f"\nSaved: {out_path}")


# ============================================================================


# ============================================================================
# MAIN
# ============================================================================

def main() -> None:
    import argparse
    parser = argparse.ArgumentParser(description="Step 8: Sensitivity analyses")
    parser.add_argument(
        "--replot", action="store_true",
        help="Skip all computation; regenerate figures from existing CSVs only."
    )
    args = parser.parse_args()
    replot = args.replot

    print("=" * 70)
    print("STEP 08: SENSITIVITY ANALYSES")
    if replot:
        print("  Mode: REPLOT ONLY (computation skipped)")
    print("=" * 70)

    df_full, df_prot, train_eids, test_eids = load_inputs()

    # ── Sensitivity A: clinical model comparison ──────────────────────────────
    # Showcase cache loaded inside this function, only if outputs don't exist.
    run_clinical_model_sensitivity(
        df_prot, train_eids, test_eids, OUT_DIR, replot=replot)

    # ── Sensitivity B: PRS full UKB vs UKB-PPP ───────────────────────────────
    # Test-set metrics read from 03b outputs. Full-UKB: point estimate only.
    run_prs_full_ukb_vs_ukbppp_sensitivity(df_full, OUT_DIR, replot=replot)

    # ── Sensitivity D: train/test incidence stability by score decile ─────────
    run_train_test_incidence_stability_sensitivity(
        df_prot, train_eids, test_eids, OUT_DIR, replot=replot)

    # ── Sensitivity E: early-event exclusion (2-year landmark) ───────────────
    run_early_event_exclusion_sensitivity(df_prot, test_eids, OUT_DIR, replot=replot)

    print("\n" + "=" * 70)
    print("STEP 08 COMPLETE")
    print("Outputs saved to:", OUT_DIR)
    print("=" * 70)


if __name__ == "__main__":
    main()
