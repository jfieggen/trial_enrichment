#!/usr/bin/env python3
"""
01_phenotyping.py — Disease phenotyping for PRS vs Proteomic enrichment study.

Reads UK Biobank HES, cancer registry, showcase (with PRS), and death data.
Defines 11 incident disease endpoints with prevalent-case exclusion.
Also incorporates baseline self-reported prevalent disease, smoking, and BMI.

Outputs phenotype file + PRS values for downstream analysis.
"""

import os
import json
import warnings
import re
import numpy as np
import pandas as pd
from datetime import timedelta

warnings.filterwarnings("ignore", category=FutureWarning)

# ============================================================================
# PATHS
# ============================================================================
CANCER_REGISTRY = ""
HES_PATH        = ""
SHOWCASE_PATH   = ""
DEATH_PATH      = ""
WITHDRAWALS     = ""

PROT_TRAIN = ""
PROT_TEST  = ""

OUT_DIR = ""
os.makedirs(OUT_DIR, exist_ok=True)

WASHOUT_DAYS = 90
ADMIN_CENSOR = pd.Timestamp("2022-05-31")

# ============================================================================
# SHOWCASE COLUMN MAPPING
# Internal names after normalising raw UKB header names to hyphen form
# ============================================================================
SHOWCASE_RENAME = {
    "31-0.0":     "sex",
    "21022-0.0":  "age_at_recruitment",
    "53-0.0":     "baseline_date",
    "191-0.0":    "date_lost_followup",
    "20116-0.0":  "smoking_status",
    "21001-0.0":  "bmi",
}

PRS_COL_MAP = {
    "26206-0.0": "PRS_AD",
    "26212-0.0": "PRS_AF",
    "26218-0.0": "PRS_CRC",
    "26220-0.0": "PRS_BC",
    "26227-0.0": "PRS_CAD",
    "26229-0.0": "PRS_CD",
    "26248-0.0": "PRS_ISS",
    "26267-0.0": "PRS_PC",
    "26285-0.0": "PRS_T2D",
    "26289-0.0": "PRS_VTE",
}

# ============================================================================
# DISEASE DEFINITIONS
# NOTE:
# - Existing endpoint variable names are preserved.
# - Cancers still use BOTH HES + cancer registry.
# - Self-reported disease is used only for prevalent disease exclusion.
# ============================================================================
DISEASES = [
    {
        "name": "CAD",
        "full_name": "Coronary artery disease",
        "icd10": [r"^I21", r"^I22", r"^I23", r"^I25"],
        "icd10_excl": [r"^I252"],
        "icd9": [r"^41[0-4]"],
        "source": "hes",
        "sex_restrict": None,
        # More specific self-report than broad 'heart/cardiac problem'
        "self_report_codes": [1074, 1075],  # angina, MI
        "self_report_source": "non_cancer",
        "trial_emulation": {
            "gene": "PCSK9",
            "variant": "p.Arg46Leu",
            "rsid": "rs11591147",
        },
    },
    {
        "name": "T2D",
        "full_name": "Type 2 diabetes",
        "icd10": [r"^E11"],
        "icd10_excl": [],
        "icd9": [r"^250.[02468]"],
        "source": "hes",
        "sex_restrict": None,
        # Keep specific to T2D / probable diabetes; do not include T1/gestational
        "self_report_codes": [1220, 1223],  # diabetes, type 2 diabetes
        "self_report_source": "non_cancer",
        "trial_emulation": None,
    },
    {
        "name": "AF",
        "full_name": "Atrial fibrillation",
        "icd10": [r"^I48"],
        "icd10_excl": [],
        "icd9": [r"^4273"],
        "source": "hes",
        "sex_restrict": None,
        # 1471 is specific AF; 1077 is broader arrhythmia
        "self_report_codes": [1471, 1077],
        "self_report_source": "non_cancer",
        "trial_emulation": None,
    },
    {
        "name": "BC",
        "full_name": "Breast cancer",
        "icd10": [r"^C50"],
        "icd10_excl": [],
        "icd9": [r"^174"],
        "source": "both",
        "sex_restrict": "Female",
        "self_report_codes": [1002],
        "self_report_source": "cancer",
        "trial_emulation": None,
    },
    {
        "name": "CRC",
        "full_name": "Colorectal cancer",
        "icd10": [r"^C18", r"^C19", r"^C20"],
        "icd10_excl": [],
        "icd9": [r"^15[3-4]"],
        "source": "both",
        "sex_restrict": None,
        # Includes user-requested anal cancer code 1021, though that is broader than classic CRC
        "self_report_codes": [1020, 1021, 1022, 1023],
        "self_report_source": "cancer",
        "trial_emulation": None,
    },
    {
        "name": "PC",
        "full_name": "Prostate cancer",
        "icd10": [r"^C61"],
        "icd10_excl": [],
        "icd9": [r"^185"],
        "source": "both",
        "sex_restrict": "Male",
        "self_report_codes": [1044],
        "self_report_source": "cancer",
        "trial_emulation": None,
    },
    {
        "name": "CD",
        "full_name": "Crohn's disease",
        "icd10": [r"^K50"],
        "icd10_excl": [],
        "icd9": [r"^555"],
        "source": "hes",
        "sex_restrict": None,
        # 1462 is most specific; 1461 broader IBD; 1459 non-specific colitis
        "self_report_codes": [1459, 1461, 1462],
        "self_report_source": "non_cancer",
        "trial_emulation": {
            "gene": "IL23R",
            "variant": "p.Arg381Gln",
            "rsid": "rs11209026",
        },
    },
    {
        "name": "VTE",
        "full_name": "Venous thromboembolism",
        "icd10": [r"^I26", r"^I80[123]", r"^I82"],
        "icd10_excl": [],
        "icd9": [r"^41[5-7]", r"^451", r"^453"],
        "source": "hes",
        "sex_restrict": None,
        "self_report_codes": [1068, 1093, 1094],
        "self_report_source": "non_cancer",
        "trial_emulation": None,
    },
    {
        "name": "ISS",
        "full_name": "Ischaemic stroke",
        "icd10": [r"^I63"],
        "icd10_excl": [],
        "icd9": [r"^434", r"^436"],
        "source": "hes",
        "sex_restrict": None,
        # 1583 specific ischaemic stroke; 1081 broader stroke code
        "self_report_codes": [1081, 1583],
        "self_report_source": "non_cancer",
        "trial_emulation": None,
    },
    {
        "name": "AD",
        "full_name": "Alzheimer's disease",
        "icd10": [r"^G30", r"^F00"],
        "icd10_excl": [],
        "icd9": [r"^3310"],
        "source": "hes",
        "sex_restrict": None,
        # broader than pure AD
        "self_report_codes": [1263],
        "self_report_source": "non_cancer",
        "trial_emulation": None,
    },
]

# ============================================================================
# HELPERS
# ============================================================================

def normalise_ukb_col(col):
    return str(col).strip().replace("_", "-")

def match_codes(series, patterns, exclude=None):
    """Boolean mask: matches any pattern, does NOT match any exclude pattern."""
    if not patterns:
        return pd.Series(False, index=series.index)
    s = series.astype(str).str.strip()
    mask = s.str.contains("|".join(patterns), case=False, na=False, regex=True)
    if exclude:
        mask = mask & ~s.str.contains("|".join(exclude), case=False, na=False, regex=True)
    return mask

def find_first_dx(hes, cancer, disease):
    """Find earliest diagnosis date per person from HES and/or cancer registry."""
    frames = []
    src = disease["source"]
    icd10 = disease["icd10"]
    excl = disease.get("icd10_excl", [])
    icd9 = disease.get("icd9", [])

    if src in ("hes", "both"):
        m = match_codes(hes["ICD10"], icd10, excl)
        if icd9 and "ICD9" in hes.columns:
            m = m | match_codes(hes["ICD9"], icd9)
        hits = hes.loc[m, ["eid", "date"]].copy()
        hits = hits.rename(columns={"date": "dx"})
        frames.append(hits)

    if src in ("cancer_registry", "both"):
        m = match_codes(cancer["ICD10"], icd10, excl)
        if icd9 and "ICD9" in cancer.columns:
            m = m | match_codes(cancer["ICD9"], icd9)
        hits = cancer.loc[m, ["eid", "date_diagnosis"]].copy()
        hits = hits.rename(columns={"date_diagnosis": "dx"})
        frames.append(hits)

    if not frames:
        return pd.DataFrame(columns=["eid", "first_dx"])

    df = pd.concat(frames, ignore_index=True)
    df["dx"] = pd.to_datetime(df["dx"], errors="coerce")
    df = df.dropna(subset=["dx"])

    return (
        df.groupby("eid")["dx"]
        .min()
        .reset_index()
        .rename(columns={"dx": "first_dx"})
    )

def get_prefix_cols(columns, prefix):
    """Return columns matching e.g. 20002-0.* sorted by array index."""
    out = [c for c in columns if c.startswith(prefix)]
    def keyfun(x):
        m = re.search(r"\.(\d+)$", x)
        return int(m.group(1)) if m else 9999
    return sorted(out, key=keyfun)

def build_self_report_prevalent(sc, code_cols, age_cols, codes, age_col="age_at_recruitment"):
    """
    Prevalent self-report at baseline.

    A participant is positive if:
    - any self-report code matches, and
    - age at diagnosis is <= age at recruitment when age is available.
      If age at diagnosis is missing, keep it as prevalent if the code is present.
    """
    if not code_cols:
        return pd.Series(False, index=sc.index)

    recruit_age = pd.to_numeric(sc[age_col], errors="coerce") if age_col in sc.columns else pd.Series(np.nan, index=sc.index)
    out = pd.Series(False, index=sc.index)

    n_pairs = min(len(code_cols), len(age_cols)) if age_cols else len(code_cols)

    if n_pairs == 0:
        for cc in code_cols:
            code_ser = pd.to_numeric(sc[cc], errors="coerce")
            out = out | code_ser.isin(codes)
        return out

    for i in range(n_pairs):
        cc = code_cols[i]
        ac = age_cols[i] if i < len(age_cols) else None

        code_ser = pd.to_numeric(sc[cc], errors="coerce")
        has_code = code_ser.isin(codes)

        if ac is not None and ac in sc.columns:
            age_ser = pd.to_numeric(sc[ac], errors="coerce")
            age_ok = age_ser.isna() | recruit_age.isna() | (age_ser <= recruit_age)
        else:
            age_ok = pd.Series(True, index=sc.index)

        out = out | (has_code & age_ok)

    return out

def phenotype_from_dates(pheno, first_dx_col, baseline_col="baseline_date", censor_col="censor_date", washout_days=90):
    """
    Build status/time/prevalent from first diagnosis date.
    """
    washout_td = pd.Timedelta(days=washout_days)
    cutoff = pheno[baseline_col] + washout_td

    has_dx = pheno[first_dx_col].notna()
    prevalent = has_dx & (pheno[first_dx_col] <= cutoff)
    incident = has_dx & (pheno[first_dx_col] > cutoff)
    no_dx = ~has_dx

    status = pd.Series(np.nan, index=pheno.index, dtype=float)
    etime = pd.Series(np.nan, index=pheno.index, dtype=float)

    if incident.any():
        status.loc[incident] = 1.0
        etime.loc[incident] = (
            (pheno.loc[incident, first_dx_col] - pheno.loc[incident, baseline_col]).dt.days / 365.25
        )

    if no_dx.any():
        status.loc[no_dx] = 0.0
        etime.loc[no_dx] = (
            (pheno.loc[no_dx, censor_col] - pheno.loc[no_dx, baseline_col]).dt.days / 365.25
        )

    if prevalent.any():
        status.loc[prevalent] = np.nan
        etime.loc[prevalent] = np.nan

    etime = etime.clip(lower=0)
    return status, etime, prevalent

def describe_icd10_patterns():
    return {
        "CAD": "I21, I22, I23, I25 (excluding I25.2)",
        "T2D": "E11",
        "AF": "I48",
        "BC": "C50",
        "CRC": "C18, C19, C20",
        "PC": "C61",
        "CD": "K50",
        "VTE": "I26, I80.1, I80.2, I80.3, I82",
        "ISS": "I63",
        "AD": "G30, F00",
        }

# ============================================================================
# MAIN
# ============================================================================

def main():
    print("=" * 70)
    print("STEP 1: PHENOTYPING")
    print("=" * 70)

    # ------------------------------------------------------------------
    # 1. Inspect showcase header and choose required columns
    # ------------------------------------------------------------------
    print("\nLoading showcase header...")
    header_raw = pd.read_csv(SHOWCASE_PATH, nrows=0).columns.tolist()
    header = [normalise_ukb_col(c) for c in header_raw]
    header_map = dict(zip(header, header_raw))

    fixed_needed = (
        ["eid"]
        + list(SHOWCASE_RENAME.keys())
        + list(PRS_COL_MAP.keys())
    )

    extra_prefixes = [
        "100074-0.",  # cancer self-report codes
        "20007-0.",   # cancer self-report age
        "20002-0.",   # non-cancer self-report codes
        "20009-0.",   # non-cancer self-report age
    ]

    dynamic_needed = []
    for p in extra_prefixes:
        dynamic_needed.extend([c for c in header if c.startswith(p)])

    requested_norm = fixed_needed + dynamic_needed
    usecols_raw = [header_map[c] for c in requested_norm if c in header_map]

    missing_fixed = [c for c in fixed_needed if c not in header_map]
    if missing_fixed:
        print(f"  WARNING: fixed showcase fields not found: {missing_fixed}")

    sc = pd.read_csv(SHOWCASE_PATH, usecols=usecols_raw, low_memory=False)
    sc.columns = [normalise_ukb_col(c) for c in sc.columns]
    print(f"  Raw showcase: {len(sc):,} rows, {len(sc.columns)} cols")

    rename_map = {}
    for raw_name, clean_name in SHOWCASE_RENAME.items():
        if raw_name in sc.columns:
            rename_map[raw_name] = clean_name
    for raw_name, clean_name in PRS_COL_MAP.items():
        if raw_name in sc.columns:
            rename_map[raw_name] = clean_name

    sc = sc.rename(columns=rename_map)
    print(f"  Renamed {len(rename_map)} columns")

    assert "baseline_date" in sc.columns, f"baseline_date missing after rename. Columns: {list(sc.columns)}"

    sc["baseline_date"] = pd.to_datetime(sc["baseline_date"], errors="coerce")
    sc = sc.dropna(subset=["baseline_date"])
    print(f"  Participants with valid baseline_date: {len(sc):,}")

    if "date_lost_followup" in sc.columns:
        sc["date_lost_followup"] = pd.to_datetime(sc["date_lost_followup"], errors="coerce")

    if "sex" in sc.columns:
        sc["sex"] = pd.to_numeric(sc["sex"], errors="coerce")
        sc["is_female"] = (sc["sex"] == 0).astype(int)
        sc["is_male"] = (sc["sex"] == 1).astype(int)
        print(f"  Female: {sc['is_female'].sum():,}  |  Male: {sc['is_male'].sum():,}")

    if "age_at_recruitment" in sc.columns:
        sc["age_at_recruitment"] = pd.to_numeric(sc["age_at_recruitment"], errors="coerce")

    if "smoking_status" in sc.columns:
        sc["smoking_status"] = pd.to_numeric(sc["smoking_status"], errors="coerce")
        # keep original coding except prefer-not-to-answer => NaN
        sc.loc[sc["smoking_status"] == -3, "smoking_status"] = np.nan

    if "bmi" in sc.columns:
        sc["bmi"] = pd.to_numeric(sc["bmi"], errors="coerce")

    # ------------------------------------------------------------------
    # 1.5 Remove Withdrawn Participants
    # ------------------------------------------------------------------
    print("\nRemoving withdrawn participants...")
    if os.path.exists(WITHDRAWALS):
        # Read the file. If it's a single column without a header, or named 'eid'/'ID'
        wd_df = pd.read_csv(WITHDRAWALS)
        
        # Safely grab the ID column (defaults to 'eid' if present, otherwise assumes the first column)
        wd_col = "eid" if "eid" in wd_df.columns else wd_df.columns[0]
        
        # Convert to a set for fast lookup
        withdrawn_eids = set(wd_df[wd_col].dropna().astype(int))
        
        initial_count = len(sc)
        sc = sc[~sc["eid"].isin(withdrawn_eids)]
        print(f"  Removed {initial_count - len(sc):,} withdrawn participants.")
        print(f"  Participants remaining: {len(sc):,}")
    else:
        print(f"  WARNING: Withdrawal file not found at {WITHDRAWALS}")

    # ------------------------------------------------------------------
    # 2. Build self-report prevalent disease flags
    # ------------------------------------------------------------------
    print("\nBuilding self-reported baseline disease flags...")

    cancer_code_cols = get_prefix_cols(sc.columns, "100074-0.")
    cancer_age_cols  = get_prefix_cols(sc.columns, "20007-0.")
    noncan_code_cols = get_prefix_cols(sc.columns, "20002-0.")
    noncan_age_cols  = get_prefix_cols(sc.columns, "20009-0.")

    self_report_prev = {}
    for dis in DISEASES:
        if "self_report_codes" not in dis:
            self_report_prev[dis["name"]] = pd.Series(False, index=sc.index)
            continue

        if dis["self_report_source"] == "cancer":
            self_report_prev[dis["name"]] = build_self_report_prevalent(
                sc, cancer_code_cols, cancer_age_cols, dis["self_report_codes"]
            )
        else:
            self_report_prev[dis["name"]] = build_self_report_prevalent(
                sc, noncan_code_cols, noncan_age_cols, dis["self_report_codes"]
            )

        print(f"  {dis['name']}: {int(self_report_prev[dis['name']].sum()):,} self-report prevalent")

    # ------------------------------------------------------------------
    # 3. Z-score PRS
    # ------------------------------------------------------------------
    print("\nZ-scoring PRS...")
    prs_cols_present = [c for c in PRS_COL_MAP.values() if c in sc.columns]
    prs_df = sc[["eid"]].copy()
    for col in prs_cols_present:
        vals = pd.to_numeric(sc[col], errors="coerce")
        mu, sd = vals.mean(), vals.std()
        prs_df[col] = (vals - mu) / sd if pd.notna(sd) and sd > 0 else 0.0
        print(f"  {col}: {vals.notna().sum():,} available, mean={mu:.4f}, sd={sd:.4f}")

    # ------------------------------------------------------------------
    # 5. Load death data
    # ------------------------------------------------------------------
    print("\nLoading death data...")
    death_raw = pd.read_csv(DEATH_PATH, low_memory=False)
    id_col = "participant$eid" if "participant$eid" in death_raw.columns else "eid"
    death = death_raw[[id_col, "date_of_death"]].copy()
    death = death.rename(columns={id_col: "eid"})
    death["death_date"] = pd.to_datetime(death["date_of_death"], errors="coerce")
    death = (
        death.dropna(subset=["death_date"])
        .groupby("eid")["death_date"]
        .min()
        .reset_index()
    )
    print(f"  Deaths: {len(death):,}")

    # ------------------------------------------------------------------
    # 6. Load HES
    # ------------------------------------------------------------------
    print("\nLoading HES...")
    hes = pd.read_feather(HES_PATH)
    hes["ICD10"] = hes["ICD10"].astype(str).str.strip()
    if "ICD9" in hes.columns:
        hes["ICD9"] = hes["ICD9"].astype(str).str.strip()
    hes["date"] = pd.to_datetime(hes["date"], errors="coerce")
    print(f"  HES: {len(hes):,} records, {hes['eid'].nunique():,} participants")

    # ------------------------------------------------------------------
    # 7. Load cancer registry
    # ------------------------------------------------------------------
    print("\nLoading cancer registry...")
    cancer = pd.read_csv(CANCER_REGISTRY, low_memory=False)
    cancer["ICD10"] = cancer["ICD10"].astype(str).str.strip()
    if "ICD9" in cancer.columns:
        cancer["ICD9"] = cancer["ICD9"].astype(str).str.strip()
    cancer["date_diagnosis"] = pd.to_datetime(cancer["date_diagnosis"], errors="coerce")
    print(f"  Cancer registry: {len(cancer):,} records")

    # ------------------------------------------------------------------
    # 8. Proteomics IDs
    # ------------------------------------------------------------------
    print("\nIdentifying proteomics subset...")
    prot_ids = set()
    for p in [PROT_TRAIN, PROT_TEST]:
        if os.path.exists(p):
            tmp = pd.read_csv(p, usecols=["ID"])
            prot_ids.update(tmp["ID"].values)
    print(f"  Proteomics: {len(prot_ids):,} participants")

    # ------------------------------------------------------------------
    # 9. Build phenotype table
    # ------------------------------------------------------------------
    print("\nBuilding phenotype table...")

    keep = [
        "eid",
        "baseline_date",
        "age_at_recruitment",
        "smoking_status",
        "bmi",
    ]
    if "date_lost_followup" in sc.columns:
        keep.append("date_lost_followup")

    pheno = sc[keep].copy()

    if "is_female" in sc.columns:
        pheno["is_female"] = sc["is_female"].values
        pheno["is_male"] = sc["is_male"].values

    pheno["has_proteomics"] = pheno["eid"].isin(prot_ids).astype(int)
    print(f"  With proteomics: {pheno['has_proteomics'].sum():,}")

    pheno = pheno.merge(death, on="eid", how="left")
    print(f"  After death merge: {len(pheno):,} rows, {pheno['death_date'].notna().sum():,} with death date")

    if "date_lost_followup" not in pheno.columns:
        pheno["date_lost_followup"] = pd.NaT
    else:
        pheno["date_lost_followup"] = pd.to_datetime(pheno["date_lost_followup"], errors="coerce")

    censor = pd.Series(ADMIN_CENSOR, index=pheno.index)
    for dcol in ["death_date", "date_lost_followup"]:
        valid = pheno[dcol].notna()
        if valid.any():
            censor.loc[valid] = np.minimum(
                censor.loc[valid].values,
                pheno.loc[valid, dcol].values
            )
    pheno["censor_date"] = censor

    assert pd.api.types.is_datetime64_any_dtype(pheno["baseline_date"])
    assert pd.api.types.is_datetime64_any_dtype(pheno["censor_date"])

    summary_rows = []

    # ------------------------------------------------------------------
    # 10. Phenotype primary diseases
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("PHENOTYPING DISEASES")
    print("=" * 70)

    for dis in DISEASES:
        dn = dis["name"]
        print(f"\n  --- {dn}: {dis['full_name']} ---")

        first_dx = find_first_dx(hes, cancer, dis)
        print(f"    Raw HES/cancer diagnoses found: {len(first_dx):,}")

        pheno = pheno.merge(first_dx, on="eid", how="left")

        # Add self-report prevalent flag from baseline
        sr_prev = self_report_prev.get(dn, pd.Series(False, index=sc.index))
        pheno["_self_prev"] = sr_prev.values

        # Sex restriction: null out incompatible sexes before classifying incident date
        if dis["sex_restrict"] and "is_female" in pheno.columns:
            if dis["sex_restrict"] == "Female":
                wrong_sex = pheno["is_female"] != 1
            else:
                wrong_sex = pheno["is_male"] != 1
            pheno.loc[wrong_sex, "first_dx"] = pd.NaT
            pheno.loc[wrong_sex, "_self_prev"] = False
        else:
            wrong_sex = pd.Series(False, index=pheno.index)

        cutoff = pheno["baseline_date"] + pd.Timedelta(days=WASHOUT_DAYS)

        has_dx = pheno["first_dx"].notna()
        prevalent_hes_reg = has_dx & (pheno["first_dx"] <= cutoff)
        incident = has_dx & (pheno["first_dx"] > cutoff)

        prevalent = prevalent_hes_reg | pheno["_self_prev"].fillna(False)
        no_incident_dx = ~incident

        status = pd.Series(np.nan, index=pheno.index, dtype=float)
        etime = pd.Series(np.nan, index=pheno.index, dtype=float)

        if incident.any():
            status.loc[incident] = 1.0
            etime.loc[incident] = (
                (pheno.loc[incident, "first_dx"] - pheno.loc[incident, "baseline_date"]).dt.days / 365.25
            )

        censored = no_incident_dx & ~prevalent
        if censored.any():
            status.loc[censored] = 0.0
            etime.loc[censored] = (
                (pheno.loc[censored, "censor_date"] - pheno.loc[censored, "baseline_date"]).dt.days / 365.25
            )

        if prevalent.any():
            status.loc[prevalent] = np.nan
            etime.loc[prevalent] = np.nan

        if wrong_sex.any():
            status.loc[wrong_sex] = np.nan
            etime.loc[wrong_sex] = np.nan

        etime = etime.clip(lower=0)

        pheno[f"{dn}_status"] = status
        pheno[f"{dn}_time"] = etime
        pheno[f"{dn}_prevalent"] = prevalent.astype(int)

        pheno = pheno.drop(columns=["first_dx", "_self_prev"])

        n_elig = int(status.notna().sum())
        n_prev = int(prevalent.sum())
        n_inc = int((status == 1).sum())
        n_cens = int((status == 0).sum())
        prot_mask = pheno["has_proteomics"] == 1
        n_inc_prot = int(((status == 1) & prot_mask).sum())
        n_elig_prot = int((status.notna() & prot_mask).sum())

        med_time_ev = etime[status == 1].median()
        med_time_cn = etime[status == 0].median()

        print(f"    Eligible:  {n_elig:,}  |  Prevalent excluded: {n_prev:,}")
        print(f"    Incident:  {n_inc:,}   |  Censored: {n_cens:,}")
        if pd.notna(med_time_ev):
            print(f"    Median time to event: {med_time_ev:.1f} yrs")
        if pd.notna(med_time_cn):
            print(f"    Median follow-up (censored): {med_time_cn:.1f} yrs")
        print(f"    Proteomics subset: {n_inc_prot:,} events / {n_elig_prot:,} eligible")

        summary_rows.append({
            "disease": dn,
            "full_name": dis["full_name"],
            "n_eligible": n_elig,
            "n_prevalent": n_prev,
            "n_incident": n_inc,
            "n_censored": n_cens,
            "incidence_pct": round(100 * n_inc / max(n_elig, 1), 2),
            "median_yrs_to_event": round(med_time_ev, 2) if pd.notna(med_time_ev) else None,
            "median_yrs_followup": round(med_time_cn, 2) if pd.notna(med_time_cn) else None,
            "n_eligible_prot": n_elig_prot,
            "n_incident_prot": n_inc_prot,
            "incidence_prot_pct": round(100 * n_inc_prot / max(n_elig_prot, 1), 2),
            "sex_restricted": dis["sex_restrict"] or "No",
            "has_trial_emulation": dis["trial_emulation"] is not None,
        })

    # ------------------------------------------------------------------
    # 11. Save
    # ------------------------------------------------------------------
    print("\n" + "=" * 70)
    print("SAVING")
    print("=" * 70)

    out_cols = [
        "eid",
        "baseline_date",
        "age_at_recruitment",
        "has_proteomics",
        "smoking_status",
        "bmi",
    ]

    if "is_female" in pheno.columns:
        out_cols += ["is_female", "is_male"]

    out_cols += ["death_date", "censor_date"]

    for d in DISEASES:
        dn = d["name"]
        out_cols += [f"{dn}_status", f"{dn}_time", f"{dn}_prevalent"]

    out_cols = [c for c in out_cols if c in pheno.columns]
    pheno_out = pheno[out_cols].copy()

    pheno_path = os.path.join(OUT_DIR, "phenotypes.csv")
    pheno_out.to_csv(pheno_path, index=False)
    print(f"  phenotypes.csv: {pheno_out.shape}")

    prs_path = os.path.join(OUT_DIR, "prs_values.csv")
    prs_df.to_csv(prs_path, index=False)
    print(f"  prs_values.csv: {prs_df.shape}")

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(OUT_DIR, "disease_summary.csv")
    summary_df.to_csv(summary_path, index=False)
    print(f"  disease_summary.csv: {len(summary_df)} rows")

    disease_defs_out = {
        "primary_diseases": DISEASES,
        "current_icd10_expanded": describe_icd10_patterns(),
        "notes": {
            "cancers_use_hes_and_registry": True,
            "self_report_used_for_prevalent_only": True,
        },
    }

    with open(os.path.join(OUT_DIR, "disease_definitions.json"), "w") as f:
        json.dump(disease_defs_out, f, indent=2, default=str)

    print("\n" + "=" * 70)
    print("DISEASE SUMMARY")
    print("=" * 70)
    print(
        summary_df[
            ["disease", "n_eligible", "n_prevalent", "n_incident", "incidence_pct", "n_incident_prot"]
        ].to_string(index=False)
    )

    print("\n--- TRIAL EMULATION CANDIDATES ---")
    for d in DISEASES:
        if d["trial_emulation"]:
            te = d["trial_emulation"]
            row = summary_df[summary_df["disease"] == d["name"]]
            n_inc = row["n_incident"].values[0] if len(row) > 0 else 0
            print(f"  {d['name']}: {te['gene']} {te['variant']} ({te['rsid']}) — {n_inc:,} incident events")

    print("\nDone.")

if __name__ == "__main__":
    main()