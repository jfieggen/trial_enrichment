#!/usr/bin/env python3
"""
06_source_data.py — Export source data tables for fig5_expanded.

"""

import os
import sys
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_enrichment import (
    n_per_arm_schoenfeld,
    p_trt_ph,
    REAL_WORLD_STRATA,
)

BASE    = ""
OUT_4B  = os.path.join(BASE, "output", "04_trial_emulation")
OUT_4C  = os.path.join(BASE, "output", "04c_activity_enrichment")
OUT_4D  = os.path.join(BASE, "output", "04d_tte_analyses")
OUT_DIR = os.path.join(BASE, "output", "06_source_data")
os.makedirs(OUT_DIR, exist_ok=True)

STRATUM_ORDER = [s for s, _ in REAL_WORLD_STRATA]

PANEL_LABELS = {
    "CAD":      "Coronary artery disease (PCSK9 rs11591147)",
    "AD":       "Alzheimer's disease (APOE rs7412)",
    "T2D":      "Type 2 diabetes (PPARG rs1801282)",
    "CD":       "Crohn's disease (IL23R rs11209026)",
    "mvpa":     "MVPA → all-cause mortality (high vs low tertile, CAD enrichment)",
    "antihtn":  "RAAS vs CCB → CAD (TTE; CAD enrichment)",
}


# Thin wrapper kept so existing callers below keep working.
def _n_per_arm(p_ctrl, hr, power=0.80, alpha=0.05, alloc=0.5):
    """Schoenfeld log-rank N per arm — shared helper."""
    return n_per_arm_schoenfeld(p_ctrl, hr, power=power, alpha=alpha, alloc=alloc)


def build_table_s5(cox4b, top4c, main4d):
    """Forest-plot source data (top two rows of fig5_expanded)."""
    rows = []

    # ── 04b: CAD, AD, T2D, CD ────────────────────────────────────────────────
    for disease in ["CAD", "AD", "T2D", "CD"]:
        sub = cox4b[
            (cox4b["disease"] == disease) &
            (cox4b["stratum"].isin(STRATUM_ORDER))
        ].copy()
        for _, r in sub.iterrows():
            rows.append({
                "panel":      PANEL_LABELS[disease],
                "gene":       r["gene"],
                "rsid":       r["rsid"],
                "score_type": r["score_type"],
                "stratum":    r["stratum"],
                "n":          r["n"],
                "n_events":   r["n_events"],
                "hr":         r["hr"],
                "ci_lower":   r["hr_lo"],
                "ci_upper":   r["hr_hi"],
                "p_value":    r["p_value"],
            })

    # ── 04c: MVPA → ACM ──────────────────────────────────────────────────────
    sub = top4c[top4c["stratum"].isin(STRATUM_ORDER)].copy()
    for _, r in sub.iterrows():
        rows.append({
            "panel":      PANEL_LABELS["mvpa"],
            "gene":       pd.NA,
            "rsid":       pd.NA,
            "score_type": r["score"],
            "stratum":    r["stratum"],
            "n":          r["n"],
            "n_events":   r["events"],
            "hr":         r["hr"],
            "ci_lower":   r["ci_lower"],
            "ci_upper":   r["ci_upper"],
            "p_value":    r["p_value"],
        })

    # ── 04d: RAAS vs CCB ─────────────────────────────────────────────────────
    sub = main4d[main4d["stratum"].isin(STRATUM_ORDER)].copy()
    for _, r in sub.iterrows():
        rows.append({
            "panel":      PANEL_LABELS["antihtn"],
            "gene":       pd.NA,
            "rsid":       pd.NA,
            "score_type": r["score_type"],
            "stratum":    r["stratum"],
            "n":          r["n_treated"] + r["n_control"],
            "n_events":   r["n_events"],
            "hr":         r["hr"],
            "ci_lower":   r["ci_lower"],
            "ci_upper":   r["ci_upper"],
            "p_value":    r["p_value"],
        })

    cols = ["panel", "gene", "rsid", "score_type", "stratum",
            "n", "n_events", "hr", "ci_lower", "ci_upper", "p_value"]
    return pd.DataFrame(rows, columns=cols)


def build_table_s6(cox4b, arm4b, top4c, arm4c, main4d, arm4d):
    """N-per-arm source data (bottom two rows of fig5_expanded)."""
    rows = []

    score_types = ["PRS", "ProRS", "Combined"]

    def _process(panel_key, main_df, arm_df,
                 score_col_main, score_col_arm,
                 ctrl_arm, trt_arm,
                 extra_filter=None):
        if extra_filter is not None:
            arm_df  = arm_df[extra_filter(arm_df)].copy()
            main_df = main_df[extra_filter(main_df)].copy() if callable(extra_filter) else main_df

        for st in score_types:
            arm_st   = arm_df[arm_df[score_col_arm] == st]
            main_st  = main_df[main_df[score_col_main] == st]
            if arm_st.empty or main_st.empty:
                continue

            # HR at "All" stratum for counterfactual
            all_row = main_st[main_st["stratum"] == "All"]
            hr_all  = float(all_row["hr"].values[0]) if not all_row.empty else np.nan

            for stratum in STRATUM_ORDER:
                ctrl = arm_st[(arm_st["stratum"] == stratum) & (arm_st["arm"] == ctrl_arm)]
                trt  = arm_st[(arm_st["stratum"] == stratum) & (arm_st["arm"] == trt_arm)]
                if ctrl.empty:
                    continue
                p_ctrl = float(ctrl["cum_inc_10yr"].values[0])

                # Directly observed KM treated-arm cumulative incidence
                p_trt_observed_km = (float(trt["cum_inc_10yr"].values[0])
                                     if not trt.empty else np.nan)

                hr_row = main_st[main_st["stratum"] == stratum]
                hr_s   = float(hr_row["hr"].values[0]) if not hr_row.empty else np.nan

                # PH-implied treated-arm cumulative incidence (exact survival mapping)
                p_trt_mi_stratum = (p_trt_ph(p_ctrl, hr_s)
                                    if pd.notna(hr_s) and pd.notna(p_ctrl) else np.nan)
                p_trt_mi_all     = (p_trt_ph(p_ctrl, hr_all)
                                    if pd.notna(hr_all) and pd.notna(p_ctrl) else np.nan)

                rows.append({
                    "panel":                   PANEL_LABELS[panel_key],
                    "score_type":              st,
                    "stratum":                 stratum,
                    "n_control":               int(ctrl["n"].values[0]) if not ctrl.empty else pd.NA,
                    "n_treated":               int(trt["n"].values[0])  if not trt.empty  else pd.NA,
                    "events_control":          int(ctrl["events"].values[0]) if not ctrl.empty else pd.NA,
                    "events_treated":          int(trt["events"].values[0])  if not trt.empty  else pd.NA,
                    "cum_inc_10yr_control":                            p_ctrl,
                    "cum_inc_10yr_treated_observed_km":                p_trt_observed_km,
                    "cum_inc_10yr_treated_model_implied_stratum_hr":   p_trt_mi_stratum,
                    "cum_inc_10yr_treated_model_implied_all_hr":       p_trt_mi_all,
                    "n_per_arm_obs_hr":                                _n_per_arm(p_ctrl, hr_s),
                    "n_per_arm_all_hr":                                _n_per_arm(p_ctrl, hr_all),
                    "hr_stratum":                                      hr_s,
                    "hr_all":                                          hr_all,
                })

    # ── 04b ──────────────────────────────────────────────────────────────────
    for disease in ["CAD", "AD", "T2D", "CD"]:
        _process(
            panel_key     = disease,
            main_df       = cox4b[cox4b["disease"] == disease].copy(),
            arm_df        = arm4b[arm4b["disease"] == disease].copy(),
            score_col_main = "score_type",
            score_col_arm  = "score_type",
            ctrl_arm      = "non_carrier",
            trt_arm       = "carrier",
        )

    # ── 04c ──────────────────────────────────────────────────────────────────
    _process(
        panel_key      = "mvpa",
        main_df        = top4c.rename(columns={"score": "score_type"}).copy(),
        arm_df         = arm4c.rename(columns={"score": "score_type"}).copy(),
        score_col_main = "score_type",
        score_col_arm  = "score_type",
        ctrl_arm       = "low",
        trt_arm        = "high",
    )

    # ── 04d ──────────────────────────────────────────────────────────────────
    _process(
        panel_key      = "antihtn",
        main_df        = main4d.copy(),
        arm_df         = arm4d[arm4d["analysis"] == "antihtn_rac"].copy(),
        score_col_main = "score_type",
        score_col_arm  = "score_type",
        ctrl_arm       = "control",
        trt_arm        = "treated",
    )

    cols = [
        "panel", "score_type", "stratum",
        "n_control", "n_treated", "events_control", "events_treated",
        "cum_inc_10yr_control",
        "cum_inc_10yr_treated_observed_km",
        "cum_inc_10yr_treated_model_implied_stratum_hr",
        "cum_inc_10yr_treated_model_implied_all_hr",
        "n_per_arm_obs_hr", "n_per_arm_all_hr",
        "hr_stratum", "hr_all",
    ]
    return pd.DataFrame(rows, columns=cols)


def main():
    print("=" * 60)
    print("STEP 06: SOURCE DATA TABLES FOR FIG5_EXPANDED")
    print("=" * 60)

    print("\nLoading source CSVs…")
    cox4b  = pd.read_csv(os.path.join(OUT_4B, "carrier_cox_by_stratum.csv"))
    arm4b  = pd.read_csv(os.path.join(OUT_4B, "carrier_arm_absolute_risk.csv"))
    top4c  = pd.read_csv(os.path.join(OUT_4C, "fig6_top_row_source.csv"))
    arm4c  = pd.read_csv(os.path.join(OUT_4C, "activity_arms.csv"))
    main4d = pd.read_csv(os.path.join(OUT_4D, "tte_antihtn_rac.csv"))
    arm4d  = pd.read_csv(os.path.join(OUT_4D, "tte_arms.csv"))

    print("\nBuilding Table_S5 (forest plot source data)…")
    s5 = build_table_s5(cox4b, top4c, main4d)
    out5 = os.path.join(OUT_DIR, "Table_S5.csv")
    s5.to_csv(out5, index=False)
    print(f"  {len(s5)} rows → {out5}")

    print("\nBuilding Table_S6 (N-per-arm source data)…")
    s6 = build_table_s6(cox4b, arm4b, top4c, arm4c, main4d, arm4d)
    out6 = os.path.join(OUT_DIR, "Table_S6.csv")
    s6.to_csv(out6, index=False)
    print(f"  {len(s6)} rows → {out6}")

    print("\nDone.")


if __name__ == "__main__":
    main()
