#!/usr/bin/env python3
"""
04b_trial_emulation.py: real-world (observed-HR) genetic mechanism analysis.

"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from lifelines import CoxPHFitter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches

# Shared methodology (KM cumulative incidence + Schoenfeld N/arm + strata)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_enrichment import (
    km_cumulative_incidence,
    n_per_arm_schoenfeld,
    REAL_WORLD_STRATA,
    KM_HORIZON_PRIMARY,
)

warnings.filterwarnings("ignore")

BASE = ""
PHENO_DIR = os.path.join(BASE, "output", "01_phenotypes")
SCORE_DIR = os.path.join(BASE, "output", "02_scores")
VARIANT_DIR = os.path.join(BASE, "output", "04_variants")
OUT_DIR = os.path.join(BASE, "output", "04_trial_emulation")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

STRATA      = REAL_WORLD_STRATA
SCORE_TYPES = ["PRS", "ProRS", "Combined"]
KM_HORIZON  = KM_HORIZON_PRIMARY

VARIANTS = {
    "CAD": {"gene": "PCSK9", "rsid": "rs11591147", "prot_allele": "T"},
    "CD":  {"gene": "IL23R", "rsid": "rs11209026", "prot_allele": "A"},
    "T2D": {"gene": "PPARG", "rsid": "rs1801282",  "prot_allele": "G"},
    "AD":  {"gene": "APOE",  "rsid": "rs7412",      "prot_allele": "T"},
}


def drop_prs_collision(df):
    return df.drop(columns=[c for c in df.columns if c.startswith("PRS_")], errors="ignore")


def find_dosage_col(df, rsid, prot_allele):
    matches = [c for c in df.columns if c.startswith(rsid)]
    if not matches:
        return None, False
    for c in matches:
        if c.endswith(f"_{prot_allele}"):
            return c, False
    return matches[0], True


def carrier_status(df, rsid, prot_allele, threshold=0.5):
    col, flip = find_dosage_col(df, rsid, prot_allele)
    if col is None:
        return None
    dose = pd.to_numeric(df[col], errors="coerce")
    if flip:
        dose = 2.0 - dose
    return (dose > threshold).astype(float)


def km_risk(times, events, horizon=KM_HORIZON):
    """KM cumulative incidence — delegates to the shared helper for consistency."""
    return km_cumulative_incidence(times, events, horizon)


def cox_for_carrier(df, time_col, status_col, carrier_col):
    cols = [time_col, status_col, carrier_col, "age_at_recruitment", "sex_binary"]
    sub = df[[c for c in cols if c in df.columns]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    if len(sub) < 100:
        return None
    n_car = int(sub[carrier_col].sum())
    n_evt = int(sub[status_col].sum())
    if n_evt < 10 or n_car < 5 or (len(sub) - n_car) < 5:
        return None
    covars = [c for c in ["age_at_recruitment", "sex_binary"] if c in sub.columns]
    formula = carrier_col + (" + " + " + ".join(covars) if covars else "")
    try:
        cph = CoxPHFitter()
        cph.fit(sub, duration_col=time_col, event_col=status_col, formula=formula)
        ci = cph.confidence_intervals_.loc[carrier_col]
        return {
            "n": len(sub),
            "n_carriers": n_car,
            "n_noncarriers": len(sub) - n_car,
            "n_events": n_evt,
            "hr": float(cph.hazard_ratios_[carrier_col]),
            "hr_lo": float(np.exp(ci.iloc[0])),
            "hr_hi": float(np.exp(ci.iloc[1])),
            "p_value": float(cph.summary.loc[carrier_col, "p"]),
        }
    except Exception:
        return None


def interaction_model(df, time_col, status_col, carrier_col, score_col):
    cols = [time_col, status_col, carrier_col, score_col, "age_at_recruitment", "sex_binary"]
    sub = df[[c for c in cols if c in df.columns]].dropna().copy()
    sub = sub[sub[time_col] > 0]
    if len(sub) < 200:
        return None
    if int(sub[carrier_col].sum()) < 5 or int(sub[status_col].sum()) < 15:
        return None

    sub["score_std"] = (sub[score_col] - sub[score_col].mean()) / (sub[score_col].std() or 1.0)
    sub["carrier_x_score"] = sub[carrier_col] * sub["score_std"]
    covars = [c for c in ["age_at_recruitment", "sex_binary"] if c in sub.columns]
    formula_terms = [carrier_col, "score_std", "carrier_x_score"] + covars
    formula = " + ".join(formula_terms)
    try:
        cph = CoxPHFitter()
        cph.fit(sub[[time_col, status_col] + formula_terms], duration_col=time_col, event_col=status_col, formula=formula)
        ci = cph.confidence_intervals_.loc["carrier_x_score"]
        return {
            "n": len(sub),
            "n_events": int(sub[status_col].sum()),
            "interaction_hr": float(cph.hazard_ratios_["carrier_x_score"]),
            "interaction_hr_lo": float(np.exp(ci.iloc[0])),
            "interaction_hr_hi": float(np.exp(ci.iloc[1])),
            "interaction_p_value": float(cph.summary.loc["carrier_x_score", "p"]),
        }
    except Exception:
        return None


def arm_summary(df, time_col, status_col, carrier_col, arm_value):
    arm = df[df[carrier_col] == arm_value].copy()
    if len(arm) < 5:
        return None
    n = len(arm)
    ev = int(arm[status_col].sum())
    py = float(arm[time_col].sum())
    risk10 = km_risk(arm[time_col], arm[status_col], KM_HORIZON) if ev >= 3 else np.nan
    return {
        "n": n,
        "events": ev,
        "person_years": round(py, 2),
        "ir_per_1000py": round(ev / py * 1000, 4) if py > 0 else np.nan,
        "cum_inc_10yr": round(risk10, 6) if pd.notna(risk10) else np.nan,
    }


def _run_stratum_loop(sv, score_type, disease, vdef, time_col, status_col,
                      carrier_col, strata):
    """
    Run carrier Cox + arm summary across enrichment strata for one score type.
    Returns (cox_rows, arm_rows, interaction_rows, limitation_rows).
    """
    score_col = f"{score_type}_{disease}"
    cox_out, arm_out, inter_out, lim_out = [], [], [], []

    inter = interaction_model(sv, time_col, status_col, carrier_col, score_col)
    if inter is not None:
        inter_out.append({"disease": disease, "gene": vdef["gene"],
                          "rsid": vdef["rsid"], "score_type": score_type, **inter})

    for stratum_label, q in strata:
        if stratum_label == "All":
            stratum = sv.copy()
        else:
            thr = sv[score_col].quantile(q)
            stratum = sv[sv[score_col] >= thr].copy()
        if len(stratum) < 50:
            continue

        res         = cox_for_carrier(stratum, time_col, status_col, carrier_col)
        carrier_arm = arm_summary(stratum, time_col, status_col, carrier_col, 1.0)
        non_arm     = arm_summary(stratum, time_col, status_col, carrier_col, 0.0)

        if res is not None:
            cox_out.append({"disease": disease, "gene": vdef["gene"],
                             "rsid": vdef["rsid"], "score_type": score_type,
                             "stratum": stratum_label, **res})

        for arm_name, arm_obj in [("carrier", carrier_arm), ("non_carrier", non_arm)]:
            if arm_obj is None:
                continue
            arm_out.append({"disease": disease, "gene": vdef["gene"],
                             "rsid": vdef["rsid"], "score_type": score_type,
                             "stratum": stratum_label, "arm": arm_name, **arm_obj})

        if carrier_arm is not None and non_arm is not None:
            abs_rd     = np.nan
            risk_ratio = np.nan
            if pd.notna(carrier_arm["cum_inc_10yr"]) and pd.notna(non_arm["cum_inc_10yr"]):
                abs_rd     = non_arm["cum_inc_10yr"] - carrier_arm["cum_inc_10yr"]
                risk_ratio = (carrier_arm["cum_inc_10yr"] / non_arm["cum_inc_10yr"]
                              if non_arm["cum_inc_10yr"] > 0 else np.nan)
            lim_out.append({
                "disease": disease, "gene": vdef["gene"],
                "rsid": vdef["rsid"], "score_type": score_type,
                "stratum": stratum_label,
                "n_total": len(stratum),
                "n_carriers": carrier_arm["n"],
                "carrier_events": carrier_arm["events"],
                "n_noncarriers": non_arm["n"],
                "noncarrier_events": non_arm["events"],
                "cum_inc_10yr_abs_diff_noncarrier_minus_carrier":
                    round(abs_rd, 6) if pd.notna(abs_rd) else np.nan,
                "cum_inc_10yr_ratio_carrier_over_noncarrier":
                    round(risk_ratio, 6) if pd.notna(risk_ratio) else np.nan,
                "low_precision_flag":
                    int((carrier_arm["events"] < 5) or (carrier_arm["n"] < 20)),
            })

    return cox_out, arm_out, inter_out, lim_out


def main():
    print("=" * 70)
    print("STEP 4b: VARIANT-BASED MECHANISTIC SUPPORT (revised)")
    print("=" * 70)

    pheno = pd.read_csv(os.path.join(PHENO_DIR, "phenotypes.csv"), low_memory=False)
    prs = pd.read_csv(os.path.join(PHENO_DIR, "prs_values.csv"), low_memory=False)
    pheno = pheno.merge(prs, on="eid", how="left")

    _sc_frames = []
    for sp in ["scores_train.csv", "scores_test.csv"]:
        p = os.path.join(SCORE_DIR, sp)
        if os.path.exists(p):
            _sc_frames.append(pd.read_csv(p, low_memory=False))
    if _sc_frames:
        sc_df = pd.concat(_sc_frames, ignore_index=True).drop_duplicates("eid")
        sc_df = drop_prs_collision(sc_df)
        pheno = pheno.merge(sc_df, on="eid", how="left")

    if "is_male" in pheno.columns:
        pheno["sex_binary"] = pd.to_numeric(pheno["is_male"], errors="coerce")
    if "age_at_recruitment" in pheno.columns:
        pheno["age_at_recruitment"] = pd.to_numeric(pheno["age_at_recruitment"], errors="coerce")

    dosage_frames = []
    for chr_n in [1, 3, 5, 19]:
        path = os.path.join(VARIANT_DIR, f"dosage_chr{chr_n}.raw")
        if os.path.exists(path):
            d = pd.read_csv(path, sep=r"\s+", low_memory=False)
            dose_cols = [c for c in d.columns if c not in ("FID", "IID", "PAT", "MAT", "SEX", "PHENOTYPE")]
            dosage_frames.append(d[["IID"] + dose_cols].rename(columns={"IID": "eid"}))
            print(f"Loaded chr{chr_n}: {len(dose_cols)} dosage columns")

    if not dosage_frames:
        raise FileNotFoundError("No dosage_chr*.raw files found in output/04_variants")

    for d in dosage_frames:
        pheno = pheno.merge(d, on="eid", how="left")

    cox_rows = []
    arm_rows = []
    interaction_rows = []
    limitation_rows = []

    # Sensitivity: full-cohort PRS (before proteomics restriction)
    cox_rows_sens = []
    arm_rows_sens = []

    # Identify proteomics eids — those with any non-null ProRS score
    prot_score_cols = [c for c in pheno.columns if c.startswith("ProRS_")]
    if prot_score_cols:
        prot_eids = set(pheno.loc[pheno[prot_score_cols].notna().any(axis=1), "eid"])
        print(f"\nProteomics cohort: {len(prot_eids):,} eids with ProRS scores")
    else:
        prot_eids = set()
        print("\nWARNING: no ProRS columns found — PRS will use full cohort")

    for disease, vdef in VARIANTS.items():
        time_col = f"{disease}_time"
        status_col = f"{disease}_status"
        carrier_col = f"{disease}_carrier"
        if time_col not in pheno.columns or status_col not in pheno.columns:
            continue

        pheno[carrier_col] = carrier_status(pheno, vdef["rsid"], vdef["prot_allele"])
        if pheno[carrier_col].isna().all():
            print(f"{disease}: no dosage found for {vdef['rsid']}")
            continue

        sub = pheno[pheno[time_col].notna() & pheno[status_col].notna() & pheno[carrier_col].notna()].copy()
        if len(sub) < 200:
            continue

        print(f"\n{disease}: {vdef['gene']} {vdef['rsid']}")
        print(f"  Full cohort: N={len(sub):,}, carriers={int(sub[carrier_col].sum()):,}, events={int(sub[status_col].sum()):,}")

        for score_type in SCORE_TYPES:
            score_col = f"{score_type}_{disease}"
            if score_col not in sub.columns or sub[score_col].notna().sum() < 100:
                continue

            sv_full = sub[sub[score_col].notna()].copy()

            if score_type == "PRS" and prot_eids:
                # Main: restrict PRS to proteomics cohort to match ProRS/Combined
                sv_main = sv_full[sv_full["eid"].isin(prot_eids)].copy()
                if sv_main[score_col].notna().sum() < 100:
                    print(f"  {score_type}/{disease}: <100 valid scores in proteomics subset — skipping main")
                    sv_main = None
            else:
                sv_main = sv_full.copy()

            if sv_main is not None:
                print(f"  {score_type} (main, n={len(sv_main):,})")
                c, a, i, l = _run_stratum_loop(sv_main, score_type, disease, vdef,
                                               time_col, status_col, carrier_col, STRATA)
                cox_rows.extend(c)
                arm_rows.extend(a)
                interaction_rows.extend(i)
                limitation_rows.extend(l)

            # Sensitivity: full-cohort PRS only
            if score_type == "PRS" and prot_eids:
                print(f"  {score_type} (sensitivity full-cohort, n={len(sv_full):,})")
                cs, as_, _, _ = _run_stratum_loop(sv_full, score_type, disease, vdef,
                                                  time_col, status_col, carrier_col, STRATA)
                cox_rows_sens.extend(cs)
                arm_rows_sens.extend(as_)

    outputs = {
        "carrier_cox_by_stratum.csv": pd.DataFrame(cox_rows),
        "carrier_arm_absolute_risk.csv": pd.DataFrame(arm_rows),
        "carrier_score_interactions.csv": pd.DataFrame(interaction_rows),
        "carrier_precision_and_limitations.csv": pd.DataFrame(limitation_rows),
        # Sensitivity outputs (full-cohort PRS)
        "carrier_cox_prs_fullcohort.csv": pd.DataFrame(cox_rows_sens),
        "carrier_arm_prs_fullcohort.csv": pd.DataFrame(arm_rows_sens),
    }

    for name, df_out in outputs.items():
        df_out.to_csv(os.path.join(OUT_DIR, name), index=False)
        print(f"Saved {name}: {len(df_out):,} rows")

    print("\nGenerating figures...")
    _generate_figures(pd.DataFrame(cox_rows), pd.DataFrame(arm_rows), OUT_DIR, FIG_DIR)

    print("\nDone.")


def _generate_figures(cox_df, arm_df, out_dir, fig_dir):
    """
    Combined Fig 5: three-row layout, one column per disease (CAD, AD, T2D, CD).

      Row 1 — Horizontal forest plot of carrier HR ± 95% CI.
               Each stratum is a separate row; score types distinguished by colour.
               HR < 1 = protective. Pink shading = null/harmful zone.

      Row 2 — Required N per arm (log scale) as a function of enrichment stratum.
               Solid line  = N using observed carrier/non-carrier absolute risks.
               Dashed line = N if the HR were held fixed at the unselected estimate.
               Solid line terminates when the observed HR crosses 1 (trial infeasible).
               A vertical dashed orange line marks that transition stratum.
    """
    if cox_df.empty:
        print("  [figures] No cox data — skipping")
        return
    if arm_df.empty:
        print("  [figures] No arm data — skipping")
        return

    from scipy import stats as _stats
    from matplotlib.lines import Line2D as _L2D

    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'savefig.dpi': 300, 'axes.spines.top': False, 'axes.spines.right': False,
    })

    SCORE_COLORS = {'PRS': '#2166ac', 'ProRS': '#d73027', 'Combined': '#1a9641'}
    STRATUM_ORDER   = ['All', 'Top 75%', 'Top 50%', 'Top 25%']
    STRATUM_X       = {s: i for i, s in enumerate(STRATUM_ORDER)}
    STRATUM_XLABELS = ['All', 'Top\n75%', 'Top\n50%', 'Top\n25%']

    diseases    = [d for d in ['CAD', 'AD', 'T2D', 'CD'] if d in cox_df['disease'].unique()]
    score_types = [st for st in ['PRS', 'ProRS', 'Combined'] if st in cox_df['score_type'].unique()]

    GENE_LABEL = {'CAD': 'PCSK9', 'AD': 'APOE', 'T2D': 'PPARG', 'CD': 'IL23R'}
    DISEASE_LABELS_LOCAL = {
        'CAD': 'Coronary artery disease', 'AD': "Alzheimer's disease",
        'T2D': 'Type 2 diabetes',         'CD': "Crohn's disease",
    }

    def _n_per_arm(p_ctrl, p_trt, power=0.80, alpha=0.05):
        """
        N per arm via Schoenfeld log-rank (shared helper).
        """
        if any(pd.isna(x) or not (0 < x < 1) for x in [p_ctrl, p_trt]):
            return np.nan
        if p_trt >= p_ctrl:
            return np.nan
        hr = np.log(1.0 - p_trt) / np.log(1.0 - p_ctrl)
        return n_per_arm_schoenfeld(p_ctrl, hr, power=power, alpha=alpha)

    n_dis = len(diseases)
    fig, axes = plt.subplots(
        2, n_dis,
        figsize=(4.5 * n_dis, 8.5),
        gridspec_kw={'height_ratios': [1.4, 1], 'hspace': 0.45},
    )

    for col, disease in enumerate(diseases):
        ax_forest = axes[0][col]
        ax_n      = axes[1][col]
        gene      = GENE_LABEL.get(disease, disease)

        cox_sub = cox_df[(cox_df['disease'] == disease) &
                         (cox_df['stratum'].isin(STRATUM_ORDER))]
        arm_sub = arm_df[(arm_df['disease'] == disease) &
                         (arm_df['stratum'].isin(STRATUM_ORDER))]

        #  Pre-compute N per arm for infeasibility detection 
        def _first_infeasible_stratum(score_type):
            cox_st = cox_sub[cox_sub['score_type'] == score_type]
            arm_st = arm_sub[arm_sub['score_type'] == score_type]
            for stratum in STRATUM_ORDER:
                cr = cox_st[cox_st['stratum'] == stratum]
                ac = arm_st[(arm_st['stratum'] == stratum) & (arm_st['arm'] == 'non_carrier')]
                at = arm_st[(arm_st['stratum'] == stratum) & (arm_st['arm'] == 'carrier')]
                if cr.empty or ac.empty or at.empty:
                    continue
                if pd.isna(_n_per_arm(float(ac['cum_inc_10yr'].values[0]),
                                      float(at['cum_inc_10yr'].values[0]))):
                    return STRATUM_X[stratum]
            return None

        # Row 1: Horizontal forest plot 
        n_st   = len(score_types)
        y_ticks, y_labels = [], []

        for s_idx, stratum in enumerate(STRATUM_ORDER):
            for st_idx, st in enumerate(score_types):
                row = cox_sub[(cox_sub['score_type'] == st) &
                              (cox_sub['stratum'] == stratum)]
                if row.empty:
                    continue
                hr = float(row['hr'].values[0])
                lo = float(row['hr_lo'].values[0])
                hi = float(row['hr_hi'].values[0])
                y  = s_idx * (n_st + 1) + st_idx

                ax_forest.plot([lo, hi], [y, y], color=SCORE_COLORS[st], lw=1.6)
                ax_forest.scatter(hr, y, color=SCORE_COLORS[st], s=35, zorder=3)

                if st_idx == 0:
                    y_ticks.append(y + (n_st - 1) / 2.0)
                    y_labels.append(stratum)

        ax_forest.axvline(1.0, ls='--', lw=0.8, color='#999999')
        xlim = ax_forest.get_xlim()
        ax_forest.axvspan(1.0, max(xlim[1], 1.05), color='#fee8e8', alpha=0.35, zorder=0)
        ax_forest.set_yticks(y_ticks)
        ax_forest.set_yticklabels(y_labels, fontsize=8)
        ax_forest.set_xlabel('HR (carrier vs non-carrier)', fontsize=8)
        ax_forest.set_title(f'{DISEASE_LABELS_LOCAL.get(disease, disease)}\n({gene})', pad=4)
        ax_forest.grid(axis='x', alpha=0.2, lw=0.5)

        #  Row 2: N per arm 
        for st in score_types:
            cox_st = cox_sub[cox_sub['score_type'] == st]
            arm_st = arm_sub[arm_sub['score_type'] == st]

            hr_all_row = cox_st[cox_st['stratum'] == 'All']
            if hr_all_row.empty:
                continue
            hr_all = float(hr_all_row['hr'].values[0])

            xs, n_obs_list, n_fix_list = [], [], []
            for stratum in STRATUM_ORDER:
                x        = STRATUM_X[stratum]
                arm_ctrl = arm_st[(arm_st['stratum'] == stratum) & (arm_st['arm'] == 'non_carrier')]
                arm_trt  = arm_st[(arm_st['stratum'] == stratum) & (arm_st['arm'] == 'carrier')]
                if arm_ctrl.empty or arm_trt.empty:
                    continue
                p_ctrl = float(arm_ctrl['cum_inc_10yr'].values[0])
                p_trt  = float(arm_trt['cum_inc_10yr'].values[0])
                xs.append(x)
                n_obs_list.append(_n_per_arm(p_ctrl, p_trt))
                n_fix_list.append(_n_per_arm(p_ctrl, p_ctrl * hr_all))

            if not xs:
                continue

            # Solid line stops at first infeasible point
            obs_x, obs_n = [], []
            for x, n in zip(xs, n_obs_list):
                if pd.notna(n):
                    obs_x.append(x); obs_n.append(n)
                else:
                    break
            if obs_x:
                ax_n.plot(obs_x, obs_n, color=SCORE_COLORS[st], lw=1.8, ls='-',
                          label=st)

            # Dashed counterfactual (always shown)
            fix_x = [x for x, n in zip(xs, n_fix_list) if pd.notna(n)]
            fix_n = [n for n in n_fix_list if pd.notna(n)]
            if fix_x:
                ax_n.plot(fix_x, fix_n, color=SCORE_COLORS[st], lw=1.2,
                          ls='--', alpha=0.5)

        # Vertical line at infeasibility transition (based on ProRS)
        first_inf = _first_infeasible_stratum('ProRS')
        if first_inf is not None:
            ax_n.axvline(first_inf - 0.5, ls=':', lw=1.2, color='#cc4400', alpha=0.8)
            ax_n.text(first_inf - 0.48,
                      ax_n.get_ylim()[1] if ax_n.get_ylim()[1] > 1 else 1e5,
                      'ProRS effect\nlost here',
                      fontsize=6.5, color='#cc4400', va='top', ha='left')

        ax_n.set_yscale('log')
        ax_n.set_xticks(list(STRATUM_X.values()))
        ax_n.set_xticklabels(STRATUM_XLABELS, fontsize=7.5)
        ax_n.set_xlim(-0.3, len(STRATUM_ORDER) - 0.7)
        ax_n.set_ylabel('N per arm (log scale)', fontsize=8)
        ax_n.grid(axis='y', alpha=0.2, lw=0.5)

    #  Shared legends (outside individual axes) 
    # Score colour legend — placed above the figure
    score_handles = [mpatches.Patch(color=SCORE_COLORS[st], label=st)
                     for st in score_types]
    fig.legend(handles=score_handles, loc='upper center', ncol=len(score_types),
               frameon=False, fontsize=8.5, bbox_to_anchor=(0.5, 1.01))

    # Line-style legend — placed below the figure
    ls_handles = [
        _L2D([0], [0], color='#555555', lw=1.8, ls='-',
             label='N per arm (observed absolute risks)'),
        _L2D([0], [0], color='#555555', lw=1.2, ls='--', alpha=0.55,
             label='N per arm (effect size fixed at unselected estimate)'),
    ]
    fig.legend(handles=ls_handles, loc='lower center', ncol=2,
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.03))

    fig.suptitle(
        'Enrichment preserves genetic mechanisms for some diseases but attenuates '
        'others\nTop: carrier HR by enrichment stratum.  '
        'Bottom: required trial N per arm.',
        fontsize=9.5, y=1.06,
    )
    fig.tight_layout(rect=[0, 0.04, 1, 0.98])
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'fig5_enrichment_vs_attenuation.{ext}'),
                    bbox_inches='tight')
    plt.close(fig)
    print('  Saved fig5_enrichment_vs_attenuation')


if __name__ == "__main__":
    main()
