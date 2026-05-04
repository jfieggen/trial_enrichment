#!/usr/bin/env python3
"""
03b_enrichment_survival_ss.py — theoretical (design) trial-enrichment analysis.
"""

import os
import sys
import warnings
import numpy as np
import pandas as pd
from scipy import stats
from lifelines import KaplanMeierFitter
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

# Shared methodology (KM cumulative incidence + Schoenfeld N/arm + strata)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_enrichment import (
    km_cumulative_incidence,
    n_per_arm_schoenfeld,
    p_trt_ph,
    THEORETICAL_STRATA,
    KM_HORIZONS as _SHARED_KM_HORIZONS,
)

warnings.filterwarnings("ignore")

#  Paths 

BASE      = ""
PHENO_DIR = os.path.join(BASE, "output", "01_phenotypes")
SCORE_DIR = os.path.join(BASE, "output", "02_scores")
OUT_DIR   = os.path.join(BASE, "output", "03b_enrichment")
FIG_DIR   = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

#  Constants 

DISEASES    = ["CAD", "T2D", "AF", "BC", "CRC", "PC", "CD", "VTE", "ISS", "AD"]
SCORE_TYPES = ["PRS", "ProRS", "Combined"]

# Strata are imported from _shared_enrichment.THEORETICAL_STRATA — the
# theoretical-design analysis uses the full ladder including Top 10% and
# Top 5%, which are not used by the real-world analyses (REAL_WORLD_STRATA).
THRESHOLDS   = THEORETICAL_STRATA
KM_HORIZONS  = _SHARED_KM_HORIZONS
POWER_VALUES = [0.80, 0.90]

# Survival sample-size parameters — theoretical analysis uses a fixed design HR.
HR               = 0.8    # target cause-specific hazard ratio (treatment vs control)
ALPHA            = 0.05   # two-sided type-I error
ACCRUAL_FRACTION = 0.0    # fraction of trial duration spent on enrolment (0 = instantaneous)

MIN_EVENTS = 20
MIN_N      = 100
SEED       = 42
N_BOOT     = 500   # bootstrap replicates for C-index
N_BOOT_SS  = 300   # bootstrap replicates for sample-size CIs


#  Utility 

def drop_prs_collision(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in df.columns if c.startswith("PRS_")], errors="ignore")


#  Kaplan-Meier cumulative incidence 
# Delegates to _shared_enrichment.km_cumulative_incidence so the *same*
# implementation is used in 04b / 04c / 04d.  Kept as a thin wrapper here
# because 03b adds an optional uniform-accrual correction on top.

def km_risk(times, events, horizon, accrual_fraction: float = ACCRUAL_FRACTION) -> float:
    """
    KM cumulative incidence at `horizon` years (shared helper).

    """
    if accrual_fraction <= 0:
        return km_cumulative_incidence(times, events, horizon)
    A      = accrual_fraction * horizon
    min_fu = horizon - A
    pts    = np.linspace(min_fu, horizon, 50)
    vals   = [km_cumulative_incidence(times, events, float(u)) for u in pts]
    vals   = [v for v in vals if pd.notna(v)]
    if not vals:
        return np.nan
    return float(np.mean(vals))


# ── Sample-size formula ───────────────────────────────────────────────────────
# Theoretical analysis uses a fixed design HR (HR = 0.80). The Schoenfeld
# log-rank formula and exact PH survival mapping live in _shared_enrichment
# and are reused by the real-world analyses (04b/04c/04d) with an observed
# Cox HR substituted for the design HR.

def required_n_logrank(p_ctrl: float, hr: float = HR,
                        power: float = 0.80, alpha: float = ALPHA,
                        alloc: float = 0.5) -> float:
    """Schoenfeld log-rank N per arm; thin wrapper around shared helper."""
    return n_per_arm_schoenfeld(p_ctrl, hr, power=power, alpha=alpha, alloc=alloc)


# C-index helpers 

try:
    from sksurv.metrics import concordance_index_censored as _sksurv_ci
    def _fast_ci(ev, t, r):
        return float(_sksurv_ci(ev.astype(bool), t, r)[0])
except ImportError:
    from lifelines.utils import concordance_index as _ll_ci
    def _fast_ci(ev, t, r):
        return float(_ll_ci(t, -r, ev))


def c_index(times, events, risk):
    clean = pd.DataFrame({"t": times, "e": events, "r": risk}).dropna()
    if len(clean) < 50:
        return np.nan
    return _fast_ci(clean["e"].values, clean["t"].values, clean["r"].values)


def bootstrap_c_index(times, events, risk, n_boot=N_BOOT, seed=SEED):
    clean = pd.DataFrame({"t": times, "e": events, "r": risk}).dropna().reset_index(drop=True)
    n = len(clean)
    if n < 100:
        return np.nan, np.nan
    rng = np.random.default_rng(seed)
    vals = []
    t_arr, e_arr, r_arr = clean["t"].values, clean["e"].values, clean["r"].values
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            vals.append(_fast_ci(e_arr[idx], t_arr[idx], r_arr[idx]))
        except Exception:
            pass
    if len(vals) < 10:
        return np.nan, np.nan
    return float(np.percentile(vals, 2.5)), float(np.percentile(vals, 97.5))


# Stratum summary 

def summarise_stratum(sub, disease, score_type, stratum_label, quantile_threshold):
    time_col   = f"{disease}_time"
    status_col = f"{disease}_status"
    score_col  = f"{score_type}_{disease}"

    sv = sub.dropna(subset=[time_col, status_col, score_col]).copy()
    if len(sv) < MIN_N:
        return None

    if stratum_label == "All":
        stratum = sv
    else:
        threshold = sv[score_col].quantile(quantile_threshold)
        stratum   = sv[sv[score_col] >= threshold].copy()
    if len(stratum) < max(50, int(0.02 * len(sv))):
        return None

    n      = len(stratum)
    events = int(stratum[status_col].sum())
    py     = float(stratum[time_col].sum())
    frac_eligible = n / len(sv) if len(sv) else np.nan
    ir     = events / py * 1000 if py > 0 else np.nan

    risk5  = km_risk(stratum[time_col], stratum[status_col], 5.0)  if events >= 5 else np.nan
    risk10 = km_risk(stratum[time_col], stratum[status_col], 10.0) if events >= 5 else np.nan

    return {
        "disease":            disease,
        "score_type":         score_type,
        "stratum":            stratum_label,
        "threshold_quantile": quantile_threshold,
        "n":                  n,
        "events":             events,
        "person_years":       round(py, 2),
        "eligible_fraction":  round(frac_eligible, 5),
        "screen_to_find_one": round(1.0 / frac_eligible, 3) if frac_eligible and frac_eligible > 0 else np.nan,
        "ir_per_1000py":      round(ir, 3) if pd.notna(ir) else np.nan,
        "cum_inc_5yr":        round(risk5,  6) if pd.notna(risk5)  else np.nan,
        "cum_inc_10yr":       round(risk10, 6) if pd.notna(risk10) else np.nan,
        "events_per_1000_enrolled_5yr":  round(1000 * risk5,  2) if pd.notna(risk5)  else np.nan,
        "events_per_1000_enrolled_10yr": round(1000 * risk10, 2) if pd.notna(risk10) else np.nan,
        "n_enrolled_per_event_10yr":     round(1.0 / risk10, 2)  if pd.notna(risk10) and risk10 > 0 else np.nan,
    }


#  Sample-size bootstrap 

def bootstrap_sample_sizes(df_valid, score_col, time_col, status_col,
                             n_boot=N_BOOT_SS, seed=SEED):
    """
    Bootstrap 95% CIs for N_per_arm and sample_size_reduction_pct for every
    (stratum_label, horizon, power) combination.
    """
    n = len(df_valid)
    if n < 100:
        return {}

    rng = np.random.default_rng(seed)

    keys     = [(lbl, h, pw) for lbl, _ in THRESHOLDS for h in KM_HORIZONS for pw in POWER_VALUES]
    n_vals   = {k: [] for k in keys}
    red_vals = {k: [] for k in keys}

    for _ in range(n_boot):
        idx  = rng.integers(0, n, size=n)
        boot = df_valid.iloc[idx]

        # All-stratum KM risks for this replicate (used as reference for reduction %)
        all_km = {h: km_risk(boot[time_col], boot[status_col], h) for h in KM_HORIZONS}

        for lbl, q in THRESHOLDS:
            if lbl == "All":
                sub    = boot
                sub_km = all_km
            else:
                thr = boot[score_col].quantile(q)
                sub = boot[boot[score_col] >= thr]
                if len(sub) < 30:
                    continue
                sub_km = {h: km_risk(sub[time_col], sub[status_col], h) for h in KM_HORIZONS}

            for h in KM_HORIZONS:
                p_ctrl = sub_km[h]
                p_all  = all_km[h]
                if not (pd.notna(p_ctrl) and 0 < p_ctrl < 1):
                    continue
                for pw in POWER_VALUES:
                    n_arm = required_n_logrank(p_ctrl, power=pw)
                    if not np.isfinite(n_arm):
                        continue
                    n_vals[(lbl, h, pw)].append(n_arm)
                    if pd.notna(p_all) and 0 < p_all < 1:
                        n_all = required_n_logrank(p_all, power=pw)
                        if np.isfinite(n_all) and n_all > 0:
                            red_vals[(lbl, h, pw)].append(100.0 * (1.0 - n_arm / n_all))

    result = {}
    for k in keys:
        nv, rv = n_vals[k], red_vals[k]
        result[k] = (
            float(np.percentile(nv, 2.5))  if len(nv) >= 10 else np.nan,
            float(np.percentile(nv, 97.5)) if len(nv) >= 10 else np.nan,
            float(np.percentile(rv, 2.5))  if len(rv) >= 10 else np.nan,
            float(np.percentile(rv, 97.5)) if len(rv) >= 10 else np.nan,
        )
    return result


# Joint strata 

def build_joint_strata(sub, disease):
    prs_col    = f"PRS_{disease}"
    prors_col  = f"ProRS_{disease}"
    time_col   = f"{disease}_time"
    status_col = f"{disease}_status"

    needed = [prs_col, prors_col, time_col, status_col]
    if not all(c in sub.columns for c in needed):
        return []
    sv = sub[needed].dropna().copy()
    if len(sv) < 200:
        return []

    prs_thr   = sv[prs_col].quantile(0.75)
    prors_thr = sv[prors_col].quantile(0.75)
    sv["prs_group"]   = np.where(sv[prs_col]   >= prs_thr,   "High PRS",   "Lower PRS")
    sv["prors_group"] = np.where(sv[prors_col] >= prors_thr, "High ProRS", "Lower ProRS")
    sv["joint_group"] = sv["prs_group"] + " / " + sv["prors_group"]

    rows = []
    for group, gdf in sv.groupby("joint_group"):
        n  = len(gdf)
        ev = int(gdf[status_col].sum())
        py = float(gdf[time_col].sum())
        rows.append({
            "disease":           disease,
            "joint_group":       group,
            "n":                 n,
            "events":            ev,
            "eligible_fraction": round(n / len(sv), 5),
            "ir_per_1000py":     round(ev / py * 1000, 3) if py > 0 else np.nan,
            "cum_inc_5yr":       round(km_risk(gdf[time_col], gdf[status_col], 5.0),  6) if ev >= 5 else np.nan,
            "cum_inc_10yr":      round(km_risk(gdf[time_col], gdf[status_col], 10.0), 6) if ev >= 5 else np.nan,
        })
    return rows


# Calibration 

def calibration_rows(sub, disease, score_type):
    score_col  = f"{score_type}_{disease}"
    time_col   = f"{disease}_time"
    status_col = f"{disease}_status"

    needed = [score_col, time_col, status_col]
    if not all(c in sub.columns for c in needed):
        return []
    sv = sub[needed].dropna().copy()
    if len(sv) < 300:
        return []
    try:
        sv["decile"] = pd.qcut(sv[score_col], 10, labels=False, duplicates="drop")
    except Exception:
        return []

    rows = []
    for decile, gdf in sv.groupby("decile"):
        ev   = int(gdf[status_col].sum())
        obs10 = km_risk(gdf[time_col], gdf[status_col], 10.0) if ev >= 3 else np.nan
        rows.append({
            "disease":          disease,
            "score_type":       score_type,
            "decile":           int(decile) + 1,
            "n":                len(gdf),
            "events":           ev,
            "mean_score":       round(float(gdf[score_col].mean()), 6),
            "obs_cum_inc_10yr": round(obs10, 6) if pd.notna(obs10) else np.nan,
        })
    return rows


# Figures

DISEASE_LABELS = {
    'CAD': 'Coronary artery disease', 'T2D': 'Type 2 diabetes',
    'AF':  'Atrial fibrillation',     'BC':  'Breast cancer',
    'CRC': 'Colorectal cancer',       'PC':  'Prostate cancer',
    'CD':  "Crohn's disease",         'VTE': 'Venous thromboembolism',
    'ISS': 'Ischaemic stroke',        'AD':  "Alzheimer's disease",
}
SCORE_COLORS = {'PRS': '#2166ac', 'ProRS': '#d73027', 'Combined': '#1a9641'}


def generate_figures(out_dir, fig_dir):
    plt.rcParams.update({
        'font.size': 9, 'axes.labelsize': 9, 'axes.titlesize': 10,
        'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8,
        'savefig.dpi': 300, 'axes.spines.top': False, 'axes.spines.right': False,
    })

    try:
        perf  = pd.read_csv(os.path.join(out_dir, 'score_performance.csv'))
        inc   = pd.read_csv(os.path.join(out_dir, 'incidence_by_threshold.csv'))
        ss    = pd.read_csv(os.path.join(out_dir, 'sample_size_by_threshold.csv'))
        joint = pd.read_csv(os.path.join(out_dir, 'prs_prors_joint_strata.csv'))
        eff   = pd.read_csv(os.path.join(out_dir, 'enrichment_efficiency_summary.csv'))
    except FileNotFoundError as e:
        print(f"  [figures] Missing input: {e} — skipping figures")
        return

    #  Fig 1: Score discrimination 
    prors_c = perf[perf['score_type'] == 'ProRS'].set_index('disease')['c_index']
    ordered = prors_c.sort_values(ascending=True).index.tolist()
    ymap    = {d: i for i, d in enumerate(ordered)}

    fig, ax = plt.subplots(figsize=(7.2, 5.5))
    for disease in ordered:
        y    = ymap[disease]
        vals = {}
        for st in ['PRS', 'ProRS', 'Combined']:
            row = perf[(perf['disease'] == disease) & (perf['score_type'] == st)]
            if not row.empty:
                vals[st] = float(row['c_index'].values[0])
        xs = [vals[st] for st in ['PRS', 'ProRS', 'Combined'] if st in vals]
        if len(xs) >= 2:
            ax.plot([xs[0], xs[-1]], [y, y], color='#cccccc', lw=1.5, zorder=1)
        for st in ['PRS', 'ProRS', 'Combined']:
            if st in vals:
                ax.scatter(vals[st], y, color=SCORE_COLORS[st], s=60, zorder=3, clip_on=False)

    ax.set_yticks(list(ymap.values()))
    ax.set_yticklabels([DISEASE_LABELS.get(d, d) for d in ordered])
    ax.set_xlabel('C-index (concordance statistic, held-out test set)')
    ax.set_xlim(0.49, 0.96)
    ax.set_title('Proteomic risk scores improve discrimination over PRS alone')
    handles = [Line2D([0], [0], marker='o', color=SCORE_COLORS[st], ls='None', ms=7, label=st)
               for st in ['PRS', 'ProRS', 'Combined']]
    ax.legend(handles=handles, frameon=False, loc='lower right')
    ax.grid(axis='x', alpha=0.2, lw=0.5)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'fig1_discrimination.{ext}'), bbox_inches='tight')
    plt.close(fig)
    print('  Saved fig1_discrimination')

    #  Fig 2: Enrichment curves 
    _prors_ratio = (eff[(eff['score_type'] == 'ProRS') &
                        (eff['stratum']     == 'Top 25%') &
                        (eff['horizon_years'] == 10)]
                    .set_index('disease')['risk_ratio_vs_all'])
    HIGHLIGHT  = [d for d in _prors_ratio.sort_values(ascending=False).index
                  if d in inc['disease'].unique()]
    HIGHLIGHT += [d for d in inc['disease'].unique() if d not in HIGHLIGHT]

    fig, axes = plt.subplots(2, 5, figsize=(16.5, 7.0))
    axes = axes.flatten()
    for idx, disease in enumerate(HIGHLIGHT[:10]):
        ax  = axes[idx]
        sub = inc[inc['disease'] == disease]
        for st in ['PRS', 'ProRS', 'Combined']:
            s = sub[sub['score_type'] == st].sort_values('eligible_fraction', ascending=False)
            if s.empty:
                continue
            ax.plot(s['eligible_fraction'] * 100, s['cum_inc_10yr'] * 100,
                    color=SCORE_COLORS[st], lw=1.8, label=st)
        ax.set_title(DISEASE_LABELS.get(disease, disease), pad=4, fontsize=8.5)
        ax.set_xlabel('% population enrolled', fontsize=7.5)
        ax.set_ylabel('10-yr cum. incidence (%)', fontsize=7.5)
        ax.set_xlim(107, 2)
        ax.set_xticks([100, 75, 50, 25, 10, 5])
        ax.tick_params(labelsize=7)
        ax.grid(alpha=0.2, lw=0.5)
        if idx == 0:
            ax.legend(frameon=False, fontsize=7)
    for idx in range(len(HIGHLIGHT), 10):
        axes[idx].set_visible(False)
    fig.suptitle('Enriching cohorts by risk score increases event rates',
                 fontsize=13, y=1.01)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'fig2_enrichment_curves.{ext}'), bbox_inches='tight')
    plt.close(fig)
    print('  Saved fig2_enrichment_curves')

    #  Fig 3: Sample-size reduction with 95% bootstrap CI whiskers 
    ss25 = ss[
        (ss['stratum']       == 'Top 25%') &
        (ss['horizon_years'] == 10) &
        (ss['power'].round(2) == 0.80)
    ].copy()

    if not ss25.empty and 'sample_size_reduction_pct_vs_all_ref' in ss25.columns:
        prors_order = (ss25[ss25['score_type'] == 'ProRS']
                       .dropna(subset=['sample_size_reduction_pct_vs_all_ref'])
                       .sort_values('sample_size_reduction_pct_vs_all_ref', ascending=True)
                       ['disease'].tolist())
        ymap3  = {d: i for i, d in enumerate(prors_order)}
        bh     = 0.22
        offset = {'PRS': -bh, 'ProRS': 0.0, 'Combined': bh}

        fig, ax = plt.subplots(figsize=(8.5, 5.5))
        for st in ['PRS', 'ProRS', 'Combined']:
            sub = ss25[ss25['score_type'] == st]
            for _, row in sub.iterrows():
                d   = row['disease']
                if d not in ymap3:
                    continue
                val = row['sample_size_reduction_pct_vs_all_ref']
                if pd.isna(val):
                    continue
                y  = ymap3[d] + offset[st]
                ax.barh(y, val, height=bh * 0.85, color=SCORE_COLORS[st], alpha=0.85)
                lo = row.get('ss_reduction_ci_lo', np.nan)
                hi = row.get('ss_reduction_ci_hi', np.nan)
                if pd.notna(lo) and pd.notna(hi):
                    ax.errorbar(val, y, xerr=[[val - lo], [hi - val]],
                                fmt='none', color='#222222', capsize=2, lw=0.9)
                label_x = (hi + 1.0) if pd.notna(hi) else (val + 0.8)
                ax.text(label_x, y, f'{val:.0f}%', va='center', fontsize=6.5)

        ax.set_yticks(list(ymap3.values()))
        ax.set_yticklabels([DISEASE_LABELS.get(d, d) for d in prors_order])
        ax.set_xlabel('Sample size reduction vs unselected population (%)')
        ax.set_xlim(0, 125)
        ax.set_title(
            'Score-based enrichment reduces required trial sample size\n'
            f'(Top 25% stratum, HR = {HR:.1f}, 80% power, 10-year endpoint)\n'
            'Schoenfeld log-rank formula; whiskers = 95% bootstrap CI'
        )
        handles = [mpatches.Patch(color=SCORE_COLORS[st], label=st)
                   for st in ['PRS', 'ProRS', 'Combined']]
        ax.legend(handles=handles, frameon=False, loc='lower right')
        ax.grid(axis='x', alpha=0.2, lw=0.5)
        fig.tight_layout()
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(fig_dir, f'fig3_sample_size_reduction.{ext}'),
                        bbox_inches='tight')
        plt.close(fig)
        print('  Saved fig3_sample_size_reduction')

    # ── Fig 4: Joint PRS + ProRS stratification ───────────────────────────────
    JOINT   = [d for d in HIGHLIGHT if d in joint['disease'].unique()]
    GORDER  = ['Lower PRS / Lower ProRS', 'Lower PRS / High ProRS',
                'High PRS / Lower ProRS',  'High PRS / High ProRS']
    GCOLORS = ['#d1e5f0', '#f4a582', '#92c5de', '#b2182b']
    GLABELS = ['Low PRS\nLow ProRS', 'Low PRS\nHigh ProRS',
               'High PRS\nLow ProRS', 'High PRS\nHigh ProRS']

    ncols = 5
    nrows = int(np.ceil(len(JOINT) / ncols))
    fig, axes = plt.subplots(nrows, ncols, figsize=(16.5, 4.2 * nrows))
    if nrows == 1:
        axes = axes.reshape(1, -1)

    for idx, disease in enumerate(JOINT):
        ri, ci = divmod(idx, ncols)
        ax  = axes[ri][ci]
        sub = joint[joint['disease'] == disease]

        vals, ns = [], []
        for g in GORDER:
            row = sub[sub['joint_group'] == g]
            vals.append(float(row['cum_inc_10yr'].values[0]) * 100 if not row.empty else 0.0)
            ns.append(int(row['n'].values[0]) if not row.empty else 0)

        max_val = max(vals) if max(vals) > 0 else 1.0
        for g_idx, (val, n, col) in enumerate(zip(vals, ns, GCOLORS)):
            ax.bar(g_idx, val, color=col, edgecolor='#555555', lw=0.4)
            ax.text(g_idx, val + max_val * 0.02, f'{val:.1f}%',
                    ha='center', va='bottom', fontsize=6)
            ax.text(g_idx, -max_val * 0.10, f'n={n:,}',
                    ha='center', va='top', fontsize=6, color='#555555')

        ax.set_title(DISEASE_LABELS.get(disease, disease), pad=4, fontsize=8.5)
        ax.set_xticks(range(4))
        ax.set_xticklabels(GLABELS, fontsize=6)
        ax.set_ylabel('10-yr cum. incidence (%)', fontsize=7.5)
        ax.set_ylim(-max_val * 0.14, max_val * 1.30)
        ax.grid(axis='y', alpha=0.2, lw=0.5)

    for idx in range(len(JOINT), nrows * ncols):
        ri, ci = divmod(idx, ncols)
        axes[ri][ci].set_visible(False)

    fig.suptitle(
        'PRS and ProRS provide complementary enrichment '
        '(top-quartile threshold per score, 10-year cumulative incidence)',
        fontsize=13,
    )
    fig.tight_layout(rect=[0, 0, 1, 0.97])
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(fig_dir, f'fig4_joint_stratification.{ext}'),
                    bbox_inches='tight')
    plt.close(fig)
    print('  Saved fig4_joint_stratification')

    print(f'\nAll figures written to {fig_dir}')


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    print("=" * 70)
    print("STEP 3b: ENRICHMENT ANALYSIS — SURVIVAL-BASED SAMPLE SIZE")
    print(f"  HR = {HR}  |  alpha = {ALPHA} two-sided  |  power = {POWER_VALUES}")
    print(f"  Horizons = {KM_HORIZONS} yr  |  Accrual fraction = {ACCRUAL_FRACTION}")
    print(f"  Incidence: Kaplan-Meier  |  SS formula: Schoenfeld log-rank")
    print(f"  Bootstrap replicates: C-index = {N_BOOT}, sample-size = {N_BOOT_SS}")
    print("=" * 70)

    # ── Load data ─────────────────────────────────────────────────────────────
    pheno  = pd.read_csv(os.path.join(PHENO_DIR, "phenotypes.csv"), low_memory=False)
    prs    = pd.read_csv(os.path.join(PHENO_DIR, "prs_values.csv"), low_memory=False)
    pheno  = pheno.merge(prs, on="eid", how="left")
    scores = pd.read_csv(os.path.join(SCORE_DIR, "scores_test.csv"), low_memory=False)
    scores = drop_prs_collision(scores)
    pheno  = pheno.merge(scores, on="eid", how="left")

    test_eids = set(pd.read_csv(os.path.join(SCORE_DIR, "scores_test.csv"),
                                usecols=["eid"])["eid"])
    df = pheno[pheno["eid"].isin(test_eids)].copy()

    if "age_at_recruitment" in df.columns:
        df["age_at_recruitment"] = pd.to_numeric(df["age_at_recruitment"], errors="coerce")

    print(f"\nTest-set proteomics subset: {len(df):,}")

    # ── Per-disease, per-score loop ───────────────────────────────────────────
    incidence_rows = []
    sample_rows    = []
    eff_rows       = []
    perf_rows      = []
    corr_rows      = []
    joint_rows     = []
    calib_rows     = []
    boot_ci_rows   = []

    for disease in DISEASES:
        status_col = f"{disease}_status"
        time_col   = f"{disease}_time"

        if status_col not in df.columns or time_col not in df.columns:
            continue

        sub          = df[df[status_col].notna() & df[time_col].notna()].copy()
        total_events = int(sub[status_col].sum())
        if total_events < MIN_EVENTS:
            print(f"SKIP {disease}: only {total_events} events")
            continue

        print(f"\n{disease}: {len(sub):,} participants, {total_events} events")

        for score_type in SCORE_TYPES:
            score_col = f"{score_type}_{disease}"
            if score_col not in sub.columns:
                print(f"  {score_type}: missing {score_col}")
                continue

            valid = sub.dropna(subset=[status_col, time_col, score_col]).copy()
            if len(valid) < MIN_N:
                print(f"  {score_type}: too few with non-missing scores")
                continue

            ci_val = c_index(valid[time_col], valid[status_col], valid[score_col])
            print(f"  {score_type}: n={len(valid):,}, c-index={ci_val:.4f} — bootstrapping CI...")
            ci_lo, ci_hi = bootstrap_c_index(valid[time_col], valid[status_col], valid[score_col])
            print(f"    c-index 95% CI: [{ci_lo:.4f}, {ci_hi:.4f}]")

            perf_rows.append({
                "disease":       disease,
                "score_type":    score_type,
                "n":             len(valid),
                "events":        int(valid[status_col].sum()),
                "c_index":       round(ci_val, 6),
                "c_index_ci_lo": round(ci_lo, 6) if pd.notna(ci_lo) else np.nan,
                "c_index_ci_hi": round(ci_hi, 6) if pd.notna(ci_hi) else np.nan,
                "score_mean":    round(float(valid[score_col].mean()), 6),
                "score_sd":      round(float(valid[score_col].std()),  6),
            })

            # Point-estimate stratum summaries
            rows_this_score = []
            for label, q in THRESHOLDS:
                row = summarise_stratum(sub, disease, score_type, label, q)
                if row is None:
                    continue
                incidence_rows.append(row)
                rows_this_score.append(row)

            if not rows_this_score:
                continue

            inc_df  = pd.DataFrame(rows_this_score)
            all_row = inc_df[inc_df["stratum"] == "All"]
            if all_row.empty:
                continue
            all_row = all_row.iloc[0]

            # Point-estimate sample sizes and efficiency metrics
            for _, row in inc_df.iterrows():
                for horizon in KM_HORIZONS:
                    h_key     = f"cum_inc_{int(horizon)}yr"
                    ctrl_risk = row[h_key]
                    all_risk  = all_row[h_key]
                    for power in POWER_VALUES:
                        n_arm     = required_n_logrank(ctrl_risk, power=power)
                        n_arm_all = required_n_logrank(all_risk,  power=power)
                        # p_trt is the exact PH-implied treated-arm cumulative
                        # incidence used inside the Schoenfeld N calculation
                        # (NOT the rare-event approximation p_ctrl × HR — that
                        # column was removed because it was never used here).
                        sample_rows.append({
                            "disease":              disease,
                            "score_type":           score_type,
                            "stratum":              row["stratum"],
                            "horizon_years":        horizon,
                            "hr":                   HR,
                            "power":                power,
                            "p_ctrl":               round(ctrl_risk, 6) if pd.notna(ctrl_risk) else np.nan,
                            "p_trt_model_implied":  round(p_trt_ph(ctrl_risk, HR), 6) if pd.notna(ctrl_risk) else np.nan,
                            "n_per_arm":            n_arm,
                            "n_per_arm_all_ref":    n_arm_all,
                        })

                eff_rows.append({
                    "disease":              disease,
                    "score_type":           score_type,
                    "stratum":              row["stratum"],
                    "horizon_years":        horizon,
                    "eligible_fraction":    row["eligible_fraction"],
                    "screen_to_find_one":   row["screen_to_find_one"],
                    "events_per_1000_enrolled": row[f"events_per_1000_enrolled_{int(horizon)}yr"],
                    "risk_ratio_vs_all":    (
                        round(row[h_key] / all_risk, 4)
                        if pd.notna(row[h_key]) and pd.notna(all_risk) and all_risk > 0
                        else np.nan
                    ),
                    "n_enrolled_per_event": (
                        row["n_enrolled_per_event_10yr"] if horizon == 10 else
                        round(1.0 / row[h_key], 2)
                        if pd.notna(row[h_key]) and row[h_key] > 0 else np.nan
                    ),
                })

            # Bootstrap CIs for all (stratum, horizon, power) combinations
            print(f"  {score_type}: bootstrapping sample-size CIs "
                  f"({N_BOOT_SS} replicates × {len(THRESHOLDS)} strata × "
                  f"{len(KM_HORIZONS)} horizons × {len(POWER_VALUES)} powers)...")
            boot_ci = bootstrap_sample_sizes(
                valid, score_col, time_col, status_col,
                n_boot=N_BOOT_SS, seed=SEED,
            )
            n_ci_computed = sum(1 for v in boot_ci.values() if pd.notna(v[0]))
            print(f"    done — CIs computed for {n_ci_computed}/{len(boot_ci)} combinations")

            for (lbl, h, pw), (n_lo, n_hi, red_lo, red_hi) in boot_ci.items():
                boot_ci_rows.append({
                    "disease":            disease,
                    "score_type":         score_type,
                    "stratum":            lbl,
                    "horizon_years":      h,
                    "power":              pw,
                    "n_per_arm_ci_lo":    round(n_lo,  1) if pd.notna(n_lo)  else np.nan,
                    "n_per_arm_ci_hi":    round(n_hi,  1) if pd.notna(n_hi)  else np.nan,
                    "ss_reduction_ci_lo": round(red_lo, 2) if pd.notna(red_lo) else np.nan,
                    "ss_reduction_ci_hi": round(red_hi, 2) if pd.notna(red_hi) else np.nan,
                })

            calib_rows.extend(calibration_rows(sub, disease, score_type))

        # Joint strata + PRS–ProRS correlation
        prs_col   = f"PRS_{disease}"
        prors_col = f"ProRS_{disease}"
        if prs_col in sub.columns and prors_col in sub.columns:
            corr_df = sub[[prs_col, prors_col]].dropna()
            if len(corr_df) >= 50:
                r, p = stats.pearsonr(corr_df[prs_col], corr_df[prors_col])
                corr_rows.append({
                    "disease":   disease,
                    "n":         len(corr_df),
                    "pearson_r": round(float(r), 6),
                    "p_value":   float(p),
                })
            joint_rows.extend(build_joint_strata(sub, disease))

    incidence_df = pd.DataFrame(incidence_rows)
    sample_df    = pd.DataFrame(sample_rows)
    eff_df       = pd.DataFrame(eff_rows)
    perf_df      = pd.DataFrame(perf_rows)
    corr_df_out  = pd.DataFrame(corr_rows)
    joint_df     = pd.DataFrame(joint_rows)
    calib_df     = pd.DataFrame(calib_rows)

    if not sample_df.empty:
        sample_df["sample_size_reduction_pct_vs_all_ref"] = np.where(
            sample_df["n_per_arm_all_ref"].notna() &
            sample_df["n_per_arm"].notna() &
            np.isfinite(sample_df["n_per_arm_all_ref"]) &
            np.isfinite(sample_df["n_per_arm"]) &
            (sample_df["n_per_arm_all_ref"] > 0),
            100.0 * (1.0 - sample_df["n_per_arm"] / sample_df["n_per_arm_all_ref"]),
            np.nan,
        )
        if boot_ci_rows:
            ci_df    = pd.DataFrame(boot_ci_rows)
            merge_on = ["disease", "score_type", "stratum", "horizon_years", "power"]
            sample_df = sample_df.merge(ci_df, on=merge_on, how="left")

    outputs = {
        "incidence_by_threshold.csv":       incidence_df,
        "sample_size_by_threshold.csv":     sample_df,
        "enrichment_efficiency_summary.csv": eff_df,
        "score_performance.csv":            perf_df,
        "prs_prors_joint_strata.csv":       joint_df,
        "prs_prors_correlation.csv":        corr_df_out,
        "calibration_by_decile.csv":        calib_df,
    }
    for fn, outdf in outputs.items():
        outdf.to_csv(os.path.join(OUT_DIR, fn), index=False)
        print(f"Saved {fn}: {len(outdf):,} rows")

    print("\nGenerating figures...")
    generate_figures(OUT_DIR, FIG_DIR)
    print("\nDone.")


if __name__ == "__main__":
    main()
