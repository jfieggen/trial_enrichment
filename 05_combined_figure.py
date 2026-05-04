#!/usr/bin/env python3
"""
05_combined_figure.py - Expanded Fig 5: 4b + 04c + 04d.
"""

# ============================================================================
# Imports and constants
# ============================================================================
import os
import sys
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _shared_enrichment import (
    n_per_arm_schoenfeld,
    REAL_WORLD_STRATA,
)

BASE    = ""
OUT_4B  = os.path.join(BASE, "output", "04_trial_emulation")
OUT_4C  = os.path.join(BASE, "output", "04c_activity_enrichment")
OUT_4D  = os.path.join(BASE, "output", "04d_tte_analyses")
OUT_DIR = os.path.join(BASE, "output", "05_combined_figure")
FIG_DIR = os.path.join(OUT_DIR, "figures")
os.makedirs(FIG_DIR, exist_ok=True)

# Shared style — mirrors 04b / 04c / 04d
SCORE_COLORS    = {"PRS": "#2166ac", "ProRS": "#d73027", "Combined": "#1a9641"}
SCORE_TYPES     = ["PRS", "ProRS", "Combined"]
STRATUM_ORDER   = [s for s, _ in REAL_WORLD_STRATA]
STRATUM_X       = {s: i for i, s in enumerate(STRATUM_ORDER)}
STRATUM_XLABELS = ["All", "Top\n75%", "Top\n50%", "Top\n25%"]

plt.rcParams.update({
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "savefig.dpi": 300, "axes.spines.top": False, "axes.spines.right": False,
})

# Panel titles (forest and N-per-arm share the same title)
PANEL_TITLES = {
    "CAD":     "Coronary artery disease\n(PCSK9 rs11591147)",
    "AD":      "Alzheimer's disease\n(APOE rs7412)",
    "T2D":     "Type 2 diabetes\n(PPARG rs1801282)",
    "CD":      "Crohn's disease\n(IL23R rs11209026)",
    "mvpa":    "MVPA → all-cause mortality\n(high vs low tertile, CAD enrichment)",
    "antihtn": "RAAS vs CCB → CAD \n(TTE; CAD enrichment)",
}

# ============================================================================
# N-per-arm calculation — Schoenfeld log-rank formula (shared helper)
# ============================================================================
def _n_per_arm(p_ctrl, hr, power=0.80, alpha=0.05, alloc=0.5):
    """Thin wrapper over the shared Schoenfeld N-per-arm helper."""
    return n_per_arm_schoenfeld(p_ctrl, hr, power=power, alpha=alpha, alloc=alloc)


# ============================================================================
# Forest plot builder
# ============================================================================
def _draw_forest(ax, df, title,
                 score_col="score_type", hr_col="hr",
                 lo_col="ci_lower", hi_col="ci_upper",
                 events_col=None, low_events_thresh=30):
    """
    Draw a horizontal forest plot on ax.

    xlim is determined automatically from the full CI range in df, with
    5% padding, so all CIs are always visible in full — no truncation.

    Strata are grouped on the Y-axis; within each stratum, one row per
    score type.  Score types are colour-coded (PRS/ProRS/Combined).
    """
    score_types = [st for st in SCORE_TYPES if st in df[score_col].unique()]
    if not score_types:
        ax.set_visible(False)
        return

    # ── Determine xlim from data before drawing anything ─────────────────────
    all_lo = df[lo_col].dropna()
    all_hi = df[hi_col].dropna()
    lo_min = float(all_lo.min())
    hi_max = float(all_hi.max())
    span   = hi_max - lo_min
    pad    = max(span * 0.06, 0.02)   # at least 0.02 padding on each side
    xmin   = max(lo_min - pad, 0.01)  # HRs can't be negative
    xmax   = hi_max + pad
    ax.set_xlim(xmin, xmax)

    # ── Draw CIs ─────────────────────────────────────────────────────────────
    n_st = len(score_types)
    y_ticks, y_labels = [], []

    for s_idx, stratum in enumerate(STRATUM_ORDER):
        for st_idx, st in enumerate(score_types):
            row = df[(df[score_col] == st) & (df["stratum"] == stratum)]
            if row.empty:
                continue
            hr = float(row[hr_col].values[0])
            lo = float(row[lo_col].values[0])
            hi = float(row[hi_col].values[0])
            y  = s_idx * (n_st + 1) + st_idx

            if events_col is not None and events_col in row.columns:
                n_ev  = int(row[events_col].values[0])
                lw    = 1.6 if n_ev >= low_events_thresh else 0.9
                alpha = 1.0 if n_ev >= low_events_thresh else 0.4
            else:
                lw, alpha = 1.6, 1.0

            # CI line and point — drawn within the pre-set xlim
            ax.plot([lo, hi], [y, y], color=SCORE_COLORS[st], lw=lw, alpha=alpha)
            ax.scatter(hr, y, color=SCORE_COLORS[st], s=35, zorder=3, alpha=alpha)

            if st_idx == 0:
                y_ticks.append(y + (n_st - 1) / 2.0)
                y_labels.append(stratum)

    # ── Decorations ──────────────────────────────────────────────────────────
    ax.axvline(1.0, ls="--", lw=0.8, color="#999999")
    # Pink shading: null/harmful zone (HR ≥ 1)
    ax.axvspan(1.0, xmax, color="#fee8e8", alpha=0.35, zorder=0)

    ax.set_yticks(y_ticks)
    ax.set_yticklabels(y_labels, fontsize=8)
    ax.set_xlabel("Hazard ratio", fontsize=8)
    ax.set_title(title, pad=4)
    ax.grid(axis="x", alpha=0.2, lw=0.5)


# ============================================================================
# N-per-arm line graph builder
# ============================================================================
def _draw_nperarm(ax, arm_df, title,
                  score_col, ctrl_arm, trt_arm,
                  main_df=None, score_col_main=None):
    """
    Draw N-per-arm (log scale) vs enrichment stratum.

    arm_df   : DataFrame with columns [score_col, 'stratum', 'arm', 'cum_inc_10yr'].
    ctrl_arm : arm label for the control group (e.g. 'non_carrier', 'low', 'control').
    trt_arm  : arm label for the treatment group.
    main_df  : optional HR results (score_col_main, 'stratum', 'hr') for counterfactual.

    Solid line  = observed arm-level absolute risks.
    Dashed line = counterfactual (effect size fixed at unselected/"All" estimate).
    Solid line terminates when the observed effect crosses 1 (infeasible trial).
    """
    if score_col_main is None:
        score_col_main = score_col

    for st in SCORE_TYPES:
        arm_st = arm_df[arm_df[score_col] == st]
        if arm_st.empty:
            continue
        if main_df is None or main_df.empty:
            continue

        # aHR at "All" stratum — used for the counterfactual dashed line
        hr_all = np.nan
        if score_col_main is not None:
            all_row = main_df[(main_df[score_col_main] == st) & (main_df["stratum"] == "All")]
        else:
            all_row = main_df[main_df["stratum"] == "All"]
        if not all_row.empty:
            hr_all = float(all_row["hr"].values[0])

        xs, n_obs_list, n_fix_list = [], [], []
        for stratum in STRATUM_ORDER:
            ctrl = arm_st[(arm_st["stratum"] == stratum) & (arm_st["arm"] == ctrl_arm)]
            if ctrl.empty:
                continue
            p_ctrl = float(ctrl["cum_inc_10yr"].values[0])
            if pd.isna(p_ctrl) or p_ctrl <= 0:
                continue

            # aHR for this stratum — used for the observed solid line
            if score_col_main is not None:
                hr_row = main_df[(main_df[score_col_main] == st) & (main_df["stratum"] == stratum)]
            else:
                hr_row = main_df[main_df["stratum"] == stratum]
            if hr_row.empty:
                continue
            hr_stratum = float(hr_row["hr"].values[0])

            xs.append(STRATUM_X[stratum])
            n_obs_list.append(_n_per_arm(p_ctrl, hr_stratum))
            n_fix_list.append(_n_per_arm(p_ctrl, hr_all) if pd.notna(hr_all) else np.nan)

        if not xs:
            continue

        # Solid line: stop at first infeasible stratum
        obs_x, obs_n = [], []
        for x, n in zip(xs, n_obs_list):
            if pd.notna(n):
                obs_x.append(x)
                obs_n.append(n)
            else:
                break
        if obs_x:
            ax.plot(obs_x, obs_n, color=SCORE_COLORS[st], lw=1.8, ls="-", label=st)

        # Dashed counterfactual (drawn for all feasible strata)
        fix_x = [x for x, n in zip(xs, n_fix_list) if pd.notna(n)]
        fix_n = [n for n in n_fix_list if pd.notna(n)]
        if fix_x:
            ax.plot(fix_x, fix_n, color=SCORE_COLORS[st], lw=1.2, ls="--", alpha=0.5)

    ax.set_yscale("log")
    ax.set_xticks(list(STRATUM_X.values()))
    ax.set_xticklabels(STRATUM_XLABELS, fontsize=7.5)
    ax.set_xlim(-0.3, len(STRATUM_ORDER) - 0.7)
    ax.set_ylabel("N per arm (log scale)", fontsize=8)
    ax.set_title(title, pad=4)
    ax.grid(axis="y", alpha=0.2, lw=0.5)


# ============================================================================
# Main
# ============================================================================
def main():
    print("=" * 70)
    print("STEP 05: COMBINED ENRICHMENT FIGURE (04b + 04c + 04d)")
    print("=" * 70)

    # ── Load 04b data ─────────────────────────────────────────────────────────
    print("\n[1] Loading 04b data…")
    cox4b = pd.read_csv(os.path.join(OUT_4B, "carrier_cox_by_stratum.csv"))
    arm4b = pd.read_csv(os.path.join(OUT_4B, "carrier_arm_absolute_risk.csv"))
    cox4b = cox4b.rename(columns={"hr_lo": "ci_lower", "hr_hi": "ci_upper"})

    # ── Load 04c data ─────────────────────────────────────────────────────────
    print("[2] Loading 04c data…")
    # fig6_top_row_source.csv contains the high-vs-low MVPA tertile contrast
    top4c = pd.read_csv(os.path.join(OUT_4C, "fig6_top_row_source.csv"))
    top4c = top4c.rename(columns={"score": "score_type"})
    arm4c = pd.read_csv(os.path.join(OUT_4C, "activity_arms.csv"))
    arm4c = arm4c.rename(columns={"score": "score_type"})

    # ── Load 04d antihtn data ─────────────────────────────────────────────────
    print("[3] Loading 04d antihtn data…")
    main4d = pd.read_csv(os.path.join(OUT_4D, "tte_antihtn_rac.csv"))
    arm4d  = pd.read_csv(os.path.join(OUT_4D, "tte_arms.csv"))
    arm4d  = arm4d[arm4d["analysis"] == "antihtn_rac"].copy()

    # ── Validate strata ───────────────────────────────────────────────────────
    for label, df, col in [
        ("04b", cox4b, "score_type"),
        ("04c", top4c, "score_type"),
        ("04d", main4d, "score_type"),
    ]:
        strata_found = df["stratum"].unique().tolist()
        missing = [s for s in STRATUM_ORDER if s not in strata_found]
        if missing:
            print(f"  NOTE {label}: strata not found: {missing}")

    # ── Build figure: 4 rows × 3 cols ────────────────────────────────────────
    # Row 0: forest  CAD | AD  | T2D
    # Row 1: forest  CD  | MVPA| antihtn
    # Row 2: N/arm   CAD | AD  | T2D
    # Row 3: N/arm   CD  | MVPA| antihtn

    fig, axes = plt.subplots(
        4, 3,
        figsize=(13.5, 14.5),
        gridspec_kw={"height_ratios": [1.4, 1.4, 1.0, 1.0],
                     "hspace": 0.55, "wspace": 0.38},
        constrained_layout=False,
    )

    # ── Row 0–1: Forest plots ─────────────────────────────────────────────────
    forest_panels = [
        # (row, col, analysis_id)
        (0, 0, "CAD"), (0, 1, "AD"), (0, 2, "T2D"),
        (1, 0, "CD"),  (1, 1, "mvpa"), (1, 2, "antihtn"),
    ]
    for row, col, aid in forest_panels:
        ax = axes[row][col]

        if aid in ("CAD", "AD", "T2D", "CD"):
            sub = cox4b[
                (cox4b["disease"] == aid) &
                (cox4b["stratum"].isin(STRATUM_ORDER))
            ].copy()
            _draw_forest(ax, sub, title=PANEL_TITLES[aid],
                         score_col="score_type",
                         events_col="n_events", low_events_thresh=5)

        elif aid == "mvpa":
            sub = top4c[top4c["stratum"].isin(STRATUM_ORDER)].copy()
            _draw_forest(ax, sub, title=PANEL_TITLES[aid],
                         score_col="score_type",
                         events_col="events", low_events_thresh=50)

        elif aid == "antihtn":
            sub = main4d[main4d["stratum"].isin(STRATUM_ORDER)].copy()
            _draw_forest(ax, sub, title=PANEL_TITLES[aid],
                         score_col="score_type",
                         events_col="n_events", low_events_thresh=30)

    # ── Row 2–3: N-per-arm line graphs ────────────────────────────────────────
    narm_panels = [
        # (row, col, analysis_id)
        (2, 0, "CAD"), (2, 1, "AD"), (2, 2, "T2D"),
        (3, 0, "CD"),  (3, 1, "mvpa"), (3, 2, "antihtn"),
    ]
    for row, col, aid in narm_panels:
        ax = axes[row][col]

        if aid in ("CAD", "AD", "T2D", "CD"):
            arm_sub  = arm4b[(arm4b["disease"] == aid) &
                              (arm4b["stratum"].isin(STRATUM_ORDER))].copy()
            main_sub = cox4b[(cox4b["disease"] == aid) &
                              (cox4b["stratum"].isin(STRATUM_ORDER))].copy()
            _draw_nperarm(ax, arm_sub, title=PANEL_TITLES[aid],
                          score_col="score_type",
                          ctrl_arm="non_carrier", trt_arm="carrier",
                          main_df=main_sub, score_col_main="score_type")

        elif aid == "mvpa":
            _draw_nperarm(ax, arm4c, title=PANEL_TITLES[aid],
                          score_col="score_type",
                          ctrl_arm="low", trt_arm="high",
                          main_df=top4c, score_col_main="score_type")

        elif aid == "antihtn":
            _draw_nperarm(ax, arm4d, title=PANEL_TITLES[aid],
                          score_col="score_type",
                          ctrl_arm="control", trt_arm="treated",
                          main_df=main4d, score_col_main="score_type")

    # ── Shared legends ────────────────────────────────────────────────────────
    score_handles = [mpatches.Patch(color=SCORE_COLORS[st], label=st)
                     for st in SCORE_TYPES]
    fig.legend(handles=score_handles, loc="upper center", ncol=3,
               frameon=False, fontsize=9, bbox_to_anchor=(0.5, 1.00))

    ls_handles = [
        Line2D([0], [0], color="#555555", lw=1.8, ls="-",
               label="N per arm (observed HR per stratum, Schoenfeld formula)"),
        Line2D([0], [0], color="#555555", lw=1.2, ls="--", alpha=0.55,
               label="N per arm (HR fixed at unselected estimate)"),
    ]
    fig.legend(handles=ls_handles, loc="lower center", ncol=2,
               frameon=False, fontsize=8, bbox_to_anchor=(0.5, -0.012))

    # ── Suptitle ──────────────────────────────────────────────────────────────
    fig.suptitle(
        "Enrichment can modify treatment/exposure effects: genetic, "
        "behavioural, and pharmacological examples\n",
        fontsize=13, y=1.025,
    )

    fig.subplots_adjust(top=0.93, bottom=0.05, left=0.07, right=0.97,
                        hspace=0.55, wspace=0.38)

    for ext in ("pdf", "png"):
        out_path = os.path.join(FIG_DIR, f"fig5_expanded.{ext}")
        fig.savefig(out_path, bbox_inches="tight")
        print(f"  Saved {out_path}")

    plt.close(fig)
    print("\nDone.")


if __name__ == "__main__":
    main()
