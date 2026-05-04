#!/usr/bin/env python3
"""
07_supplement.py — Generate supplementary figures

"""

import os
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
from matplotlib.lines import Line2D
from lifelines import KaplanMeierFitter

warnings.filterwarnings("ignore")

# ============================================================================
# PATHS
# ============================================================================
BASE = ""
PHENO_DIR = os.path.join(BASE, "output", "01_phenotypes")
SCORE_DIR = os.path.join(BASE, "output", "02_scores")
ENRICH_DIR = os.path.join(BASE, "output", "03b_enrichment")
OUT_DIR = os.path.join(BASE, "output", "07_supplement")
os.makedirs(OUT_DIR, exist_ok=True)

# ============================================================================
# SHARED SETTINGS
# ============================================================================
DISEASE_LABELS = {
    'CAD': 'Coronary artery disease',
    'T2D': 'Type 2 diabetes',
    'AF':  'Atrial fibrillation',
    'BC':  'Breast cancer',
    'CRC': 'Colorectal cancer',
    'PC':  'Prostate cancer',
    'CD':  "Crohn's disease",
    'VTE': 'Venous thromboembolism',
    'ISS': 'Ischaemic stroke',
    'AD':  "Alzheimer's disease",
}

SCORE_TYPES = ['PRS', 'ProRS', 'Combined']

SCORE_COLORS = {
    'PRS':      '#2166ac',
    'ProRS':    '#d73027',
    'Combined': '#1a9641',
}

plt.rcParams.update({
    'font.size': 9,
    'axes.labelsize': 9,
    'axes.titlesize': 10,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 8,
    'savefig.dpi': 300,
    'axes.spines.top': False,
    'axes.spines.right': False,
    'font.family': 'sans-serif',
})

def drop_prs_collision(df: pd.DataFrame) -> pd.DataFrame:
    return df.drop(columns=[c for c in df.columns if c.startswith("PRS_")], errors="ignore")



# FIG S1: C-INDEX DUMBBELL CHART

def fig_s1_discrimination(out_dir):
    perf = pd.read_csv(os.path.join(ENRICH_DIR, 'score_performance.csv'))

    prors_c = perf[perf['score_type'] == 'ProRS'].set_index('disease')['c_index']
    ordered = prors_c.sort_values(ascending=True).index.tolist()
    ymap = {d: i for i, d in enumerate(ordered)}

    fig, ax = plt.subplots(figsize=(7.5, 5.5))

    for disease in ordered:
        y = ymap[disease]
        vals = {}
        for st in ['PRS', 'ProRS', 'Combined']:
            row = perf[(perf['disease'] == disease) & (perf['score_type'] == st)]
            if not row.empty:
                vals[st] = float(row['c_index'].values[0])

        endpoints = [vals.get('PRS'), vals.get('Combined')]
        endpoints = [v for v in endpoints if v is not None]
        if len(endpoints) == 2:
            ax.plot(endpoints, [y, y], color='#cccccc', lw=1.5, zorder=1)

        for st in ['PRS', 'ProRS', 'Combined']:
            if st in vals:
                ax.scatter(vals[st], y, color=SCORE_COLORS[st],
                           s=70, zorder=3, clip_on=False, edgecolors='white',
                           linewidths=0.5)
                offset = 0.008 if st == 'Combined' else -0.008
                ha = 'left' if st == 'Combined' else 'right'
                if st in ('PRS', 'Combined'):
                    ax.text(vals[st] + offset, y + 0.15, f'{vals[st]:.3f}',
                            fontsize=6, color=SCORE_COLORS[st], ha=ha, va='bottom')

    ax.axvline(0.5, ls=':', lw=0.7, color='#bbbbbb', zorder=0)
    ax.text(0.503, len(ordered) - 0.3, 'Random', fontsize=6.5, color='#999999')

    ax.set_yticks(list(ymap.values()))
    ax.set_yticklabels([DISEASE_LABELS.get(d, d) for d in ordered])
    ax.set_xlabel('C-index (concordance statistic, held-out test set)')
    ax.set_xlim(0.49, 0.92)
    ax.set_ylim(-0.5, len(ordered) - 0.5)

    ax.set_title('Proteomic risk scores substantially improve\n'
                 'discrimination over PRS alone', pad=10)

    handles = [Line2D([0], [0], marker='o', color=SCORE_COLORS[st],
                      ls='None', ms=8, label=st, markeredgecolor='white',
                      markeredgewidth=0.5)
               for st in ['PRS', 'ProRS', 'Combined']]
    ax.legend(handles=handles, frameon=False, loc='lower right')
    ax.grid(axis='x', alpha=0.15, lw=0.5)

    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'figS1_discrimination.{ext}'),
                    bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved figS1_discrimination')



# FIG S2: PRS–ProRS CORRELATION BAR CHART

def fig_s2_correlation(out_dir):
    corr = pd.read_csv(os.path.join(ENRICH_DIR, 'prs_prors_correlation.csv'))

    corr['abs_r'] = corr['pearson_r'].abs()
    corr = corr.sort_values('abs_r', ascending=True).reset_index(drop=True)

    fig, ax = plt.subplots(figsize=(7, 5))

    colors = []
    for _, row in corr.iterrows():
        if row['p_value'] < 0.05 / len(corr):  
            colors.append('#d73027' if row['pearson_r'] > 0 else '#2166ac')
        else:
            colors.append('#cccccc')

    y_pos = np.arange(len(corr))
    bars = ax.barh(y_pos, corr['pearson_r'], color=colors, height=0.7,
                   edgecolor='white', linewidth=0.5)

    for i, (_, row) in enumerate(corr.iterrows()):
        r = row['pearson_r']
        sign = '+' if r >= 0 else ''
        pstr = ''
        if row['p_value'] < 0.001:
            pstr = ' ***'
        elif row['p_value'] < 0.01:
            pstr = ' **'
        elif row['p_value'] < 0.05:
            pstr = ' *'

        x_offset = 0.005 if r >= 0 else -0.005
        ha = 'left' if r >= 0 else 'right'
        ax.text(r + x_offset, i, f'{sign}{r:.3f}{pstr}',
                va='center', ha=ha, fontsize=7,
                color='#333333')

    ax.set_yticks(y_pos)
    ax.set_yticklabels([DISEASE_LABELS.get(d, d) for d in corr['disease']])
    ax.set_xlabel('Pearson correlation (PRS vs ProRS)')
    ax.axvline(0, ls='-', lw=0.8, color='#555555')
    ax.set_xlim(-0.05, 0.95)
    ax.set_ylim(-0.6, len(corr) - 0.4)

    ax.set_title('PRS and ProRS capture largely independent risk dimensions\n'
                 '(Pearson correlation between scores)', pad=10)

    sig_patch = mpatches.Patch(color='#d73027', label='Significant (Bonferroni)')
    ns_patch = mpatches.Patch(color='#cccccc', label='Not significant')
    ax.legend(handles=[sig_patch, ns_patch], frameon=False, loc='lower right',
              fontsize=7.5)

    ax.grid(axis='x', alpha=0.15, lw=0.5)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'figS2_prs_prors_correlation.{ext}'),
                    bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved figS2_prs_prors_correlation')


# FIG S3: CALIBRATION BY DECILE

def fig_s3_calibration(out_dir):
    calib = pd.read_csv(os.path.join(ENRICH_DIR, 'calibration_by_decile.csv'))

    eff = pd.read_csv(os.path.join(ENRICH_DIR, 'enrichment_efficiency_summary.csv'))
    prors_ratio = (eff[(eff['score_type'] == 'ProRS') &
                       (eff['stratum'] == 'Top 25%') &
                       (eff['horizon_years'] == 10)]
                   .set_index('disease')['risk_ratio_vs_all'])
    disease_order = [d for d in prors_ratio.sort_values(ascending=False).index
                     if d in calib['disease'].unique()]
    disease_order += [d for d in calib['disease'].unique()
                      if d not in disease_order]

    n_dis = len(disease_order)
    ncols = 5
    nrows = int(np.ceil(n_dis / ncols))

    fig, axes = plt.subplots(nrows, ncols, figsize=(16, 3.8 * nrows))
    if nrows == 1:
        axes = axes.reshape(1, -1)

    for idx, disease in enumerate(disease_order[:n_dis]):
        ri, ci = divmod(idx, ncols)
        ax = axes[ri][ci]

        sub = calib[calib['disease'] == disease]

        for st in ['PRS', 'ProRS', 'Combined']:
            s = sub[sub['score_type'] == st].sort_values('decile')
            if s.empty:
                continue
            obs = s['obs_cum_inc_10yr'].values * 100
            deciles = s['decile'].values

            ax.plot(deciles, obs, color=SCORE_COLORS[st], lw=1.8,
                    marker='o', ms=4, label=st, zorder=3)

        ax.set_title(DISEASE_LABELS.get(disease, disease), fontsize=8.5, pad=4)
        ax.set_xlabel('Score decile', fontsize=7.5)
        ax.set_ylabel('Observed 10-yr\ncum. incidence (%)', fontsize=7.5)
        ax.set_xticks(range(1, 11))
        ax.tick_params(labelsize=6.5)
        ax.grid(alpha=0.15, lw=0.5)

        if idx == 0:
            ax.legend(frameon=False, fontsize=7, loc='upper left')

    for idx in range(n_dis, nrows * ncols):
        ri, ci = divmod(idx, ncols)
        axes[ri][ci].set_visible(False)

    fig.suptitle('Score calibration: observed 10-year cumulative incidence by score decile',
                 fontsize=11, y=1.01)
    fig.tight_layout()
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'figS3_calibration_by_decile.{ext}'),
                    bbox_inches='tight')
    plt.close(fig)
    print(f'  Saved figS3_calibration_by_decile')


# FIG S4: KAPLAN-MEIER CURVES BY QUARTILE (5x6 GRID)

def fig_s4_km_quartiles(df, out_dir):
    print('\nGenerating KM Quartile Grid (5x6) with 95% CIs...')
    
    plot_diseases = list(DISEASE_LABELS.keys())
    
    # 5 rows x 6 columns. Made it wider (22 inches) to fit 6 plots nicely side-by-side.
    nrows = 5
    ncols = 6
    fig, axes = plt.subplots(nrows=nrows, ncols=ncols, figsize=(22, 16))
    
    # Nature Publishing Group (NPG) categorical color palette
    colors = ['#4DBBD5', '#00A087', '#E64B35', '#3C5488'] 
    labels = ['Q1 (Lowest 25%)', 'Q2', 'Q3', 'Q4 (Highest 25%)']
    
    for idx, disease in enumerate(plot_diseases):
        status_col = f"{disease}_status"
        time_col = f"{disease}_time"
        
        # Calculate row: integer division puts 2 diseases per row
        row_idx = idx // 2
        
        for st_idx, st in enumerate(SCORE_TYPES):
            # Calculate col: First disease goes to cols 0,1,2. Second goes to cols 3,4,5.
            col_idx = (idx % 2) * 3 + st_idx
            
            ax = axes[row_idx, col_idx]
            score_col = f"{st}_{disease}"
            
            if status_col not in df.columns or time_col not in df.columns or score_col not in df.columns:
                ax.set_visible(False)
                continue
                
            sub = df[[time_col, status_col, score_col]].dropna().copy()
            
            if len(sub) < 100:
                ax.text(0.5, 0.5, 'Insufficient Data', ha='center', va='center')
                continue
                
            try:
                sub['quartile'] = pd.qcut(sub[score_col], 4, labels=False, duplicates='drop')
            except ValueError:
                ax.text(0.5, 0.5, 'Error calculating quartiles', ha='center', va='center')
                continue
                
            kmf = KaplanMeierFitter()
            
            for q in range(4):
                q_data = sub[sub['quartile'] == q]
                if len(q_data) > 0:
                    kmf.fit(q_data[time_col], q_data[status_col], label=labels[q])
                    kmf.plot_cumulative_density(ax=ax, color=colors[q], ci_show=True, lw=1.5)
            
            disease_name = DISEASE_LABELS.get(disease, disease)
            ax.set_title(f"{disease_name} ({st})", fontsize=10, fontweight='bold')
            ax.set_xlabel("Years of Follow-up", fontsize=8)
            ax.set_ylabel("Cumulative Incidence", fontsize=8)
            ax.set_xlim(0, 10) 
            ax.grid(alpha=0.2, lw=0.5)
            ax.tick_params(labelsize=7)
            
            # Only put the legend on the very first plot (top-left)
            if row_idx == 0 and col_idx == 0:
                ax.legend(frameon=False, loc='upper left', fontsize=7.5)
            elif ax.get_legend():
                ax.get_legend().remove()

    def _ymax_within_xlim(ax, xmax=10.0):
        """
        Return the max y-value of all artists in ax where x <= xmax.
        Lines carry the KM curve; Collections carry the CI shading.
        This prevents data beyond the xlim from inflating the y-axis.
        """
        yvals = []
        for line in ax.get_lines():
            xd = np.asarray(line.get_xdata(), dtype=float)
            yd = np.asarray(line.get_ydata(), dtype=float)
            mask = xd <= xmax
            if mask.any():
                yvals.extend(yd[mask])
        for coll in ax.collections:
            for path in coll.get_paths():
                verts = path.vertices
                mask = verts[:, 0] <= xmax
                if mask.any():
                    yvals.extend(verts[mask, 1])
        return max(yvals) if yvals else ax.get_ylim()[1]

    # Equalise y-axes within each disease (across its 3 score-type panels) so
    # the scale floats freely per disease but is consistent across PRS/ProRS/Combined.
    for idx, disease in enumerate(plot_diseases):
        row_idx = idx // 2
        disease_axes = [
            axes[row_idx, (idx % 2) * 3 + st_idx]
            for st_idx in range(len(SCORE_TYPES))
            if axes[row_idx, (idx % 2) * 3 + st_idx].get_visible()
        ]
        if not disease_axes:
            continue
        ymax = max(_ymax_within_xlim(ax) for ax in disease_axes) * 1.05
        for ax in disease_axes:
            ax.set_ylim(0, ymax)

    fig.tight_layout(rect=[0, 0, 1, 0.98])
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(out_dir, f'figS4_km_quartiles.{ext}'), bbox_inches='tight')
    plt.close(fig)
    print(f'Saved figS4_km_quartiles to {out_dir}')


#
# MAIN
def main():
    print('=' * 60)
    print('GENERATING SUPPLEMENTARY FIGURES')
    print('=' * 60)
    print(f'Reading summary files from: {ENRICH_DIR}')
    print(f'Saving to:                  {OUT_DIR}\n')

    # Generate summary-based plots
    fig_s1_discrimination(OUT_DIR)
    fig_s2_correlation(OUT_DIR)
    fig_s3_calibration(OUT_DIR)
    
    print('\nLoading individual-level data for Kaplan-Meier curves...')
    try:
        pheno = pd.read_csv(os.path.join(PHENO_DIR, "phenotypes.csv"), low_memory=False)
        prs = pd.read_csv(os.path.join(PHENO_DIR, "prs_values.csv"), low_memory=False)
        pheno = pheno.merge(prs, on="eid", how="left")

        scores = pd.read_csv(os.path.join(SCORE_DIR, "scores_test.csv"), low_memory=False)
        scores = drop_prs_collision(scores)
        pheno = pheno.merge(scores, on="eid", how="left")

        test_eids = set(pd.read_csv(os.path.join(SCORE_DIR, "scores_test.csv"), usecols=["eid"])["eid"])
        df = pheno[pheno["eid"].isin(test_eids)].copy()
        print(f"Data loaded successfully. Test-set proteomics subset: {len(df):,} participants.")
        
        # Generate KM Plot
        fig_s4_km_quartiles(df, OUT_DIR)
    except FileNotFoundError as e:
        print(f"\nCould not load individual-level data for KM curves: {e}")
        print("Skipping figS4_km_quartiles.")

    print(f'\nAll supplementary figures saved to {OUT_DIR}')
    print('Done.')


if __name__ == '__main__':
    main()