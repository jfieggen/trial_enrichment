"""
08a_clinical_heatmap.py

Two-panel heatmap comparing clinical, score-based, and combined risk models
across ten diseases. Panel A: discrimination (C-index). Panel B: theoretical
sample size reduction at the top-quartile enrichment stratum.

"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt

# Paths
# ----------------------------------------------------------------------
SENS_DIR = Path("")
FIG_DIR  = SENS_DIR / "figures"
FIG_DIR.mkdir(parents=True, exist_ok=True)

CINDEX_CSV = SENS_DIR / "sensitivity_clinical_models_cindex.csv"
SS_CSV     = SENS_DIR / "sensitivity_clinical_models_sample_size_reduction.csv"

# Ordering and labels
# ----------------------------------------------------------------------
disease_order = ["AD", "T2D", "PC", "AF", "ISS", "CAD", "CD", "VTE", "CRC", "BC"]
disease_labels = {
    "AD":  "Alzheimer's disease",
    "T2D": "Type 2 diabetes",
    "PC":  "Prostate cancer",
    "AF":  "Atrial fibrillation",
    "ISS": "Ischaemic stroke",
    "CAD": "Coronary artery disease",
    "CD":  "Crohn's disease",
    "VTE": "Venous thromboembolism",
    "CRC": "Colorectal cancer",
    "BC":  "Breast cancer",
}

clinical_block = ["age_sex", "age_sex_bmi_smk", "clinical"]
score_block    = ["PRS", "ProRS", "Combined"]
combined_block = ["clinical_prs", "clinical_prors", "clinical_combined"]
model_order    = clinical_block + score_block + combined_block

model_labels = {
    "age_sex":           "Age + sex",
    "age_sex_bmi_smk":   "Age + sex\n+ BMI + smoke",
    "clinical":          "Clinical",
    "PRS":               "PRS",
    "ProRS":             "ProRS",
    "Combined":          "PRS + ProRS",
    "clinical_prs":      "Clinical\n+ PRS",
    "clinical_prors":    "Clinical\n+ ProRS",
    "clinical_combined": "Clinical\n+ PRS + ProRS",
}


# Load and pivot
# ----------------------------------------------------------------------
c_df = pd.read_csv(CINDEX_CSV)
s_df = pd.read_csv(SS_CSV)

c_mat = (
    c_df.pivot(index="disease", columns="model", values="c_index")
        .loc[disease_order, model_order]
)
s_mat = (
    s_df.pivot(index="disease", columns="model",
               values="theoretical_sample_size_reduction_percent")
        .loc[disease_order, model_order]
)

# Plot helper
# ----------------------------------------------------------------------
def draw_panel(ax, mat, vmin, vmax, cmap, fmt, cbar_label, title,
               *, dark_thr=0.55, dark_high=False, fig=None):
    """Draw an annotated heatmap into ax with three vertical block dividers
    and 'Clinical only / Score only / Clinical + score' labels above."""
    im = ax.imshow(mat.values, cmap=cmap, vmin=vmin, vmax=vmax, aspect="auto")
    for i in range(mat.shape[0]):
        for j in range(mat.shape[1]):
            v = mat.values[i, j]
            norm = (v - vmin) / (vmax - vmin)
            is_dark_cell = (norm > dark_thr) if dark_high else (norm < dark_thr)
            ax.text(
                j, i, fmt.format(v),
                ha="center", va="center",
                color="white" if is_dark_cell else "black",
                fontsize=9,
            )

    ax.set_xticks(range(len(model_order)))
    ax.set_xticklabels(
        [model_labels[m] for m in model_order],
        rotation=35, ha="right", fontsize=9,
    )
    ax.set_yticks(range(len(disease_order)))

    for x in [2.5, 5.5]:
        ax.axvline(x, color="white", linewidth=2.5)

    # Removed fontweight="bold"
    ax.set_title(title, loc="left", fontsize=12, pad=28)

    for x_idx, lbl in zip([1, 4, 7],
                          ["Clinical only", "Score only", "Clinical + score"]):
        # Removed fontweight="bold"
        ax.annotate(
            lbl, xy=(x_idx, -0.5), xycoords=("data", "data"),
            ha="center", va="bottom",
            fontsize=9.5, color="#333",
            annotation_clip=False,
        )

    cbar = fig.colorbar(im, ax=ax, fraction=0.04, pad=0.02)
    cbar.set_label(cbar_label, fontsize=10)
    return im



# Build figure
# ----------------------------------------------------------------------
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10})

# Increased figsize width from 15 to 18, and wspace from 0.10 to 0.15
fig, axes = plt.subplots(
    1, 2, figsize=(18, 8),
    gridspec_kw={"width_ratios": [1, 1], "wspace": 0.15},
)

draw_panel(
    axes[0], c_mat, vmin=0.50, vmax=0.92, cmap=plt.cm.viridis,
    fmt="{:.2f}", cbar_label="C-index",
    title="A. Discrimination (C-index)",
    dark_thr=0.55, dark_high=False, fig=fig,
)
axes[0].set_yticklabels([disease_labels[d] for d in disease_order], fontsize=10)

draw_panel(
    axes[1], s_mat, vmin=0, vmax=75, cmap=plt.cm.magma_r,
    fmt="{:.0f}%", cbar_label="Sample size reduction (%)",
    title="B. Sample size reduction (top 25% stratum)",
    dark_thr=0.55, dark_high=True, fig=fig,
)
axes[1].set_yticklabels([])

# Removed fontweight="bold"
fig.suptitle(
    "Discrimination and enrichment efficiency across clinical, "
    "score-based, and combined risk models",
    fontsize=12.5, y=1.0,
)

out_png = FIG_DIR / "figS_clinical_model_comparison.png"
out_pdf = FIG_DIR / "figS_clinical_model_comparison.pdf"
fig.savefig(out_png, dpi=300, bbox_inches="tight")
fig.savefig(out_pdf, bbox_inches="tight")
plt.close(fig)

print(f"Saved: {out_png}")
print(f"Saved: {out_pdf}")