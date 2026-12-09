# -*- coding: utf-8 -*-
"""
Step 2: Bivariate Analysis
===========================
- Pearson & Spearman correlation heatmaps (all numerical features)
- Box plots / Violin plots: categorical vs. numerical
- Pairplot of core target predictors
- Saves all plots as PNG files
"""

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from scipy import stats
from pathlib import Path

# ─── config ──────────────────────────────────────────────────────────────────
DATA_FILE = Path(__file__).resolve().parent / "student_cleaned.csv"
OUT_DIR = Path(__file__).resolve().parent

sns.set_theme(style="whitegrid", font_scale=1.05)

def savefig(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


# ─── load data ───────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n")

# All numeric columns (excluding OHE dummies for correlations)
OHE_COLS = [c for c in df.columns if any(
    c.startswith(p) for p in ["Mjob_", "Fjob_", "reason_", "guardian_"]
)]
NUM_CORE = [c for c in df.columns if c not in OHE_COLS]


# ─────────────────────────────────────────────────────────────────────────────
# 1. PEARSON CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
print("=== Pearson Correlation Heatmap ===")

pearson_corr = df[NUM_CORE].corr(method="pearson")

fig, ax = plt.subplots(figsize=(16, 13))
mask = np.triu(np.ones_like(pearson_corr, dtype=bool), k=1)  # show lower triangle
sns.heatmap(
    pearson_corr,
    mask=mask,
    annot=True, fmt=".2f", annot_kws={"size": 7},
    cmap="coolwarm", center=0, vmin=-1, vmax=1,
    linewidths=0.4, linecolor="white",
    square=True, ax=ax,
    cbar_kws={"shrink": 0.7, "label": "Pearson r"}
)
ax.set_title("Pearson Correlation Matrix (all numerical features)", fontsize=14, pad=12)
ax.tick_params(axis="x", rotation=45, labelsize=8)
ax.tick_params(axis="y", rotation=0,  labelsize=8)
fig.tight_layout()
savefig(fig, "step2_correlation_heatmap_pearson.png")


# ─────────────────────────────────────────────────────────────────────────────
# 2. SPEARMAN CORRELATION HEATMAP
# ─────────────────────────────────────────────────────────────────────────────
print("=== Spearman Correlation Heatmap ===")

spearman_corr = df[NUM_CORE].corr(method="spearman")

fig, ax = plt.subplots(figsize=(16, 13))
sns.heatmap(
    spearman_corr,
    mask=mask,
    annot=True, fmt=".2f", annot_kws={"size": 7},
    cmap="coolwarm", center=0, vmin=-1, vmax=1,
    linewidths=0.4, linecolor="white",
    square=True, ax=ax,
    cbar_kws={"shrink": 0.7, "label": "Spearman rho"}
)
ax.set_title("Spearman Correlation Matrix (all numerical features)", fontsize=14, pad=12)
ax.tick_params(axis="x", rotation=45, labelsize=8)
ax.tick_params(axis="y", rotation=0,  labelsize=8)
fig.tight_layout()
savefig(fig, "step2_correlation_heatmap_spearman.png")


# ─────────────────────────────────────────────────────────────────────────────
# 3. FOCUSED HEATMAP: G3 correlations (top predictors bar chart)
# ─────────────────────────────────────────────────────────────────────────────
print("=== G3 Correlation Bar Chart ===")

g3_corr = pearson_corr["G3"].drop("G3").sort_values()
colors = ["#d62728" if v < 0 else "#1f77b4" for v in g3_corr.values]

fig, ax = plt.subplots(figsize=(8, 11))
ax.barh(g3_corr.index, g3_corr.values, color=colors, edgecolor="white", linewidth=0.5)
ax.axvline(0, color="black", linewidth=0.8)
ax.set_xlabel("Pearson r with G3")
ax.set_title("Feature Correlations with Final Grade (G3)", fontsize=13)
for i, (val, name) in enumerate(zip(g3_corr.values, g3_corr.index)):
    ha = "right" if val < 0 else "left"
    offset = -0.005 if val < 0 else 0.005
    ax.text(val + offset, i, f"{val:.2f}", va="center", ha=ha, fontsize=7.5)
fig.tight_layout()
savefig(fig, "step2_g3_correlation_bar.png")


# ─────────────────────────────────────────────────────────────────────────────
# 4. BOX PLOTS: key categorical vs. G3
# ─────────────────────────────────────────────────────────────────────────────
print("=== Box Plots: Categorical vs G3 ===")

box_cats = {
    "sex":        {0: "Female", 1: "Male"},
    "romantic":   {0: "No", 1: "Yes"},
    "higher":     {0: "No", 1: "Yes"},
    "address":    {0: "Rural", 1: "Urban"},
    "internet":   {0: "No", 1: "Yes"},
    "schoolsup":  {0: "No", 1: "Yes"},
    "paid":       {0: "No", 1: "Yes"},
    "activities": {0: "No", 1: "Yes"},
}

for col, lmap in box_cats.items():
    df_plot = df.copy()
    df_plot["_label"] = df_plot[col].map(lmap)
    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)

    # Box plot
    order = list(lmap.values())
    sns.boxplot(data=df_plot, x="_label", y="G3", order=order,
                palette="muted", width=0.5, ax=axes[0])
    # significance test
    g0 = df_plot[df_plot[col] == 0]["G3"]
    g1 = df_plot[df_plot[col] == 1]["G3"]
    stat, pval = stats.mannwhitneyu(g0, g1, alternative="two-sided")
    axes[0].set_title(f"G3 by {col}  (MW p={pval:.4f})")
    axes[0].set_xlabel(col); axes[0].set_ylabel("G3 (Final Grade)")

    # Violin plot
    sns.violinplot(data=df_plot, x="_label", y="G3", order=order,
                   palette="muted", inner="quartile", ax=axes[1])
    axes[1].set_title(f"Violin: G3 by {col}")
    axes[1].set_xlabel(col); axes[1].set_ylabel("")

    fig.suptitle(f"G3 distribution by '{col}'", fontsize=13, y=1.01)
    fig.tight_layout()
    savefig(fig, f"step2_boxplot_{col}_G3.png")


# ─────────────────────────────────────────────────────────────────────────────
# 5. BOX PLOTS: ordinal variables vs. G3
# ─────────────────────────────────────────────────────────────────────────────
print("=== Box Plots: Ordinal vs G3 ===")

ordinal_cats = {
    "Medu":      "Mother's Education Level",
    "Fedu":      "Father's Education Level",
    "studytime": "Weekly Study Time",
    "failures":  "Past Class Failures",
    "Dalc":      "Workday Alcohol Consumption",
    "Walc":      "Weekend Alcohol Consumption",
    "goout":     "Going Out with Friends",
    "health":    "Health Status",
}

for col, label in ordinal_cats.items():
    fig, ax = plt.subplots(figsize=(9, 4))
    order = sorted(df[col].unique())
    palette = sns.color_palette("Blues_d", n_colors=len(order))
    sns.boxplot(data=df, x=col, y="G3", order=order,
                palette=palette, width=0.55, ax=ax)
    # Kruskal-Wallis test across groups
    groups = [df[df[col] == v]["G3"].values for v in order]
    stat, pval = stats.kruskal(*groups)
    ax.set_title(f"G3 by {label}  (Kruskal-Wallis p={pval:.4f})", fontsize=12)
    ax.set_xlabel(label)
    ax.set_ylabel("G3 (Final Grade)")
    # median labels
    medians = df.groupby(col)["G3"].median()
    for i, v in enumerate(order):
        if v in medians.index:
            ax.text(i, medians[v] + 0.3, f"{medians[v]:.1f}",
                    ha="center", fontsize=8.5, color="#222")
    fig.tight_layout()
    savefig(fig, f"step2_boxplot_{col}_G3.png")


# ─────────────────────────────────────────────────────────────────────────────
# 6. VIOLIN PLOT: Mjob (original) vs G3 — reconstructed from OHE dummies
# ─────────────────────────────────────────────────────────────────────────────
print("=== Violin: Mjob / Fjob (reconstructed) vs G3 ===")

for job_prefix, label in [("Mjob", "Mother's Job"), ("Fjob", "Father's Job")]:
    dummy_cols = [c for c in df.columns if c.startswith(job_prefix + "_")]
    df_job = df.copy()
    df_job[job_prefix] = df_job[dummy_cols].idxmax(axis=1).str.replace(job_prefix + "_", "", regex=False)

    fig, ax = plt.subplots(figsize=(10, 4))
    order = sorted(df_job[job_prefix].unique())
    sns.violinplot(data=df_job, x=job_prefix, y="G3", order=order,
                   palette="Set2", inner="box", ax=ax)
    ax.set_title(f"G3 distribution by {label}", fontsize=12)
    ax.set_xlabel(label)
    ax.set_ylabel("G3 (Final Grade)")
    fig.tight_layout()
    savefig(fig, f"step2_violin_{job_prefix}_G3.png")


# ─────────────────────────────────────────────────────────────────────────────
# 7. BOX PLOT: Mjob vs absences
# ─────────────────────────────────────────────────────────────────────────────
print("=== Box Plot: Mjob vs Absences ===")

dummy_cols = [c for c in df.columns if c.startswith("Mjob_")]
df_mjob = df.copy()
df_mjob["Mjob"] = df_mjob[dummy_cols].idxmax(axis=1).str.replace("Mjob_", "", regex=False)

fig, ax = plt.subplots(figsize=(9, 4))
order = sorted(df_mjob["Mjob"].unique())
sns.boxplot(data=df_mjob, x="Mjob", y="absences", order=order,
            palette="Paired", width=0.55, ax=ax)
ax.set_title("Absences distribution by Mother's Job", fontsize=12)
ax.set_xlabel("Mother's Job")
ax.set_ylabel("Absences")
fig.tight_layout()
savefig(fig, "step2_boxplot_Mjob_absences.png")


# ─────────────────────────────────────────────────────────────────────────────
# 8. PAIRPLOT: core target predictors
# ─────────────────────────────────────────────────────────────────────────────
print("=== Pairplot: Core Target Predictors ===")

PAIRPLOT_COLS = ["G1", "G2", "G3", "absences", "studytime", "failures"]

# Color by pass/fail (G3 >= 10)
df_pair = df[PAIRPLOT_COLS].copy()
df_pair["Pass"] = (df["G3"] >= 10).map({True: "Pass (G3>=10)", False: "Fail (G3<10)"})

g = sns.pairplot(
    df_pair, vars=PAIRPLOT_COLS,
    hue="Pass", palette={"Pass (G3>=10)": "#2196F3", "Fail (G3<10)": "#FF5722"},
    plot_kws={"alpha": 0.4, "s": 15, "edgecolor": "none"},
    diag_kind="kde",
    corner=True
)
g.figure.suptitle("Pairplot: Core Grade Predictors (coloured by Pass/Fail)", y=1.01, fontsize=13)
g.figure.set_size_inches(11, 11)
savefig(g.figure, "step2_pairplot_core_predictors.png")


# ─────────────────────────────────────────────────────────────────────────────
# 9. SCATTER: G1 vs G3 and G2 vs G3 with regression line
# ─────────────────────────────────────────────────────────────────────────────
print("=== Scatter: Grade Progression ===")

fig, axes = plt.subplots(1, 2, figsize=(11, 4))
for ax, (xcol, title) in zip(axes, [("G1", "G1 vs G3"), ("G2", "G2 vs G3")]):
    r, p = stats.pearsonr(df[xcol], df["G3"])
    sns.regplot(data=df, x=xcol, y="G3", ax=ax,
                scatter_kws={"alpha": 0.35, "s": 18, "color": "#4C72B0"},
                line_kws={"color": "#d62728", "lw": 1.8})
    ax.set_title(f"{title}  (r={r:.3f}, p={p:.2e})", fontsize=11)
    ax.set_xlabel(xcol); ax.set_ylabel("G3")
fig.suptitle("Grade Progression: G1/G2 → G3", fontsize=13)
fig.tight_layout()
savefig(fig, "step2_scatter_grade_progression.png")


# ─────────────────────────────────────────────────────────────────────────────
# 10. SCATTER: absences vs G3
# ─────────────────────────────────────────────────────────────────────────────
print("=== Scatter: Absences vs G3 ===")

r, p = stats.pearsonr(df["absences"], df["G3"])
fig, ax = plt.subplots(figsize=(7, 4))
sns.regplot(data=df, x="absences", y="G3", ax=ax,
            scatter_kws={"alpha": 0.4, "s": 20, "color": "#FF7F0E"},
            line_kws={"color": "#d62728", "lw": 1.8})
ax.set_title(f"Absences vs G3  (Pearson r={r:.3f}, p={p:.4f})", fontsize=12)
ax.set_xlabel("Absences"); ax.set_ylabel("G3 (Final Grade)")
fig.tight_layout()
savefig(fig, "step2_scatter_absences_G3.png")


# ─────────────────────────────────────────────────────────────────────────────
# 11. Summary: top correlations with G3
# ─────────────────────────────────────────────────────────────────────────────
print("\n=== Top Pearson Correlations with G3 ===")
g3_top = pearson_corr["G3"].drop("G3").abs().sort_values(ascending=False).head(15)
print(g3_top.to_string())

print("\n=== Top Spearman Correlations with G3 ===")
sp_g3 = spearman_corr["G3"].drop("G3").abs().sort_values(ascending=False).head(15)
print(sp_g3.to_string())

print("\n=== Done. All Step 2 plots saved. ===")
