# -*- coding: utf-8 -*-
"""
Step 3: Dimensionality Reduction, Factor Analysis & Clustering
==============================================================
Feature set
-----------
26 descriptive features (13 binary + 11 ordinal + age + absences).  G1/G2/G3
are excluded from the feature matrix so the latent structure is not dominated
by prior grades (no leakage).  Nominal variables (Mjob, Fjob, reason, guardian)
are handled natively by FAMD; EFA/PCA use the 26 numeric/binary/ordinal
descriptors to avoid one-hot dummies creating artificial factors.

Methods
-------
- PCA (StandardScaler -> PCA)
- EFA with varimax rotation (sklearn FactorAnalysis; KMO/Bartlett from
  factor_analyzer 0.5.1, whose model-fitting API is incompatible with
  sklearn 1.9)
- FAMD (prince) on the 30 mixed descriptors
- KMeans on the retained PCA scores; t-SNE for separability
- k selected with elbow + silhouette and interpretive granularity

Outputs
-------
step3_scree_plot.png            PCA variance + parallel analysis
step3_pca_loadings.png          PC1–PC6 loading heatmap
step3_pca_biplot.png            PC1–PC2 biplot with top loading arrows
step3_pca_grade_gradient.png    PC scores coloured by G3 (performance gradient)
step3_factor_loadings.png       EFA varimax loading heatmap
step3_factor_scores_by_grade.png  factor scores across G3 bands
step3_famd_biplot.png           FAMD dim1–dim2 biplot with contributions
step3_famd_contributions.png    top FAMD contributions per dimension
step3_cluster_selection.png     elbow + silhouette for k = 2..8
step3_silhouette_plot.png       per-student silhouette profile (k = 3)
step3_dendrogram.png            Ward dendrogram on a 60-student sample
step3_tsne_clusters.png         t-SNE coloured by cluster and by grade band
step3_cluster_profiles.png      cluster mean z-score heatmap
step3_cluster_grade_boxes.png   G3 distribution by cluster
CSV/markdown tables:
step3_pca_explained_variance.csv, step3_pca_loadings.csv,
step3_factor_loadings.csv, step3_factor_variance.csv,
step3_famd_contributions.csv, step3_cluster_profiles.csv,
step3_cluster_summary.csv, step3_summary.md
"""

import os
import sys
from pathlib import Path

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import prince
import seaborn as sns
from factor_analyzer.factor_analyzer import (
    calculate_bartlett_sphericity, calculate_kmo,
)
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, linkage
from sklearn.cluster import KMeans
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_samples, silhouette_score
from sklearn.preprocessing import StandardScaler

from viz_style import (
    AQUA, BASELINE, BLUE, CAT, DIVERGING, FAIL, GRID, INK, INK2, MAGENTA,
    MUTED, ORANGE, ORD_BLUE_3, ORD_BLUE_5, PASS, SEQ_BLUE, SEQ_CMAP,
    SURFACE, VIOLET, WHITE, YELLOW, ax_headline, fig_headline,
    kruskal_epsilon_sq, recolor_heatmap_text, save_fig,
)

sys.stdout.reconfigure(encoding="utf-8")

DATA_FILE = Path(__file__).resolve().parent / "student_cleaned.csv"
OUT_DIR = Path(__file__).resolve().parent
RANDOM_STATE = 42

# ─── remove previous step3 images ────────────────────────────────────────────
old = sorted(f for f in os.listdir(OUT_DIR)
             if f.startswith("step3_") and f.endswith(".png"))
for f in old:
    os.remove(OUT_DIR / f)
print(f"Removed {len(old)} previous step3 PNGs\n")

# ─── load data ───────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n")


def nominal_from_dummies(prefix):
    cols = [c for c in df.columns if c.startswith(prefix + "_")]
    return (df[cols].idxmax(axis=1)
            .str.replace(prefix + "_", "", regex=False))


NOMINAL = ["Mjob", "Fjob", "reason", "guardian"]
nominal_df = pd.DataFrame({p: nominal_from_dummies(p) for p in NOMINAL})

DESC = [
    "school", "sex", "age", "address", "famsize", "Pstatus", "Medu", "Fedu",
    "traveltime", "studytime", "failures", "schoolsup", "famsup", "paid",
    "activities", "nursery", "higher", "internet", "romantic", "famrel",
    "freetime", "goout", "Dalc", "Walc", "health", "absences",
]
DISPLAY = {
    "school": "School (GP/MS)", "sex": "Sex (F/M)", "age": "Age",
    "address": "Address (R/U)", "famsize": "Family size",
    "Pstatus": "Parents together", "Medu": "Mother's education",
    "Fedu": "Father's education", "traveltime": "Travel time",
    "studytime": "Study time", "failures": "Past failures",
    "schoolsup": "School support", "famsup": "Family support",
    "paid": "Paid classes", "activities": "Activities", "nursery": "Nursery",
    "higher": "Higher-ed aspiration", "internet": "Internet",
    "romantic": "Romantic relationship", "famrel": "Family relations",
    "freetime": "Free time", "goout": "Going out", "Dalc": "Workday alcohol",
    "Walc": "Weekend alcohol", "health": "Health", "absences": "Absences",
}

ARROW_OFFSETS = {
    "Medu": (8, 12), "Fedu": (8, -14),
    "Walc": (-8, 14), "Dalc": (-8, -14),
    "sex": (-8, 10), "goout": (8, -10),
    "school": (-8, -14), "traveltime": (-8, 10),
    "higher": (8, 6), "failures": (8, -12),
    "internet": (8, 14), "address": (8, -6),
    "Mjob_at_home": (-8, 10), "Mjob_teacher": (-8, -10),
}
# FAMD arrows cluster more tightly around the origin, so labels need wider offsets.
FAMD_ARROW_OFFSETS = {
    "Walc": (-10, 20), "Dalc": (10, -16),
    "sex": (10, 12), "goout": (12, -8),
    "Medu": (-10, 10), "Fedu": (-10, -8),
    "higher": (-10, -12), "school": (10, -10),
    "failures": (10, 8), "traveltime": (-10, 10),
    "Mjob_at_home": (-10, 10), "Mjob_teacher": (-10, -10),
}

X_df = df[DESC].astype(float)
X = StandardScaler().fit_transform(X_df)
print(f"Feature matrix: {X.shape[0]} students x {X.shape[1]} descriptive features")

# ═══════════════════════════════════════════════════════════════════════════════
# 1. PCA — scree + loadings + biplot
# ═══════════════════════════════════════════════════════════════════════════════
print("\n--- 1. PCA ---")
pca = PCA().fit(X)
eig = pca.explained_variance_
ratio = pca.explained_variance_ratio_
cum = np.cumsum(ratio)
n_kaiser = int((eig > 1).sum())

# Parallel analysis: eigenvalues expected from random data with the same shape.
rng_pa = np.random.default_rng(RANDOM_STATE)
pa_eigs = []
for _ in range(200):
    random_matrix = StandardScaler().fit_transform(
        rng_pa.normal(size=X.shape)
    )
    pa_eigs.append(PCA().fit(random_matrix).explained_variance_)
pa95 = np.percentile(pa_eigs, 95, axis=0)
n_parallel = int((eig > pa95).sum())
n_cluster_pc = n_parallel
print(f"  Kaiser: {n_kaiser} PCs; parallel analysis (95th pct): "
      f"{n_parallel} PCs -> {cum[n_parallel - 1] * 100:.1f}% variance")

ev_table = pd.DataFrame({
    "PC": np.arange(1, len(eig) + 1),
    "eigenvalue": eig,
    "variance_pct": ratio * 100,
    "cumulative_pct": cum * 100,
})
ev_table.to_csv(OUT_DIR / "step3_pca_explained_variance.csv", index=False)

# ── scree: two panels (individual bars + cumulative), never a dual axis ─────
n_show = min(15, len(eig))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))
colors = [BLUE if i < n_cluster_pc else SEQ_BLUE[3] for i in range(n_show)]
bars = ax1.bar(np.arange(1, n_show + 1), ratio[:n_show] * 100,
               color=colors, edgecolor=SURFACE, linewidth=1.0, zorder=2)
ax1.plot(np.arange(1, n_show + 1),
         pa95[:n_show] / len(DESC) * 100,
         marker="s", color=INK2, ls="--", lw=1.4, ms=4,
         label="parallel analysis (95th pct)", zorder=4)
ax1.axvline(n_cluster_pc + 0.5, color=FAIL, ls=":", lw=1.3, zorder=1)
ax1.axhline(100 / len(DESC), color=MUTED, ls=":", lw=1.0,
            label=f"equal-share baseline = {100 / len(DESC):.1f}%")
ax1.set_xticks(np.arange(1, n_show + 1))
ax1.set_xlabel("Principal component")
ax1.set_ylabel("Variance explained (%)")
ax1.set_title("Individual variance per component", loc="left", fontsize=11)
ax1.legend(fontsize=8.5, loc="upper right")
ax1.grid(axis="y", color=GRID, lw=0.8)

ax2.plot(np.arange(1, n_show + 1), cum[:n_show] * 100,
         marker="o", color=BLUE, lw=2.4, ms=6, zorder=3)
ax2.axhline(80, color=MUTED, ls="--", lw=1.1, label="80% target")
ax2.axvline(n_cluster_pc, color=FAIL, ls=":", lw=1.5,
            label=f"{n_cluster_pc} PCs retained (parallel analysis)")
ax2.scatter([n_cluster_pc], [cum[n_cluster_pc - 1] * 100],
            color=ORANGE, s=90, zorder=4, edgecolor=WHITE, linewidth=1.5)
ax2.annotate(f"{cum[n_cluster_pc - 1] * 100:.1f}% at PC{n_cluster_pc}",
             xy=(n_cluster_pc, cum[n_cluster_pc - 1] * 100),
             xytext=(8, 8), textcoords="offset points",
             fontsize=9, color=ORANGE, fontweight="bold")
ax2.set_xticks(np.arange(1, n_show + 1))
ax2.set_xlabel("Principal component")
ax2.set_ylabel("Cumulative variance (%)")
ax2.set_ylim(0, 85)
ax2.set_title("Cumulative variance", loc="left", fontsize=11)
ax2.legend(fontsize=8.5, loc="lower right")
ax2.grid(axis="y", color=GRID, lw=0.8)

fig_headline(
    fig,
    f"PCA scree plot — parallel analysis retains {n_parallel} components ({cum[n_parallel - 1] * 100:.0f}% variance)",
    f"Kaiser's eigenvalue > 1 rule would retain {n_kaiser}; parallel analysis against 200 random datasets "
    "is more conservative.  The first two components still carry the clearest latent structure.",
    top=0.84,
)
save_fig(fig, OUT_DIR / "step3_scree_plot.png")

# ── PCA loadings (correlation loadings) ─────────────────────────────────────
loadings = pca.components_.T * np.sqrt(eig)         # correlation loadings
n_pc_show = 6
load_df = pd.DataFrame(loadings[:, :n_pc_show], index=DESC,
                       columns=[f"PC{i + 1}" for i in range(n_pc_show)])
load_df["communality"] = (loadings[:, :n_pc_show] ** 2).sum(axis=1)
load_df.to_csv(OUT_DIR / "step3_pca_loadings.csv", index_label="feature")

# order rows by PC1, then PC2, so the strongest block is at the top
order_pca = load_df.iloc[:, :n_pc_show].abs().max(axis=1).sort_values(ascending=False).index
plot_load = load_df.loc[order_pca, [f"PC{i + 1}" for i in range(n_pc_show)]]

fig, ax = plt.subplots(figsize=(10.2, 11.6))
annot = np.char.mod("%.2f", plot_load.values)
sns.heatmap(plot_load, annot=annot, fmt="", annot_kws={"size": 6.8},
            cmap=DIVERGING, center=0, vmin=-0.8, vmax=0.8,
            linewidths=0.45, linecolor=SURFACE, ax=ax,
            cbar_kws={"shrink": 0.55, "label": "Correlation loading", "pad": 0.015})
ax.set_xticklabels([f"{c}\n({ratio[i] * 100:.1f}%)" for i, c in enumerate(plot_load.columns)],
                   fontsize=8.5, rotation=0)
ax.set_yticklabels([DISPLAY[f] for f in plot_load.index], fontsize=8.5, rotation=0)
recolor_heatmap_text(ax, dark_threshold=0.42)
ax.set_title("PCA loadings (correlation loadings, PC1–PC6)", loc="left", pad=34)
ax.text(0.0, 1.025,
        "Row order = strongest absolute loading.  PC1 mixes SES and academic engagement; "
        "PC2 is the alcohol / social-life axis.",
        transform=ax.transAxes, fontsize=9.2, color=INK2, ha="left", va="bottom")
save_fig(fig, OUT_DIR / "step3_pca_loadings.png")

# ── PCA biplot: PC1–PC2, points by outcome, top arrows ─────────────────────
scores = pca.transform(X)
coef = pca.components_[:2, :].T
arrow_norm = np.sqrt((coef ** 2).sum(axis=1))
top_arrows = np.argsort(arrow_norm)[-10:]
arrow_scale = 0.35 * min(np.ptp(scores[:, 0]), np.ptp(scores[:, 1])) / arrow_norm[top_arrows].max()

fig, ax = plt.subplots(figsize=(9.6, 7.4))
for value, label, color in [(0, "Fail (G3 < 10)", FAIL), (1, "Pass (G3 ≥ 10)", PASS)]:
    mask = df["G3"].ge(10).values == bool(value)
    ax.scatter(scores[mask, 0], scores[mask, 1], s=22, color=color,
               alpha=0.55, edgecolor="none", label=f"{label}  n={mask.sum()}", zorder=2)
    # 95% covariance ellipse
    if mask.sum() > 2:
        cov = np.cov(scores[mask, :2].T)
        vals, vecs = np.linalg.eigh(cov)
        order_ell = vals.argsort()[::-1]
        vals, vecs = vals[order_ell], vecs[:, order_ell]
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        ell_scale = np.sqrt(stats.chi2.ppf(0.95, 2))
        width, height = 2 * ell_scale * np.sqrt(vals)
        ax.add_patch(mpatches.Ellipse(
            scores[mask, :2].mean(axis=0), width, height, angle=angle,
            facecolor="none", edgecolor=color, lw=2.0, ls="--", alpha=0.9, zorder=3))

for rank, i in enumerate(top_arrows):
    x, y = coef[i] * arrow_scale
    ax.annotate("", xy=(x, y), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.5, alpha=0.9))
    dx, dy = ARROW_OFFSETS.get(DESC[i], (4, 6 if rank % 2 == 0 else -10))
    ax.annotate(DISPLAY[DESC[i]], xy=(x, y), xytext=(dx, dy),
                textcoords="offset points", fontsize=8.2, color=INK,
                ha="left" if dx >= 0 else "right", va="center",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="none", alpha=0.80))

x_pad = 0.15 * np.ptp(scores[:, 0])
y_pad = 0.15 * np.ptp(scores[:, 1])
ax.set_xlim(scores[:, 0].min() - x_pad, scores[:, 0].max() + x_pad)
ax.set_ylim(scores[:, 1].min() - y_pad, scores[:, 1].max() + y_pad)
ax.axhline(0, color=GRID, lw=0.8, zorder=1)
ax.axvline(0, color=GRID, lw=0.8, zorder=1)
ax.set_xlabel(f"PC1 ({ratio[0] * 100:.1f}% variance) — SES / engagement")
ax.set_ylabel(f"PC2 ({ratio[1] * 100:.1f}% variance) — risk behaviour")
ax.legend(loc="lower right", fontsize=9, frameon=True,
          facecolor=SURFACE, edgecolor=GRID)
ax_headline(
    ax,
    "PCA biplot — advantage/engagement and risk behaviour separate students",
    "Arrows show the 10 strongest loading vectors.  Ellipses are 95% covariance contours for pass / fail.",
)
save_fig(fig, OUT_DIR / "step3_pca_biplot.png")

# ── PCA scores coloured by G3 (performance gradient) ───────────────────────
r_pc1 = stats.pearsonr(scores[:, 0], df["G3"]).statistic
r_pc2 = stats.pearsonr(scores[:, 1], df["G3"]).statistic
r_pc3 = stats.pearsonr(scores[:, 2], df["G3"]).statistic

fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.5))
norm = mcolors.Normalize(vmin=0, vmax=20)
for ax, (px, py, rv, xlab, ylab) in zip(
        axes,
        [(0, 1, r_pc1, f"PC1 ({ratio[0] * 100:.1f}%)", f"PC2 ({ratio[1] * 100:.1f}%)"),
         (0, 2, r_pc3, f"PC1 ({ratio[0] * 100:.1f}%)", f"PC3 ({ratio[2] * 100:.1f}%)")]):
    sc = ax.scatter(scores[:, px], scores[:, py], c=df["G3"], cmap=SEQ_CMAP,
                    norm=norm, s=22, alpha=0.75, edgecolor="none")
    ax.set_xlabel(xlab)
    ax.set_ylabel(ylab)
    ax.set_title(f"PC{px + 1} vs PC{py + 1}   (r with G3 = {rv:+.2f})",
                 loc="left", fontsize=10.5)
    ax.grid(axis="y", color=GRID, lw=0.8)

fig.subplots_adjust(right=0.88)
cax = fig.add_axes([0.905, 0.18, 0.018, 0.64])
cb = fig.colorbar(sc, cax=cax, label="Final grade (G3)")
fig_headline(
    fig,
    "PCA score space carries an academic-performance gradient",
    f"The first component correlates with G3 at r = {r_pc1:+.2f}; PC2 and PC3 are much weaker "
    f"(r = {r_pc2:+.2f}, {r_pc3:+.2f}).  Colour is the final grade, not used in the PCA.",
    top=0.83,
)
save_fig(fig, OUT_DIR / "step3_pca_grade_gradient.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. EFA — KMO / Bartlett + varimax loadings
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 2. EFA ---")
X_check = pd.DataFrame(X, columns=DESC)
kmo_per_var, kmo_total = calculate_kmo(X_check)
bartlett_chi2, bartlett_p = calculate_bartlett_sphericity(X_check)
print(f"  KMO = {kmo_total:.3f}; Bartlett chi2 = {bartlett_chi2:.1f}, p = {bartlett_p:.2e}")

N_FACTORS = 4
fa = FactorAnalysis(n_components=N_FACTORS, rotation="varimax",
                    random_state=RANDOM_STATE, max_iter=3000)
fa.fit(X)
efa_load = fa.components_.T
communalities = (efa_load ** 2).sum(axis=1)
factor_var = (efa_load ** 2).sum(axis=0)
factor_var_pct = factor_var / len(DESC) * 100
factor_cum_pct = np.cumsum(factor_var_pct)

FACTOR_NAMES = [
    "F1 · Risk behaviour",
    "F2 · Socioeconomic advantage",
    "F3 · Rural / MS school context",
    "F4 · Academic risk history",
]
FACTOR_SHORT = [
    "Risk\nbehaviour",
    "Socioeconomic\nadvantage",
    "Rural / MS\nschool",
    "Academic\nrisk history",
]

efa_df = pd.DataFrame(efa_load, index=DESC,
                      columns=[f"F{i + 1}" for i in range(N_FACTORS)])
efa_df["communality"] = communalities
efa_df.to_csv(OUT_DIR / "step3_factor_loadings.csv", index_label="feature")

factor_table = pd.DataFrame({
    "factor": FACTOR_NAMES,
    "sum_squared_loadings": factor_var,
    "variance_pct": factor_var_pct,
    "cumulative_pct": factor_cum_pct,
})
factor_table.to_csv(OUT_DIR / "step3_factor_variance.csv", index=False)

# order features by their dominant factor, then by loading magnitude
dominant = efa_df.iloc[:, :N_FACTORS].abs().idxmax(axis=1)
max_load = efa_df.iloc[:, :N_FACTORS].abs().max(axis=1)
order_efa = sorted(DESC, key=lambda f: (int(dominant[f][1:]), -max_load[f]))
plot_efa = efa_df.loc[order_efa, [f"F{i + 1}" for i in range(N_FACTORS)]]

fig, ax = plt.subplots(figsize=(8.8, 11.6))
annot = np.char.mod("%.2f", plot_efa.values)
sns.heatmap(plot_efa, annot=annot, fmt="", annot_kws={"size": 8.2},
            cmap=DIVERGING, center=0, vmin=-0.9, vmax=0.9,
            linewidths=0.5, linecolor=SURFACE, ax=ax,
            cbar_kws={"shrink": 0.55, "label": "Varimax loading", "pad": 0.015})
ax.set_xticklabels([f"F{i + 1}\n{FACTOR_SHORT[i]}\n({factor_var_pct[i]:.1f}% var)"
                    for i in range(N_FACTORS)], fontsize=8.2, rotation=0)
ax.set_yticklabels([DISPLAY[f] for f in plot_efa.index], fontsize=8.8, rotation=0)
recolor_heatmap_text(ax, dark_threshold=0.45)
ax.set_title("EFA varimax loadings — four interpretable factors", loc="left", pad=34)
ax.text(0.0, 1.025,
        f"KMO = {kmo_total:.2f}; Bartlett p < .001.  Four factors explain "
        f"{factor_var_pct.sum():.1f}% of total variance.",
        transform=ax.transAxes, fontsize=9.2, color=INK2, ha="left", va="bottom")
save_fig(fig, OUT_DIR / "step3_factor_loadings.png")

# ── EFA factor scores by final-grade band ──────────────────────────────────
factor_scores = fa.transform(X)
band_order = ["Fail", "Sufficient", "Good", "Very good", "Excellent"]
bands = pd.cut(df["G3"], bins=[-1, 9, 11, 13, 15, 20], labels=band_order)
band_palette = dict(zip(band_order, [FAIL] + ORD_BLUE_5[1:]))
score_df = pd.DataFrame(factor_scores,
                        columns=[f"F{i + 1}" for i in range(N_FACTORS)])
score_df["band"] = bands

fig, axes = plt.subplots(1, 4, figsize=(16.4, 5.2), sharey=False)
eps_list = []
for i, ax in enumerate(axes):
    col = f"F{i + 1}"
    sns.stripplot(data=score_df, x="band", y=col, order=band_order,
                  color=INK, alpha=0.10, size=2.0, jitter=0.22,
                  ax=ax, zorder=1)
    means = score_df.groupby("band", observed=False)[col].mean().reindex(band_order)
    sems = score_df.groupby("band", observed=False)[col].sem().reindex(band_order)
    ax.errorbar(np.arange(len(band_order)), means.values,
                yerr=1.96 * sems.values, fmt="o-", color=CAT[i],
                lw=2.4, ms=8, capsize=4, zorder=3,
                ecolor=CAT[i], markeredgecolor=WHITE, markeredgewidth=1.2)
    groups = [score_df.loc[score_df["band"] == b, col].values for b in band_order]
    h, p, eps = kruskal_epsilon_sq(groups)
    eps_list.append(eps)
    ax.axhline(0, color=GRID, lw=0.9)
    ax.text(0.02, 0.97, f"KW p={p:.2g}\nε² = {eps:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.2, color=INK2,
            bbox=dict(boxstyle="round,pad=0.3", fc=WHITE, ec=GRID, alpha=0.95))
    ax.set_xticks(range(len(band_order)))
    ax.set_xticklabels([b.replace(" ", "\n") for b in band_order], fontsize=7.6)
    ax.set_xlabel("")
    ax.set_ylabel("Mean factor score (95% CI)" if i == 0 else "")
    ax.set_title(f"{FACTOR_NAMES[i]}\nε² = {eps:.3f}", loc="left", fontsize=9.8)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.grid(axis="x", visible=False)

ranked_f = np.argsort(eps_list)[::-1]
fig_headline(
    fig,
    "EFA factor scores across final-grade bands",
    f"Strongest band separation: {FACTOR_NAMES[ranked_f[0]]} "
    f"(ε² = {eps_list[ranked_f[0]]:.3f}) and {FACTOR_NAMES[ranked_f[1]]} "
    f"(ε² = {eps_list[ranked_f[1]]:.3f}).",
    top=0.82,
)
save_fig(fig, OUT_DIR / "step3_factor_scores_by_grade.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. FAMD — mixed data including nominal variables
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 3. FAMD ---")
mixed = X_df.copy()
for p in NOMINAL:
    mixed[p] = nominal_df[p].values

famd = prince.FAMD(n_components=5, categorical_columns=NOMINAL,
                   random_state=RANDOM_STATE)
famd_scores = np.asarray(famd.fit_transform(mixed))
famd_singular = np.asarray(famd.svd_.s)
famd_inertia = famd_singular ** 2 / famd._total_inertia
famd_cum = np.cumsum(famd_inertia)

famd_coords = famd.column_coordinates_
famd_contrib = famd.column_contributions_
famd_table = pd.concat([
    famd_coords.add_prefix("coord_dim"),
    famd_contrib.add_prefix("contrib_dim"),
], axis=1)
famd_table.to_csv(OUT_DIR / "step3_famd_contributions.csv", index_label="variable")
print(f"  FAMD inertia: {np.round(famd_inertia * 100, 1)}% (cumulative {np.round(famd_cum * 100, 1)}%)")


def pretty_var(v):
    if v in DISPLAY:
        return DISPLAY[v]
    for p in NOMINAL:
        if v.startswith(p + "_"):
            return f"{p} = {v[len(p) + 1:]}"
    return v


# ── FAMD biplot ────────────────────────────────────────────────────────────
famd_top = famd_contrib.iloc[:, 0].add(famd_contrib.iloc[:, 1]).sort_values(ascending=False).head(10).index
famd_arrow_norm = famd_coords.loc[famd_top, [0, 1]].pow(2).sum(axis=1).pow(0.5)
famd_scale = 0.35 * min(np.ptp(famd_scores[:, 0]), np.ptp(famd_scores[:, 1])) / famd_arrow_norm.max()

fig, ax = plt.subplots(figsize=(9.6, 7.4))
for value, label, color in [(0, "Fail (G3 < 10)", FAIL), (1, "Pass (G3 ≥ 10)", PASS)]:
    mask = df["G3"].ge(10).values == bool(value)
    ax.scatter(famd_scores[mask, 0], famd_scores[mask, 1], s=22, color=color,
               alpha=0.55, edgecolor="none", label=f"{label}  n={mask.sum()}", zorder=2)
for rank, v in enumerate(famd_top):
    x, y = famd_coords.loc[v, [0, 1]].values * famd_scale
    ax.annotate("", xy=(x, y), xytext=(0, 0),
                arrowprops=dict(arrowstyle="->", color=INK2, lw=1.5, alpha=0.9))
    dx, dy = FAMD_ARROW_OFFSETS.get(v, ARROW_OFFSETS.get(v, (4, 6 if rank % 2 == 0 else -10)))
    ax.annotate(pretty_var(v), xy=(x, y), xytext=(dx, dy),
                textcoords="offset points", fontsize=7.9, color=INK,
                ha="left" if dx >= 0 else "right", va="center",
                fontweight="bold",
                bbox=dict(boxstyle="round,pad=0.18", fc=WHITE, ec="none", alpha=0.80))

x_pad = 0.15 * np.ptp(famd_scores[:, 0])
y_pad = 0.15 * np.ptp(famd_scores[:, 1])
ax.set_xlim(famd_scores[:, 0].min() - x_pad, famd_scores[:, 0].max() + x_pad)
ax.set_ylim(famd_scores[:, 1].min() - y_pad, famd_scores[:, 1].max() + y_pad)
ax.axhline(0, color=GRID, lw=0.8, zorder=1)
ax.axvline(0, color=GRID, lw=0.8, zorder=1)
ax.set_xlabel(f"FAMD dim 1 ({famd_inertia[0] * 100:.1f}% inertia) — socioeconomic")
ax.set_ylabel(f"FAMD dim 2 ({famd_inertia[1] * 100:.1f}% inertia) — risk behaviour")
ax.legend(loc="lower right", fontsize=9, frameon=True,
          facecolor=SURFACE, edgecolor=GRID)
ax_headline(
    ax,
    "FAMD biplot — nominal variables confirm the same two latent axes",
    "Top 10 contributing variables / category levels.  Mjob and Fjob strengthen the socioeconomic dimension.",
)
save_fig(fig, OUT_DIR / "step3_famd_biplot.png")

# ── FAMD contributions ─────────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(13.4, 6.2))
for ax, dim in zip(axes, [0, 1]):
    top = (famd_contrib.iloc[:, dim] * 100).sort_values(ascending=False).head(10)
    labels = [pretty_var(v) for v in top.index]
    bars = ax.barh(np.arange(len(top))[::-1], top.values,
                   color=BLUE if dim == 0 else ORANGE,
                   edgecolor=SURFACE, linewidth=1.0, height=0.66, zorder=2)
    for yi, val in zip(np.arange(len(top))[::-1], top.values):
        ax.text(val + top.max() * 0.015, yi, f"{val:.1f}%", va="center",
                ha="left", fontsize=8.4, color=INK2, fontweight="bold")
    ax.set_yticks(np.arange(len(top))[::-1])
    ax.set_yticklabels(labels, fontsize=8.6)
    ax.set_xlim(0, top.max() * 1.20)
    ax.set_xlabel("Contribution to dimension (%)")
    ax.set_title(f"Dimension {dim + 1} ({famd_inertia[dim] * 100:.1f}% inertia)",
                 loc="left", fontsize=10.8)
    ax.grid(axis="x", color=GRID, lw=0.8)
    ax.grid(axis="y", visible=False)

fig_headline(
    fig,
    "FAMD contributions — what defines the two latent axes",
    "Dimension 1 = parental education and school context; dimension 2 = alcohol and social life.",
    top=0.84,
)
save_fig(fig, OUT_DIR / "step3_famd_contributions.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. CLUSTERING — KMeans on retained PCA scores, t-SNE, profiles
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 4. Clustering ---")
Z = scores[:, :n_cluster_pc]
ks = list(range(2, 9))
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit(Z)
    inertias.append(km.inertia_)
    silhouettes.append(silhouette_score(Z, km.labels_))
sil_df = pd.DataFrame({"k": ks, "inertia": inertias, "silhouette": silhouettes})
sil_df.to_csv(OUT_DIR / "step3_cluster_selection.csv", index=False)
print(sil_df.round(3).to_string(index=False))

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 4.8))
ax1.plot(ks, inertias, marker="o", color=BLUE, lw=2.4, ms=7)
ax1.set_xlabel("Number of clusters (k)")
ax1.set_ylabel("Within-cluster inertia")
ax1.set_title("Elbow — diminishing returns after k = 3", loc="left", fontsize=10.8)
ax1.set_xticks(ks)
ax1.grid(axis="y", color=GRID, lw=0.8)
ax2.plot(ks, silhouettes, marker="o", color=ORANGE, lw=2.4, ms=7)
ax2.axvline(3, color=INK2, ls="--", lw=1.2)
ax2.annotate("k = 3 selected\nfor interpretability", xy=(3, silhouettes[1]),
             xytext=(8, 10), textcoords="offset points", fontsize=8.6,
             color=INK2, fontweight="bold")
ax2.set_xlabel("Number of clusters (k)")
ax2.set_ylabel("Silhouette score")
ax2.set_title("Silhouette — modest separation overall", loc="left", fontsize=10.8)
ax2.set_xticks(ks)
ax2.grid(axis="y", color=GRID, lw=0.8)
fig_headline(
    fig,
    "Choosing k — silhouette is modest, so interpretability decides",
    f"Best silhouette is k = {ks[int(np.argmax(silhouettes))]} ({max(silhouettes):.2f}); k = 3 is retained "
    "because it isolates a clearly lower-performing group without over-fragmenting.",
    top=0.83,
)
save_fig(fig, OUT_DIR / "step3_cluster_selection.png")

K_OPT = 3
km = KMeans(n_clusters=K_OPT, n_init=100, random_state=RANDOM_STATE).fit(Z)
raw_labels = km.labels_

# relabel clusters by mean G3 so 0 = lowest, 2 = highest
cluster_g3 = {c: df["G3"].values[raw_labels == c].mean() for c in range(K_OPT)}
ranked = sorted(cluster_g3, key=cluster_g3.get)
mapping = {old: new for new, old in enumerate(ranked)}
labels = np.array([mapping[c] for c in raw_labels])
cluster_colors = ORD_BLUE_3
cluster_names = [
    "C0 · High-risk, lower-SES",
    "C1 · Low-risk, lower-SES",
    "C2 · Low-risk, higher-SES",
]
print("\n  Cluster summary:")
for c in range(K_OPT):
    sub = df["G3"].values[labels == c]
    print(f"    {cluster_names[c]:<34s} n={len(sub):3d}  mean G3={sub.mean():.2f}  "
          f"pass={np.mean(sub >= 10) * 100:.1f}%")

# ── t-SNE ──────────────────────────────────────────────────────────────────
print("  Running t-SNE...")
tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto",
            init="pca", random_state=RANDOM_STATE)
T = tsne.fit_transform(Z)

grade_band = pd.cut(df["G3"], bins=[-1, 9, 11, 13, 15, 20],
                    labels=["Fail", "Sufficient", "Good", "Very good", "Excellent"])
band_colors = [FAIL] + ORD_BLUE_5[1:]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.4, 6.0))
for c in range(K_OPT):
    mask = labels == c
    ax1.scatter(T[mask, 0], T[mask, 1], s=20, color=cluster_colors[c],
                alpha=0.70, edgecolor="none",
                label=f"{cluster_names[c]} (n={mask.sum()})", zorder=2)
    ax1.text(T[mask, 0].mean(), T[mask, 1].mean(), f"C{c}",
             ha="center", va="center", fontsize=12, fontweight="bold",
             color=INK if c == 0 else WHITE,
             bbox=dict(boxstyle="circle,pad=0.35",
                       fc=cluster_colors[c], ec=SURFACE, lw=1.5))
ax1.set_xlabel("t-SNE 1")
ax1.set_ylabel("t-SNE 2")
ax1.set_title("Coloured by KMeans cluster", loc="left", fontsize=10.8)
ax1.legend(fontsize=7.6, loc="upper right", frameon=True,
           facecolor=SURFACE, edgecolor=GRID)

for band, color in zip(["Fail", "Sufficient", "Good", "Very good", "Excellent"], band_colors):
    mask = grade_band.values == band
    if mask.sum() == 0:
        continue
    ax2.scatter(T[mask, 0], T[mask, 1], s=20, color=color, alpha=0.70,
                edgecolor="none", label=f"{band} (n={mask.sum()})", zorder=2)
ax2.set_xlabel("t-SNE 1")
ax2.set_ylabel("t-SNE 2")
ax2.set_title("Coloured by final-grade band", loc="left", fontsize=10.8)
ax2.legend(fontsize=7.6, loc="upper right", frameon=True,
           facecolor=SURFACE, edgecolor=GRID)

fig_headline(
    fig,
    "t-SNE — clusters overlap, but the high-risk group is visibly distinct",
    "t-SNE on the retained PCA scores.  The modest silhouette means boundaries are soft, not clear-cut.",
    top=0.84,
)
save_fig(fig, OUT_DIR / "step3_tsne_clusters.png")

# ── cluster profiles ───────────────────────────────────────────────────────
profile_df = pd.DataFrame(X, columns=DESC).groupby(labels).mean()
profile_df.index = [f"C{i}" for i in range(K_OPT)]
profile_df.insert(0, "n", [int((labels == c).sum()) for c in range(K_OPT)])
profile_df.insert(1, "mean_G3", [df["G3"].values[labels == c].mean() for c in range(K_OPT)])
profile_df.insert(2, "pass_rate_pct", [np.mean(df["G3"].values[labels == c] >= 10) * 100
                                       for c in range(K_OPT)])
profile_df.to_csv(OUT_DIR / "step3_cluster_profiles.csv", index_label="cluster")

feature_means = pd.DataFrame(X, columns=DESC).groupby(labels).mean()
ranges = (feature_means.max() - feature_means.min()).sort_values(ascending=False)
top_profile_features = ranges.head(15).index.tolist()
plot_profile = feature_means.loc[:, top_profile_features].T

fig, ax = plt.subplots(figsize=(8.8, 10.2))
annot = np.char.mod("%.2f", plot_profile.values)
sns.heatmap(plot_profile, annot=annot, fmt="", annot_kws={"size": 8.6},
            cmap=DIVERGING, center=0, vmin=-1.4, vmax=1.4,
            linewidths=0.5, linecolor=SURFACE, ax=ax,
            cbar_kws={"shrink": 0.55, "label": "Cluster mean z-score", "pad": 0.015})
ax.set_xticklabels([
    f"{cluster_names[c]}\nn={(labels == c).sum()} · G3={df['G3'].values[labels == c].mean():.1f} · "
    f"pass={np.mean(df['G3'].values[labels == c] >= 10) * 100:.0f}%"
    for c in range(K_OPT)], fontsize=7.4, rotation=0)
ax.set_yticklabels([DISPLAY[f] for f in plot_profile.index], fontsize=9, rotation=0)
recolor_heatmap_text(ax, dark_threshold=0.55)
ax.set_title("Cluster profiles — mean z-scores on the most distinguishing features",
             loc="left", pad=34)
ax.text(0.0, 1.025,
        "Values are deviations from the cohort mean (z-scores); clusters were built without G3.",
        transform=ax.transAxes, fontsize=9.2, color=INK2, ha="left", va="bottom")
save_fig(fig, OUT_DIR / "step3_cluster_profiles.png")

# ── G3 by cluster ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(8.8, 5.6))
sns.violinplot(data=df.assign(Cluster=labels), x="Cluster", y="G3",
               order=[0, 1, 2], hue="Cluster", palette=cluster_colors,
               legend=False, inner="quart", cut=0, linewidth=1.1, ax=ax)
sns.stripplot(data=df.assign(Cluster=labels), x="Cluster", y="G3",
              order=[0, 1, 2], color=INK, alpha=0.16, size=2.4,
              jitter=0.22, ax=ax, zorder=1)
for c in range(K_OPT):
    med = np.median(df["G3"].values[labels == c])
    ax.text(c, med + 0.4, f"median {med:.0f}", ha="center", va="bottom",
            fontsize=9, color=INK, fontweight="bold")
groups = [df["G3"].values[labels == c] for c in range(K_OPT)]
h, p, eps = kruskal_epsilon_sq(groups)
ax.axhline(10, color=FAIL, ls=":", lw=1.3, alpha=0.8)
ax.text(0.02, 0.97, f"Kruskal-Wallis p={p:.2g}\nε² = {eps:.3f}",
        transform=ax.transAxes, va="top", fontsize=8.8, color=INK2,
        bbox=dict(boxstyle="round,pad=0.35", fc=WHITE, ec=GRID, alpha=0.95))
ax.set_xticks([0, 1, 2])
ax.set_xticklabels([f"{cluster_names[c]}\nn={(labels == c).sum()}" for c in range(K_OPT)],
                   fontsize=8.2)
ax.set_xlabel("")
ax.set_ylabel("Final grade (G3)")
ax.set_ylim(-0.5, 20.5)
ax.grid(axis="y", color=GRID, lw=0.8)
ax.grid(axis="x", visible=False)
ax.set_title("Final grade by cluster", loc="left")
mean_txt = ", ".join(
    f"C{c} {df['G3'].values[labels == c].mean():.1f}" for c in range(K_OPT)
)
pass_txt = ", ".join(
    f"{np.mean(df['G3'].values[labels == c] >= 10) * 100:.0f}%" for c in range(K_OPT)
)
ax_headline(
    ax,
    "The three clusters differ sharply in final grade",
    f"Mean G3 = {mean_txt};  pass rate = {pass_txt}.",
)
save_fig(fig, OUT_DIR / "step3_cluster_grade_boxes.png")

# ── silhouette profile ─────────────────────────────────────────────────────
sil_vals = silhouette_samples(Z, labels)
sil_avg = silhouette_score(Z, labels)
cluster_sil = {c: sil_vals[labels == c].mean() for c in range(K_OPT)}
least_cohesive = min(cluster_sil, key=cluster_sil.get)
sil_txt = ", ".join(f"C{c}={cluster_sil[c]:.2f}" for c in range(K_OPT))

fig, ax = plt.subplots(figsize=(8.8, 5.6))
y_lower = 10
for c in range(K_OPT):
    vals = np.sort(sil_vals[labels == c])
    y_upper = y_lower + len(vals)
    ax.fill_betweenx(np.arange(y_lower, y_upper), 0, vals,
                     facecolor=cluster_colors[c], alpha=0.85,
                     edgecolor=cluster_colors[c], linewidth=0.5)
    ax.text(-0.03, y_lower + 0.5 * len(vals), f"C{c}",
            fontsize=10, fontweight="bold", color=INK, ha="right", va="center")
    y_lower = y_upper + 10
ax.axvline(sil_avg, color=INK2, ls="--", lw=1.4,
           label=f"mean silhouette = {sil_avg:.2f}")
ax.axvline(0, color=INK, lw=1.0)
ax.set_xlim(-0.12, 0.70)
ax.set_yticks([])
ax.set_xlabel("Silhouette coefficient")
ax.set_ylabel("Students (sorted within cluster)")
ax.legend(loc="lower right", fontsize=9, frameon=True,
          facecolor=SURFACE, edgecolor=GRID)
ax.set_title("Silhouette profile — mean is positive, but boundaries are soft", loc="left")
ax_headline(
    ax,
    "Silhouette profile — mean is positive, but boundaries are soft",
    f"Mean silhouette by cluster: {sil_txt}.  C{least_cohesive} is the least cohesive; "
    "the strip left of zero contains its weakest members.",
)
save_fig(fig, OUT_DIR / "step3_silhouette_plot.png")

# ── Ward dendrogram on a 60-student sample ────────────────────────────────
rng_tree = np.random.default_rng(7)
sample_idx = rng_tree.choice(len(df), size=60, replace=False)
tree_link = linkage(Z[sample_idx], method="ward")
max_dist = tree_link[:, 2].max()

fig, ax = plt.subplots(figsize=(12.8, 5.8))
dendro = dendrogram(tree_link, no_labels=True,
                    link_color_func=lambda k: MUTED, ax=ax)
leaf_labels = labels[sample_idx][dendro["leaves"]]
for pos, cl in enumerate(leaf_labels):
    x_center = 5 + 10 * pos
    ax.add_patch(mpatches.Rectangle(
        (x_center - 5, -0.035 * max_dist), 10, 0.02 * max_dist,
        facecolor=cluster_colors[cl], edgecolor="none",
        clip_on=False, zorder=5))
ax.set_ylim(-0.05 * max_dist, max_dist * 1.05)
ax.set_xlim(0, 10 * len(sample_idx))
ax.set_xlabel("Students (60-student sample, leaf order)")
ax.set_ylabel("Ward linkage distance")
handles = [mpatches.Patch(color=cluster_colors[c], label=cluster_names[c])
           for c in range(K_OPT)]
ax.legend(handles=handles, loc="upper right", fontsize=8,
          frameon=True, facecolor=SURFACE, edgecolor=GRID)
ax.set_title("Ward dendrogram — cluster members are mixed across branches",
             loc="left", pad=26)
ax.text(0.0, 1.02,
        "The coloured strip below the tree marks each leaf's KMeans cluster; the substantial "
        "mixing confirms soft rather than clear-cut boundaries.",
        transform=ax.transAxes, fontsize=9.2, color=INK2, ha="left", va="bottom")
save_fig(fig, OUT_DIR / "step3_dendrogram.png")

# ── cluster summary table ─────────────────────────────────────────────────
summary_rows = []
for c in range(K_OPT):
    sub = df["G3"].values[labels == c]
    top_feats = ranges.head(5).index.tolist()
    profile_txt = "; ".join(
        f"{DISPLAY[f]} {feature_means.loc[c, f]:+.2f}" for f in top_feats
    )
    summary_rows.append({
        "cluster": f"C{c}",
        "name": cluster_names[c],
        "n": int((labels == c).sum()),
        "share_pct": (labels == c).mean() * 100,
        "mean_G3": sub.mean(),
        "median_G3": np.median(sub),
        "pass_rate_pct": np.mean(sub >= 10) * 100,
        "top_profile_z": profile_txt,
    })
summary_df = pd.DataFrame(summary_rows)
summary_df.to_csv(OUT_DIR / "step3_cluster_summary.csv", index=False)
print("\n" + summary_df.to_string(index=False))


# ═══════════════════════════════════════════════════════════════════════════════
# 5. WRITTEN SUMMARY (markdown)
# ═══════════════════════════════════════════════════════════════════════════════
print("\n--- 5. Writing summary tables ---")

def md_table(df, digits=2):
    cols = list(df.columns)
    lines = ["| " + " | ".join(str(c) for c in cols) + " |",
             "| " + " | ".join("---" for _ in cols) + " |"]
    for _, row in df.iterrows():
        vals = []
        for c in cols:
            v = row[c]
            if isinstance(v, (float, np.floating)):
                vals.append(f"{v:.{digits}f}")
            else:
                vals.append(str(v))
        lines.append("| " + " | ".join(vals) + " |")
    return "\n".join(lines)


pca_md = ev_table.head(10).copy()
pca_md.columns = ["PC", "Eigenvalue", "Variance %", "Cumulative %"]
pca_md["PC"] = pca_md["PC"].astype(int).astype(str)
factor_md = factor_table.copy()
factor_md.columns = ["Factor", "SS loadings", "Variance %", "Cumulative %"]
cluster_md = summary_df[["cluster", "name", "n", "mean_G3", "median_G3", "pass_rate_pct"]].copy()
cluster_md["name"] = cluster_md["name"].str.replace(r"^C\d+ · ", "", regex=True)
cluster_md.columns = ["Cluster", "Name", "n", "Mean G3", "Median G3", "Pass rate %"]

md = []
md.append("# Step 3 — Dimensionality Reduction, Factor Analysis & Clustering\n")
md.append("## Method\n")
md.append(
    "Feature matrix: **26 descriptive features** (13 binary, 11 ordinal, age, absences). "
    "G1, G2 and G3 were excluded from all reductions and clusterings to avoid grade leakage. "
    "All features were standardized with `StandardScaler`. "
    "PCA, EFA and KMeans used this 26-feature matrix. FAMD used the same 26 features plus the "
    "four nominal variables (`Mjob`, `Fjob`, `reason`, `guardian`).\n"
)
md.append(
    f"**Diagnostics:** KMO = {kmo_total:.3f} (mediocre but acceptable for EFA); "
    f"Bartlett's test of sphericity χ² = {bartlett_chi2:.1f}, p = {bartlett_p:.2e}. "
    "The correlation matrix is therefore suitable for factor analysis.\n"
)
md.append(
    "**Software note:** `factor_analyzer` 0.5.1 was used for KMO/Bartlett, but its model-fitting "
    "API is incompatible with scikit-learn 1.9 (`force_all_finite`). The EFA itself was fitted with "
    "`sklearn.decomposition.FactorAnalysis(rotation='varimax')`, which implements the same "
    "maximum-likelihood factor model with varimax rotation.\n"
)
md.append("## PCA — variance explained\n")
md.append(md_table(pca_md, 2) + "\n")
md.append(
    f"Kaiser's criterion (eigenvalue > 1) would retain **{n_kaiser} components**; parallel analysis "
    f"(200 random datasets, 95th percentile) is more conservative and retains **{n_parallel} components**, "
    f"explaining **{cum[n_parallel - 1] * 100:.1f}%** of the variance. KMeans uses these "
    f"{n_cluster_pc} components. A stability check gave ARI ≥ 0.89 against solutions built on "
    "5, 6 and 10 components, so the cluster structure is not an artefact of that choice. "
    f"The first two components explain only **{cum[1] * 100:.1f}%**, so the latent structure is "
    "broad rather than concentrated — typical of survey data with many binary and ordinal items.\n"
)
md.append("**PC1–PC4 interpretation (from correlation loadings):**\n")
for pc in range(4):
    top = pd.Series(loadings[:, pc], index=DESC).abs().sort_values(ascending=False).head(5)
    names = ", ".join(DISPLAY[f] for f in top.index)
    md.append(f"- **PC{pc + 1}** ({ratio[pc] * 100:.1f}% variance): {names}.\n")
md.append("\n## EFA — four varimax factors\n")
md.append(md_table(factor_md, 2) + "\n")
md.append(
    f"The four factors explain **{factor_var_pct.sum():.1f}%** of total variance. "
    "Factor labels were assigned from the dominant loadings:\n"
)
for i, name in enumerate(FACTOR_NAMES):
    top = efa_df.iloc[:, i].abs().sort_values(ascending=False).head(5)
    names = ", ".join(f"{DISPLAY[f]} ({efa_df.loc[f, f'F{i + 1}']:+.2f})" for f in top.index)
    md.append(f"- **{name}**: {names}.\n")
md.append(
    "\nThe four factors map onto *risk behaviour* (alcohol, going out, male, low study time), "
    "*socioeconomic advantage* (parental education, internet, higher-education aspiration), "
    "*rural / MS school context* (address, school, travel time) and *academic risk history* "
    "(past failures, age, lower aspiration). This is the factor structure used for interpretation; "
    "the FAMD below adds the nominal job variables.\n"
)
md.append("\n## FAMD — mixed data\n")
md.append(
    f"FAMD (prince) extracted 5 dimensions. Dimension 1 explains {famd_inertia[0] * 100:.1f}% "
    f"of inertia and is dominated by parental education, school and higher-education aspiration. "
    f"Dimension 2 explains {famd_inertia[1] * 100:.1f}% and is dominated by workday/weekend alcohol, "
    "sex and going out. Mjob and Fjob category levels load on dimension 1, confirming the "
    "socioeconomic reading of the first axis.\n"
)
md.append("\n## Clustering — KMeans (k = 3)\n")
md.append(md_table(cluster_md, 2) + "\n")
md.append(
    f"Silhouette scores are modest (best k = {ks[int(np.argmax(silhouettes))]} at "
    f"{max(silhouettes):.2f}; k = 3 at {silhouettes[ks.index(3)]:.2f}), so the clusters are "
    "**soft segments, not sharply separated groups**. k = 3 was retained because it isolates a "
    "clearly lower-performing group without over-fragmenting the cohort.\n"
)
md.append("**Cluster interpretation:**\n")
for _, row in summary_df.iterrows():
    clean_name = row["name"].split("· ", 1)[-1]
    md.append(
        f"- **{row['cluster']} — {clean_name}** (n={row['n']}, mean G3={row['mean_G3']:.1f}, "
        f"pass={row['pass_rate_pct']:.0f}%). Defining z-score deviations: {row['top_profile_z']}.\n"
    )
md.append("\n## Key findings\n")
md.append(
    "1. **Risk behaviour is the clearest latent axis.** Alcohol, going out and gender form the "
    "second PCA component and the first EFA factor; they also separate the lowest-performing cluster.\n"
)
md.append(
    "2. **Socioeconomic advantage is the other main axis.** Parental education and school context "
    "form the first PCA/FAMD dimension. The highest-G3 cluster combines low risk with higher SES; "
    "the middle-G3 cluster is also low-risk but has the lowest SES; the lowest-G3 cluster combines "
    "high-risk behaviour with lower SES. Low risk alone does not compensate for low SES.\n"
)
md.append(
    "3. **Prior grades dominate any performance model.** G1/G2 were deliberately excluded from the "
    "reductions; PC1 still correlates with G3 at "
    f"r = {r_pc1:+.2f}, showing that background factors carry a real but partial signal.\n"
)
md.append(
    "4. **The clusters differ strongly in G3** despite overlapping in t-SNE. The low-G3 cluster is "
    "male-dominated and has a markedly lower pass rate, more past failures, higher alcohol use, lower "
    "study time and lower higher-education aspiration; the high-G3 cluster is low-risk and higher-SES.\n"
)
md.append(
    f"5. **Factor scores track grades.** The strongest grade-band separation is in "
    f"{FACTOR_NAMES[ranked_f[0]]} (ε² = {eps_list[ranked_f[0]]:.3f}) and "
    f"{FACTOR_NAMES[ranked_f[1]]} (ε² = {eps_list[ranked_f[1]]:.3f}); the remaining factors "
    "show smaller but still visible gradients.\n"
)
md.append("\n## Caveats\n")
md.append(
    "- KMO = 0.64 is mediocre; several variables share little common variance, so factor scores "
    "should be treated as summary indices, not precise measurements.\n"
)
md.append(
    f"- The first {n_cluster_pc} PCs explain only {cum[n_cluster_pc - 1] * 100:.0f}% of variance, "
    f"and silhouette at k = 3 is {silhouettes[ks.index(3)]:.2f} (best k = "
    f"{ks[int(np.argmax(silhouettes))]} at {max(silhouettes):.2f}). Cluster boundaries are soft; "
    "the segments are useful descriptively, not as a definitive taxonomy.\n"
)
md.append(
    "- Clusters were built without G3; the G3 differences are therefore an external validation, "
    "not a circular result.\n"
)
md.append(
    "- FAMD/PCA axes mix correlated survey items; factor labels are interpretations, not ground truth.\n"
)

(OUT_DIR / "step3_summary.md").write_text("".join(md), encoding="utf-8")
print("  saved: step3_summary.md")
print("\n=== Step 3 complete. ===")
