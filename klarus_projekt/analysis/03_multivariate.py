# -*- coding: utf-8 -*-
"""
Step 3 — Dimensionality reduction, factor analysis and clustering (6 figures)
============================================================================
Feature matrix: the 26 descriptive features (13 binary, 11 ordinal, age,
absences).  G1/G2/G3 are excluded so the latent structure is not dominated by
prior grades.

fig14  PCA scree + parallel analysis + cumulative variance
fig15  PCA biplot: pass/fail ellipses and the G3 gradient on the same axes
fig16  EFA varimax loadings (4 factors)
fig17  factor scores across final-grade bands
fig18  cluster profiles (z-score heatmap) + final grade by cluster
fig19  t-SNE coloured by cluster and by grade band

FAMD is fitted for the report's numbers but not plotted: it repeats the same
two axes that PCA already shows, so a figure would be redundant.
"""

from __future__ import annotations

import sys

import matplotlib.colors as mcolors
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from sklearn.cluster import KMeans
from sklearn.decomposition import FactorAnalysis, PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

from vmm import (BASELINE, BLUE, CAT, CYAN, DESC, DISPLAY, DIVERGING, FAIL,
                 GREEN, GRID, INK, INK2, MUTED, ORANGE, ORD_BLUE_5, PASS,
                 PINK, RANDOM_STATE, SEQ_BLUE, SEQ_CMAP, SURFACE, VIOLET,
                 WHITE, ax_headline, fig_headline, kruskal_epsilon_sq,
                 load_data, nominal_from_dummies, recolor_heatmap_text,
                 save_fig, write_json, NOMINAL, N_BOOT)

sys.stdout.reconfigure(encoding="utf-8")
df = load_data()
print(f"Loaded {len(df)} students")

X_df = df[DESC].astype(float)
X = StandardScaler().fit_transform(X_df)
print(f"Feature matrix: {X.shape[0]} x {X.shape[1]}")

ARROW_OFFSETS = {
    "Medu": (9, 12), "Fedu": (9, -14),
    "Walc": (-9, 14), "Dalc": (-9, -14),
    "sex": (-9, 10), "goout": (9, -10),
    "school": (-9, -14), "traveltime": (-9, 10),
    "higher": (9, 6), "failures": (9, -12),
    "internet": (9, 14), "address": (9, -6),
}


# ═══════════════════════════════════════════════════════════════════════════
# PCA + parallel analysis
# ═══════════════════════════════════════════════════════════════════════════
print("PCA")
pca = PCA().fit(X)
eig = pca.explained_variance_
ratio = pca.explained_variance_ratio_
cum = np.cumsum(ratio)
n_kaiser = int((eig > 1).sum())

rng_pa = np.random.default_rng(RANDOM_STATE)
pa_eigs = []
for _ in range(N_BOOT):
    random_matrix = StandardScaler().fit_transform(rng_pa.normal(size=X.shape))
    pa_eigs.append(PCA().fit(random_matrix).explained_variance_)
pa95 = np.percentile(pa_eigs, 95, axis=0)
n_parallel = int((eig > pa95).sum())
print(f"  Kaiser: {n_kaiser}; parallel analysis: {n_parallel} "
      f"({cum[n_parallel - 1] * 100:.1f}% variance)")


# ═══════════════════════════════════════════════════════════════════════════
# fig14 — scree + cumulative
# ═══════════════════════════════════════════════════════════════════════════
print("fig14 — scree plot")
n_show = min(15, len(eig))
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.6, 5.4))
colors = [BLUE if i < n_parallel else SEQ_BLUE[2] for i in range(n_show)]
ax1.bar(np.arange(1, n_show + 1), ratio[:n_show] * 100, color=colors,
        edgecolor=WHITE, linewidth=1.0, zorder=2)
ax1.plot(np.arange(1, n_show + 1), pa95[:n_show] / len(DESC) * 100,
         marker="s", color=INK2, ls="--", lw=1.5, ms=4,
         label="parallel analysis (95th pct)", zorder=4)
ax1.axvline(n_parallel + 0.5, color=FAIL, ls=":", lw=1.5, zorder=1)
ax1.axhline(100 / len(DESC), color=MUTED, ls=":", lw=1.1,
            label=f"equal share = {100 / len(DESC):.1f}%")
ax1.set_xticks(np.arange(1, n_show + 1))
ax1.set_xlabel("Principal component")
ax1.set_ylabel("Variance explained (%)")
ax1.set_title("Variance per component", loc="left", fontsize=11)
ax1.legend(fontsize=8.6, loc="upper right")
ax1.grid(axis="y", color=GRID, lw=0.9)

ax2.plot(np.arange(1, n_show + 1), cum[:n_show] * 100, marker="o",
         color=BLUE, lw=2.8, ms=6.5, zorder=3)
ax2.axhline(80, color=MUTED, ls="--", lw=1.2, label="80% target")
ax2.axvline(n_parallel, color=FAIL, ls=":", lw=1.6,
            label=f"{n_parallel} PCs retained")
ax2.scatter([n_parallel], [cum[n_parallel - 1] * 100], color=ORANGE, s=110,
            zorder=4, edgecolor=WHITE, linewidth=1.8)
ax2.annotate(f"{cum[n_parallel - 1] * 100:.1f}% at PC{n_parallel}",
             xy=(n_parallel, cum[n_parallel - 1] * 100), xytext=(8, 8),
             textcoords="offset points", fontsize=9.2, color=ORANGE,
             fontweight="bold")
ax2.set_xticks(np.arange(1, n_show + 1))
ax2.set_xlabel("Principal component")
ax2.set_ylabel("Cumulative variance (%)")
ax2.set_ylim(0, 85)
ax2.set_title("Cumulative variance", loc="left", fontsize=11)
ax2.legend(fontsize=8.6, loc="lower right")
ax2.grid(axis="y", color=GRID, lw=0.9)

fig_headline(fig, f"PCA scree — parallel analysis retains {n_parallel} components "
                  f"({cum[n_parallel - 1] * 100:.0f}% of variance)",
             f"Kaiser's eigenvalue > 1 would retain {n_kaiser}; parallel analysis against "
             f"{N_BOOT} random datasets is stricter. The structure is broad, not concentrated.",
             top=0.83)
save_fig(fig, "fig14_scree_plot.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig15 — PCA biplot (two panels)
# ═══════════════════════════════════════════════════════════════════════════
print("fig15 — PCA biplot")
scores = pca.transform(X)
coef = pca.components_[:2, :].T
arrow_norm = np.sqrt((coef ** 2).sum(axis=1))
# Four axis-defining arrows keep the biplot readable; the full loading set is
# in fig16.  Each points into a different quadrant.
ARROW_FEATURES = ["Walc", "Medu", "school", "higher"]
top_arrows = np.array([DESC.index(f) for f in ARROW_FEATURES])
arrow_scale = 0.50 * min(np.ptp(scores[:, 0]), np.ptp(scores[:, 1])) / arrow_norm[top_arrows].max()
LABEL_OFFSETS = {
    "Walc": (-14, 14), "Medu": (12, 14),
    "school": (-12, -20), "higher": (12, 4),
}

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15.0, 6.6))

for value, label, color in [(0, "Fail (G3 < 10)", FAIL), (1, "Pass (G3 ≥ 10)", PASS)]:
    mask = df["G3"].ge(10).values == bool(value)
    ax1.scatter(scores[mask, 0], scores[mask, 1], s=24, color=color,
                alpha=0.55, edgecolor="none", label=f"{label}  n={mask.sum()}", zorder=2)
    if mask.sum() > 2:
        cov = np.cov(scores[mask, :2].T)
        vals, vecs = np.linalg.eigh(cov)
        order_ell = vals.argsort()[::-1]
        vals, vecs = vals[order_ell], vecs[:, order_ell]
        angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
        ell_scale = np.sqrt(stats.chi2.ppf(0.95, 2))
        width, height = 2 * ell_scale * np.sqrt(vals)
        ax1.add_patch(mpatches.Ellipse(
            scores[mask, :2].mean(axis=0), width, height, angle=angle,
            facecolor="none", edgecolor=color, lw=2.4, ls="--", alpha=0.95, zorder=3))

for rank, i in enumerate(top_arrows):
    x, y = coef[i] * arrow_scale
    ax1.annotate("", xy=(x, y), xytext=(0, 0),
                 arrowprops=dict(arrowstyle="->", color=INK2, lw=1.9, alpha=0.95))
    dx, dy = LABEL_OFFSETS.get(DESC[i], (7, 7 if rank % 2 == 0 else -10))
    ax1.annotate(DISPLAY[DESC[i]], xy=(x, y), xytext=(dx, dy),
                 textcoords="offset points", fontsize=8.8, color=INK,
                 ha="left" if dx >= 0 else "right", va="center",
                 fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec="none", alpha=0.9))

x_pad = 0.15 * np.ptp(scores[:, 0])
y_pad = 0.15 * np.ptp(scores[:, 1])
for ax in (ax1, ax2):
    ax.axhline(0, color=GRID, lw=1.0, zorder=1)
    ax.axvline(0, color=GRID, lw=1.0, zorder=1)
    ax.set_xlim(scores[:, 0].min() - x_pad, scores[:, 0].max() + x_pad)
    ax.set_ylim(scores[:, 1].min() - y_pad, scores[:, 1].max() + y_pad)
    ax.set_xlabel(f"PC1 ({ratio[0] * 100:.1f}%) — SES / engagement")
    ax.set_ylabel(f"PC2 ({ratio[1] * 100:.1f}%) — risk behaviour")
    ax.grid(axis="y", color=GRID, lw=0.9)

ax1.legend(loc="lower right", fontsize=9, frameon=True,
           facecolor=SURFACE, edgecolor=GRID)
ax1.set_title("Coloured by outcome", loc="left", fontsize=11)

r_pc1 = stats.pearsonr(scores[:, 0], df["G3"]).statistic
r_pc2 = stats.pearsonr(scores[:, 1], df["G3"]).statistic
norm = mcolors.Normalize(vmin=0, vmax=20)
sc = ax2.scatter(scores[:, 0], scores[:, 1], c=df["G3"], cmap=SEQ_CMAP,
                 norm=norm, s=26, alpha=0.85, edgecolor="none", zorder=2)
cb = fig.colorbar(sc, ax=ax2, shrink=0.86, pad=0.015)
cb.set_label("Final grade (G3)", color=INK2)
ax2.set_title(f"Coloured by G3   (r with PC1 = {r_pc1:+.2f}, PC2 = {r_pc2:+.2f})",
              loc="left", fontsize=11)

fig_headline(fig, "PCA biplot — advantage/engagement and risk behaviour are the two axes",
             "Arrows: four axis-defining loadings (alcohol, mother's education, school, aspiration); "
             "all 26 loadings are in fig16. Left: pass/fail ellipses. Right: same scores coloured by G3.",
             top=0.84)
save_fig(fig, "fig15_pca_biplot.png")


# ═══════════════════════════════════════════════════════════════════════════
# EFA
# ═══════════════════════════════════════════════════════════════════════════
print("EFA")
try:
    from factor_analyzer.factor_analyzer import (calculate_bartlett_sphericity,
                                                 calculate_kmo)
    kmo_per_var, kmo_total = calculate_kmo(pd.DataFrame(X, columns=DESC))
    bartlett_chi2, bartlett_p = calculate_bartlett_sphericity(pd.DataFrame(X, columns=DESC))
except Exception as exc:                       # pragma: no cover
    print(f"  factor_analyzer unavailable ({exc}); skipping KMO/Bartlett")
    kmo_total, bartlett_chi2, bartlett_p = np.nan, np.nan, np.nan

N_FACTORS = 4
fa = FactorAnalysis(n_components=N_FACTORS, rotation="varimax",
                    random_state=RANDOM_STATE, max_iter=3000)
fa.fit(X)
efa_load = fa.components_.T
communalities = (efa_load ** 2).sum(axis=1)
factor_var = (efa_load ** 2).sum(axis=0)
factor_var_pct = factor_var / len(DESC) * 100
factor_cum_pct = np.cumsum(factor_var_pct)

FACTOR_NAMES = ["F1 · Risk behaviour", "F2 · Socioeconomic advantage",
                "F3 · Rural / MS school context", "F4 · Academic risk history"]
FACTOR_SHORT = ["Risk\nbehaviour", "Socioeconomic\nadvantage",
                "Rural / MS\nschool", "Academic\nrisk history"]

efa_df = pd.DataFrame(efa_load, index=DESC,
                      columns=[f"F{i + 1}" for i in range(N_FACTORS)])
efa_df["communality"] = communalities

dominant = efa_df.iloc[:, :N_FACTORS].abs().idxmax(axis=1)
max_load = efa_df.iloc[:, :N_FACTORS].abs().max(axis=1)
order_efa = sorted(DESC, key=lambda f: (int(dominant[f][1:]), -max_load[f]))
plot_efa = efa_df.loc[order_efa, [f"F{i + 1}" for i in range(N_FACTORS)]]


# ═══════════════════════════════════════════════════════════════════════════
# fig16 — EFA loadings
# ═══════════════════════════════════════════════════════════════════════════
print("fig16 — factor loadings")
fig, ax = plt.subplots(figsize=(9.2, 11.8))
annot = np.array([[f"{v:.2f}" for v in row] for row in plot_efa.values])
sns.heatmap(plot_efa, annot=annot, fmt="", annot_kws={"size": 8.0},
            cmap=DIVERGING, center=0, vmin=-0.9, vmax=0.9,
            linewidths=0.6, linecolor=WHITE, ax=ax,
            cbar_kws={"shrink": 0.54, "label": "Varimax loading", "pad": 0.012})
ax.set_xticklabels([f"F{i + 1}\n{FACTOR_SHORT[i]}\n({factor_var_pct[i]:.1f}% var)"
                    for i in range(N_FACTORS)], fontsize=8.4, rotation=0)
ax.set_yticklabels([DISPLAY[f] for f in plot_efa.index], fontsize=9.0, rotation=0)
recolor_heatmap_text(ax, dark_threshold=0.45)
ax.set_title("EFA varimax loadings — four interpretable factors", loc="left", pad=42)
ax.text(0.0, 1.025,
        f"KMO = {kmo_total:.2f}; Bartlett p < .001. The four factors explain "
        f"{factor_var_pct.sum():.1f}% of total variance.",
        transform=ax.transAxes, fontsize=9.4, color=INK2, ha="left", va="bottom")
save_fig(fig, "fig16_factor_loadings.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig17 — factor scores by grade band
# ═══════════════════════════════════════════════════════════════════════════
print("fig17 — factor scores by grade")
factor_scores = fa.transform(X)
band_order = ["Fail", "Sufficient", "Good", "Very good", "Excellent"]
bands = pd.cut(df["G3"], bins=[-1, 9, 11, 13, 15, 20], labels=band_order)
score_df = pd.DataFrame(factor_scores,
                        columns=[f"F{i + 1}" for i in range(N_FACTORS)])
score_df["band"] = bands

fig, axes = plt.subplots(1, 4, figsize=(17.0, 5.4))
eps_list = []
for i, ax in enumerate(axes):
    col = f"F{i + 1}"
    sns.stripplot(data=score_df, x="band", y=col, order=band_order,
                  color=INK, alpha=0.10, size=2.1, jitter=0.22, ax=ax, zorder=1)
    means = score_df.groupby("band", observed=False)[col].mean().reindex(band_order)
    sems = score_df.groupby("band", observed=False)[col].sem().reindex(band_order)
    ax.errorbar(np.arange(len(band_order)), means.values,
                yerr=1.96 * sems.values, fmt="o-", color=CAT[i], lw=2.6, ms=9,
                capsize=4, zorder=3, ecolor=CAT[i],
                markeredgecolor=WHITE, markeredgewidth=1.5)
    groups = [score_df.loc[score_df["band"] == b, col].values for b in band_order]
    h, p, eps = kruskal_epsilon_sq(groups)
    eps_list.append(eps)
    ax.axhline(0, color=BASELINE, lw=1.0)
    ax.text(0.02, 0.97, f"KW p={p:.2g}\nε² = {eps:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.3, color=INK2,
            bbox=dict(boxstyle="round,pad=0.32", fc=WHITE, ec=GRID, lw=1.0))
    ax.set_xticks(range(len(band_order)))
    ax.set_xticklabels([b.replace(" ", "\n") for b in band_order], fontsize=7.8)
    ax.set_xlabel("")
    ax.set_ylabel("Mean factor score (95% CI)" if i == 0 else "")
    ax.set_title(FACTOR_NAMES[i].replace(" · ", "\n"), loc="left", fontsize=9.6)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.grid(axis="x", visible=False)

ranked_f = np.argsort(eps_list)[::-1]
fig_headline(fig, "Factor scores track the final grade, but the effect sizes are small",
             f"Strongest band separation: {FACTOR_NAMES[ranked_f[0]]} "
             f"(ε² = {eps_list[ranked_f[0]]:.3f}) and {FACTOR_NAMES[ranked_f[1]]} "
             f"(ε² = {eps_list[ranked_f[1]]:.3f}).", top=0.80)
save_fig(fig, "fig17_factor_scores_by_grade.png")


# ═══════════════════════════════════════════════════════════════════════════
# Clustering
# ═══════════════════════════════════════════════════════════════════════════
print("Clustering")
Z = scores[:, :n_parallel]
ks = list(range(2, 9))
inertias, silhouettes = [], []
for k in ks:
    km = KMeans(n_clusters=k, n_init=50, random_state=RANDOM_STATE).fit(Z)
    inertias.append(float(km.inertia_))
    silhouettes.append(float(silhouette_score(Z, km.labels_)))

K_OPT = 3
km = KMeans(n_clusters=K_OPT, n_init=100, random_state=RANDOM_STATE).fit(Z)
raw_labels = km.labels_
cluster_g3 = {c: df["G3"].values[raw_labels == c].mean() for c in range(K_OPT)}
ranked = sorted(cluster_g3, key=cluster_g3.get)
mapping = {old: new for new, old in enumerate(ranked)}
labels = np.array([mapping[c] for c in raw_labels])

CLUSTER_COLORS = [CAT[0], CAT[1], CAT[2]]
CLUSTER_NAMES = ["C0 · High-risk, lower-SES",
                 "C1 · Low-risk, lower-SES",
                 "C2 · Low-risk, higher-SES"]
for c in range(K_OPT):
    sub = df["G3"].values[labels == c]
    print(f"  {CLUSTER_NAMES[c]:<32s} n={len(sub):3d}  mean G3={sub.mean():.2f}  "
          f"pass={np.mean(sub >= 10) * 100:.1f}%")

profile = pd.DataFrame(X, columns=DESC).groupby(labels).mean()
ranges = (profile.max() - profile.min()).sort_values(ascending=False)
top_profile_features = ranges.head(15).index.tolist()
plot_profile = profile.loc[:, top_profile_features].T


# ═══════════════════════════════════════════════════════════════════════════
# fig18 — cluster profiles + grade by cluster
# ═══════════════════════════════════════════════════════════════════════════
print("fig18 — cluster profiles")
fig = plt.figure(figsize=(15.0, 8.8))
gs = fig.add_gridspec(1, 2, width_ratios=[1.45, 1.0], wspace=0.28,
                      left=0.07, right=0.98, top=0.80, bottom=0.13)
ax1 = fig.add_subplot(gs[0, 0])
ax2 = fig.add_subplot(gs[0, 1])

annot = np.array([[f"{v:.2f}" for v in row] for row in plot_profile.values])
sns.heatmap(plot_profile, annot=annot, fmt="", annot_kws={"size": 8.4},
            cmap=DIVERGING, center=0, vmin=-1.4, vmax=1.4,
            linewidths=0.6, linecolor=WHITE, ax=ax1,
            cbar_kws={"shrink": 0.55, "label": "Cluster mean z-score", "pad": 0.012})
ax1.set_xticklabels([
    f"{CLUSTER_NAMES[c].split(' · ')[0]}\n{CLUSTER_NAMES[c].split(' · ')[1]}\n"
    f"n={(labels == c).sum()} · G3={df['G3'].values[labels == c].mean():.1f} · "
    f"pass={np.mean(df['G3'].values[labels == c] >= 10) * 100:.0f}%"
    for c in range(K_OPT)], fontsize=7.5, rotation=0)
ax1.set_yticklabels([DISPLAY[f] for f in plot_profile.index], fontsize=9.0, rotation=0)
recolor_heatmap_text(ax1, dark_threshold=0.55)
ax1.set_title("Cluster profiles — mean z-scores on the 15 most distinguishing features",
              loc="left", fontsize=10.8, pad=12)

cluster_df = df.assign(Cluster=labels)
sns.violinplot(data=cluster_df, x="Cluster", y="G3", order=[0, 1, 2],
               hue="Cluster", palette=CLUSTER_COLORS, legend=False,
               inner="quart", cut=0, linewidth=1.2, density_norm="width",
               saturation=1.0, dodge=False, ax=ax2)
sns.stripplot(data=cluster_df, x="Cluster", y="G3", order=[0, 1, 2],
              color=INK, alpha=0.15, size=2.4, jitter=0.22, ax=ax2, zorder=1)
for c in range(K_OPT):
    med = np.median(df["G3"].values[labels == c])
    ax2.text(c, med + 0.5, f"median {med:.0f}", ha="center", va="bottom",
             fontsize=9, color=INK, fontweight="bold")
groups = [df["G3"].values[labels == c] for c in range(K_OPT)]
h, p, eps = kruskal_epsilon_sq(groups)
ax2.axhline(10, color=FAIL, ls=":", lw=1.3, alpha=0.85)
ax2.text(0.02, 0.97, f"Kruskal–Wallis p={p:.2g}\nε² = {eps:.3f}",
         transform=ax2.transAxes, va="top", fontsize=8.8, color=INK2,
         bbox=dict(boxstyle="round,pad=0.34", fc=WHITE, ec=GRID, lw=1.0))
ax2.set_xticks([0, 1, 2])
ax2.set_xticklabels([CLUSTER_NAMES[c].replace(" · ", "\n") for c in range(K_OPT)],
                    fontsize=8.0)
ax2.set_xlabel("")
ax2.set_ylabel("Final grade (G3)")
ax2.set_ylim(-0.5, 20.5)
ax2.grid(axis="y", color=GRID, lw=0.9)
ax2.grid(axis="x", visible=False)
ax2.set_title("Final grade by cluster", loc="left", fontsize=10.8, pad=12)

mean_txt = ", ".join(f"C{c} {df['G3'].values[labels == c].mean():.1f}" for c in range(K_OPT))
pass_txt = ", ".join(f"{np.mean(df['G3'].values[labels == c] >= 10) * 100:.0f}%"
                     for c in range(K_OPT))
fig_headline(fig, "Three soft student segments differ sharply in final grade",
             f"Mean G3 = {mean_txt}; pass rate = {pass_txt}. Clusters were built without G3, "
             "so the grade difference is external validation. The heatmap shows z-score deviations "
             "from the cohort mean.", top=0.87)
save_fig(fig, "fig18_cluster_profiles.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig19 — t-SNE
# ═══════════════════════════════════════════════════════════════════════════
print("fig19 — t-SNE")
tsne = TSNE(n_components=2, perplexity=30, learning_rate="auto",
            init="pca", random_state=RANDOM_STATE)
T = tsne.fit_transform(Z)
grade_band = pd.cut(df["G3"], bins=[-1, 9, 11, 13, 15, 20], labels=band_order)
band_colors = [FAIL] + ORD_BLUE_5[1:]

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14.0, 6.2))
for c in range(K_OPT):
    mask = labels == c
    ax1.scatter(T[mask, 0], T[mask, 1], s=22, color=CLUSTER_COLORS[c],
                alpha=0.72, edgecolor="none", label=f"{CLUSTER_NAMES[c]} (n={mask.sum()})",
                zorder=2)
    ax1.text(T[mask, 0].mean(), T[mask, 1].mean(), f"C{c}", ha="center",
             va="center", fontsize=12, fontweight="bold", color=WHITE,
             bbox=dict(boxstyle="circle,pad=0.38", fc=CLUSTER_COLORS[c],
                       ec=WHITE, lw=1.8))
ax1.set_xlabel("t-SNE 1")
ax1.set_ylabel("t-SNE 2")
ax1.set_title("Coloured by KMeans cluster", loc="left", fontsize=11)
ax1.legend(fontsize=7.6, loc="upper right", frameon=True,
           facecolor=SURFACE, edgecolor=GRID)

for band, color in zip(band_order, band_colors):
    mask = grade_band.values == band
    if mask.sum() == 0:
        continue
    ax2.scatter(T[mask, 0], T[mask, 1], s=22, color=color, alpha=0.72,
                edgecolor="none", label=f"{band} (n={mask.sum()})", zorder=2)
ax2.set_xlabel("t-SNE 1")
ax2.set_ylabel("t-SNE 2")
ax2.set_title("Coloured by final-grade band", loc="left", fontsize=11)
ax2.legend(fontsize=7.6, loc="upper right", frameon=True,
           facecolor=SURFACE, edgecolor=GRID)

fig_headline(fig, "t-SNE — clusters overlap, so the boundaries are soft",
             f"t-SNE on the {n_parallel} retained PCA scores. The modest silhouette "
             f"(k = 3: {silhouettes[ks.index(3)]:.2f}) means the segments are descriptive, "
             "not clear-cut groups.", top=0.83)
save_fig(fig, "fig19_tsne_clusters.png")


# ═══════════════════════════════════════════════════════════════════════════
# FAMD (numbers only, no figure)
# ═══════════════════════════════════════════════════════════════════════════
print("FAMD (numbers only)")
famd_info = {}
try:
    import prince
    nominal_df = pd.DataFrame({p: nominal_from_dummies(df, p) for p in NOMINAL})
    mixed = X_df.copy()
    for p in NOMINAL:
        mixed[p] = nominal_df[p].values
    famd = prince.FAMD(n_components=5, categorical_columns=NOMINAL,
                       random_state=RANDOM_STATE)
    famd_scores = np.asarray(famd.fit_transform(mixed))
    famd_singular = np.asarray(famd.svd_.s)
    famd_inertia = famd_singular ** 2 / famd._total_inertia
    famd_contrib = famd.column_contributions_
    famd_info = {
        "inertia_pct": [round(float(v * 100), 2) for v in famd_inertia],
        "top_dim1": [{"variable": str(k), "contrib_pct": round(float(v * 100), 1)}
                     for k, v in famd_contrib.iloc[:, 0].sort_values(ascending=False)
                     .head(6).items()],
        "top_dim2": [{"variable": str(k), "contrib_pct": round(float(v * 100), 1)}
                     for k, v in famd_contrib.iloc[:, 1].sort_values(ascending=False)
                     .head(6).items()],
    }
except Exception as exc:                       # pragma: no cover
    print(f"  FAMD failed: {exc}")

# ═══════════════════════════════════════════════════════════════════════════
# saved numbers
# ═══════════════════════════════════════════════════════════════════════════
ev_table = [{"PC": i + 1, "eigenvalue": round(float(eig[i]), 3),
             "variance_pct": round(float(ratio[i] * 100), 2),
             "cumulative_pct": round(float(cum[i] * 100), 2)}
            for i in range(10)]

factor_top = {}
for i in range(N_FACTORS):
    top = efa_df.iloc[:, i].abs().sort_values(ascending=False).head(5)
    factor_top[f"F{i + 1}"] = [
        {"feature": str(f), "loading": round(float(efa_df.loc[f, f"F{i + 1}"]), 2)}
        for f in top.index
    ]

cluster_summary = []
for c in range(K_OPT):
    sub = df["G3"].values[labels == c]
    top_feats = ranges.head(5).index.tolist()
    cluster_summary.append({
        "cluster": f"C{c}",
        "name": CLUSTER_NAMES[c].split(" · ")[1],
        "n": int((labels == c).sum()),
        "mean_G3": round(float(sub.mean()), 2),
        "median_G3": float(np.median(sub)),
        "pass_pct": round(float(np.mean(sub >= 10) * 100), 1),
        "top_profile_z": {DISPLAY[f]: round(float(profile.loc[c, f]), 2)
                          for f in top_feats},
    })

results = {
    "pca": {
        "n_kaiser": n_kaiser, "n_parallel": n_parallel,
        "variance_at_n": round(float(cum[n_parallel - 1] * 100), 1),
        "table": ev_table,
        "r_pc1_g3": round(float(r_pc1), 3),
        "r_pc2_g3": round(float(r_pc2), 3),
        "top_loadings": {
            f"PC{i + 1}": [DISPLAY[f] for f in
                           pd.Series(pca.components_[i] * np.sqrt(eig[i]), index=DESC)
                           .abs().sort_values(ascending=False).head(5).index]
            for i in range(4)
        },
    },
    "efa": {
        "kmo": round(float(kmo_total), 3),
        "bartlett_chi2": round(float(bartlett_chi2), 1),
        "bartlett_p": float(bartlett_p),
        "variance_pct": [round(float(v), 2) for v in factor_var_pct],
        "cumulative_pct": [round(float(v), 2) for v in factor_cum_pct],
        "total_variance_pct": round(float(factor_var_pct.sum()), 1),
        "top_loadings": factor_top,
        "epsilon_by_band": {FACTOR_NAMES[i]: round(float(eps_list[i]), 3)
                            for i in range(N_FACTORS)},
    },
    "clusters": {
        "k": K_OPT,
        "silhouette": {str(k): round(s, 3) for k, s in zip(ks, silhouettes)},
        "best_k": int(ks[int(np.argmax(silhouettes))]),
        "best_silhouette": round(float(max(silhouettes)), 3),
        "epsilon_g3": round(float(eps), 3),
        "summary": cluster_summary,
    },
    "famd": famd_info,
}
write_json("results_step3.json", results)
print("Step 3 complete.")
