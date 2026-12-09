# -*- coding: utf-8 -*-
"""
Step 2 (REVISED): Bivariate Analysis — insight-led, vibrant plots
=================================================================
Replaces the per-variable box-plot wall with a smaller set of figures that each
answer a question.  New views added: ranked association with G3, pass-rate gaps
for every binary flag, and a Cramér's-V categorical structure map.

Outputs
-------
step2_correlation_heatmap_pearson.png   clustered Pearson matrix
step2_correlation_heatmap_spearman.png  clustered Spearman matrix (same order)
step2_g3_association_ranking.png        ranked rho with G3 (G1/G2 excluded)
step2_grade_progression.png             G1/G2 → G3 hexbin + regression
step2_absences_G3.png                   binned means + violin by absence band
step2_failures_G3.png                   violin + Kruskal-Wallis effect size
step2_studytime_G3.png                  violin + Kruskal-Wallis effect size
step2_alcohol_G3.png                    Dalc / Walc violins
step2_parental_education_G3.png         Medu / Fedu violins
step2_binary_passrate_gaps.png          dumbbell chart for all 13 binary flags
step2_parent_job_G3_absences.png        2×2: Mjob/Fjob vs grade and absences
step2_lifestyle_G3.png                  goout / famrel / freetime / health
step2_grade_trajectory.png              median G1→G2→G3 by group
step2_higher_aspiration_G3.png          strongest binary predictor in detail
step2_pairplot_core_predictors.png      G1/G2/G3 + failures/studytime/absences
step2_categorical_association_heatmap.png  Cramér's V structure
"""

import os
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from viz_style import (
    AQUA, BLUE, DIVERGING, FAIL, GRID, INK, INK2, MAGENTA, MUTED, ORANGE,
    ORD_BLUE_4, ORD_BLUE_5, PASS, SEQ_CMAP, SURFACE, WHITE,
    ax_headline, fig_headline, kruskal_epsilon_sq, p_stars,
    recolor_heatmap_text, save_fig, wilson_ci,
)

sys.stdout.reconfigure(encoding="utf-8")

# ─── config ──────────────────────────────────────────────────────────────────
DATA_FILE = Path(__file__).resolve().parent / "student_cleaned.csv"
OUT_DIR = Path(__file__).resolve().parent

# ─── delete previous step2 images ────────────────────────────────────────────
old = sorted(f for f in os.listdir(OUT_DIR)
             if f.startswith("step2_") and f.endswith(".png"))
for f in old:
    os.remove(OUT_DIR / f)
print(f"Removed {len(old)} previous step2 PNGs\n")

# ─── load data ───────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
df["Pass"] = (df["G3"] >= 10).astype(int)
OHE_PREFIXES = ("Mjob_", "Fjob_", "reason_", "guardian_")
OHE_COLS = [c for c in df.columns if c.startswith(OHE_PREFIXES)]
NUM_CORE = [c for c in df.columns if c not in OHE_COLS + ["Pass"]]
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n")

PASS_RATE = df["Pass"].mean() * 100


def nominal_from_dummies(prefix):
    cols = [c for c in df.columns if c.startswith(prefix + "_")]
    return (df[cols].idxmax(axis=1)
            .str.replace(prefix + "_", "", regex=False))


mjob = nominal_from_dummies("Mjob")
fjob = nominal_from_dummies("Fjob")

BINARY_FEATURES = {
    "sex": ("Female", "Male"),
    "school": ("GP", "MS"),
    "address": ("Rural", "Urban"),
    "famsize": ("≤ 3", "> 3"),
    "Pstatus": ("Apart", "Together"),
    "schoolsup": ("No", "Yes"),
    "famsup": ("No", "Yes"),
    "paid": ("No", "Yes"),
    "activities": ("No", "Yes"),
    "nursery": ("No", "Yes"),
    "higher": ("No", "Yes"),
    "internet": ("No", "Yes"),
    "romantic": ("No", "Yes"),
}


# ─── shared helpers ──────────────────────────────────────────────────────────
def clustered_order(corr):
    """Seriate the matrix so strongly related features sit side by side."""
    dist = 1 - corr.abs().values
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2
    link = linkage(squareform(dist, checks=False), method="average")
    return list(corr.index[leaves_list(link)])


def violin_by_level(ax, col, ycol, order, palette, labels,
                    nominal_single=None, ylabel="Final grade (G3)",
                    threshold=10, ylim=None):
    """Violin + strip + median labels + Kruskal-Wallis annotation."""
    if nominal_single:
        sns.violinplot(data=df, x=col, y=ycol, order=order, color=nominal_single,
                       inner="quart", cut=0, linewidth=1.0, ax=ax)
    else:
        sns.violinplot(data=df, x=col, y=ycol, order=order, hue=col,
                       palette=palette, inner="quart", cut=0, linewidth=1.0,
                       legend=False, ax=ax)
    sns.stripplot(data=df, x=col, y=ycol, order=order, color=INK,
                  alpha=0.17, size=2.4, jitter=0.22, ax=ax, zorder=1)

    medians = df.groupby(col)[ycol].median().reindex(order)
    for i, value in enumerate(medians.values):
        if pd.notna(value):
            ax.text(i, value + (0.35 if ycol == "G3" else 0.45),
                    f"{value:g}", ha="center", va="bottom",
                    fontsize=8.5, color=INK, fontweight="bold")

    groups = [df[df[col] == v][ycol].dropna().values for v in order]
    h, p, eps = kruskal_epsilon_sq(groups)
    ax.text(0.02, 0.97,
            f"Kruskal-Wallis p={p:.2g} {p_stars(p)}\nε² = {eps:.3f}",
            transform=ax.transAxes, va="top", fontsize=8.4, color=INK2,
            bbox=dict(boxstyle="round,pad=0.35", fc=WHITE, ec=GRID, alpha=0.95))

    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(labels, fontsize=9)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    if threshold is not None:
        ax.axhline(threshold, color=FAIL, ls=":", lw=1.2, alpha=0.75)
    if ylim:
        ax.set_ylim(*ylim)
    elif ycol == "G3":
        ax.set_ylim(-0.5, 20.5)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.grid(axis="x", visible=False)
    return p, eps


# ═══════════════════════════════════════════════════════════════════════════════
# 1–2. CORRELATION HEATMAPS (clustered, same order)
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 1–2. Correlation heatmaps ---")
pearson = df[NUM_CORE].corr(method="pearson")
spearman = df[NUM_CORE].corr(method="spearman")

order = clustered_order(pearson)
order = [c for c in order if c != "G3"] + ["G3"]     # keep target last
p_mat = pearson.loc[order, order]
s_mat = spearman.loc[order, order]
mask = np.triu(np.ones_like(p_mat, dtype=bool), k=1)
n_var = len(order)


def draw_heatmap(matrix, cbar_label, title, subtitle, fname):
    fig, ax = plt.subplots(figsize=(15.5, 12.8))
    sns.heatmap(
        matrix, mask=mask, annot=True, fmt=".2f",
        annot_kws={"size": 6.4},
        cmap=DIVERGING, center=0, vmin=-1, vmax=1,
        linewidths=0.45, linecolor=SURFACE,
        square=True, ax=ax,
        cbar_kws={"shrink": 0.58, "label": cbar_label, "pad": 0.015},
    )
    ax.tick_params(axis="x", rotation=45, labelsize=8.4)
    ax.tick_params(axis="y", rotation=0, labelsize=8.4)
    # highlight the G3 row (last position) — reliable data-coordinate lines
    ax.axhspan(n_var - 1, n_var, color=INK, alpha=0.06, zorder=0)
    ax.axhline(n_var - 1, color=INK, lw=1.8, zorder=4)
    # bold G3 tick labels
    for label in ax.get_xticklabels() + ax.get_yticklabels():
        if label.get_text() == "G3":
            label.set_fontweight("bold")
            label.set_color(INK)
    recolor_heatmap_text(ax, dark_threshold=0.42)
    ax.set_title(title, loc="left", pad=40)
    ax.text(0.0, 1.035, subtitle, transform=ax.transAxes,
            fontsize=9.5, color=INK2, ha="left", va="bottom")
    save_fig(fig, OUT_DIR / fname)


pearson_sub = (
    f"G1–G2 = {pearson.loc['G1','G2']:.2f}, G2–G3 = {pearson.loc['G2','G3']:.2f}; "
    f"Medu–Fedu = {pearson.loc['Medu','Fedu']:.2f}, Dalc–Walc = {pearson.loc['Dalc','Walc']:.2f}. "
    "Features are seriated so related blocks sit together."
)
draw_heatmap(p_mat, "Pearson r",
             "Pearson correlation matrix (clustered)",
             pearson_sub, "step2_correlation_heatmap_pearson.png")

spearman_sub = (
    f"G1–G2 = {spearman.loc['G1','G2']:.2f}, G2–G3 = {spearman.loc['G2','G3']:.2f}. "
    "Rank-based, so it is less distorted by the heavy tails in absences, failures and Dalc."
)
draw_heatmap(s_mat, "Spearman ρ",
             "Spearman correlation matrix (same ordering)",
             spearman_sub, "step2_correlation_heatmap_spearman.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. RANKED ASSOCIATION WITH G3
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 3. Ranked association with G3 ---")
rank_features = [c for c in NUM_CORE if c not in ("G1", "G2", "G3")]
rows = []
for col in rank_features:
    rho, pval = stats.spearmanr(df[col], df["G3"])
    rows.append((col, rho, pval))
assoc = pd.DataFrame(rows, columns=["feature", "rho", "p"]).sort_values("rho")

fig, ax = plt.subplots(figsize=(9.8, 10.5))
colors = [BLUE if v >= 0 else FAIL for v in assoc["rho"]]
y = np.arange(len(assoc))
bars = ax.barh(y, assoc["rho"], color=colors, edgecolor=SURFACE,
               linewidth=0.8, height=0.68, zorder=2)
for yi, (value, pval) in zip(y, zip(assoc["rho"], assoc["p"])):
    offset = 0.006 if value >= 0 else -0.006
    ax.text(value + offset, yi, f"{value:+.2f} {p_stars(pval)}",
            va="center", ha="left" if value >= 0 else "right",
            fontsize=8.2, color=INK2, fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(assoc["feature"], fontsize=9)
ax.axvline(0, color=INK2, lw=1.0)
r_crit = stats.norm.ppf(0.975) / np.sqrt(len(df) - 1)
for crit in (-r_crit, r_crit):
    ax.axvline(crit, color=GRID, ls="--", lw=1.0, zorder=1)
ax.set_xlim(-0.56, 0.44)
ax.set_xlabel("Spearman ρ with final grade (G3)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.grid(axis="y", visible=False)
top = assoc.reindex(assoc["rho"].abs().sort_values(ascending=False).index).head(4)
top_txt = ", ".join(f"{r.feature} ({r.rho:+.2f})" for r in top.itertuples())
ax_headline(
    ax,
    "What moves the final grade? Ranked associations with G3",
    f"G1 and G2 excluded to avoid grade leakage.  Strongest: {top_txt}.  "
    f"Dashed lines = |ρ| needed for p < .05 (n={len(df)}).",
)
save_fig(fig, OUT_DIR / "step2_g3_association_ranking.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. GRADE PROGRESSION
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 4. Grade progression ---")
fig, axes = plt.subplots(1, 2, figsize=(12.8, 5.5))
for ax, xcol in zip(axes, ["G1", "G2"]):
    r, _ = stats.pearsonr(df[xcol], df["G3"])
    rho, _ = stats.spearmanr(df[xcol], df["G3"])
    hb = ax.hexbin(df[xcol], df["G3"], gridsize=18, cmap=SEQ_CMAP,
                   mincnt=1, linewidths=0.25, extent=(0, 20, 0, 20))
    fig.colorbar(hb, ax=ax, label="Students", shrink=0.85)
    ax.plot([0, 20], [0, 20], color=MUTED, ls="--", lw=1.2, label="y = x")
    m, b = np.polyfit(df[xcol], df["G3"], 1)
    xr = np.linspace(0, 20, 100)
    ax.plot(xr, m * xr + b, color=ORANGE, lw=2.4,
            label=f"fit: y = {m:.2f}x + {b:.1f}")
    ax.axhline(10, color=FAIL, ls=":", lw=1.3, alpha=0.8,
               label="pass threshold")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_xlabel(xcol)
    ax.set_ylabel("Final grade (G3)")
    ax.set_title(f"{xcol} → G3   r={r:.3f}   ρ={rho:.3f}   r²={r*r:.3f}",
                 loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.2)
fig_headline(
    fig,
    "Final grades are almost a continuation of earlier marks",
    "G2 alone explains ~85% of G3 variance; the regression line stays above y = x, so most students improve slightly.",
    top=0.84,
)
save_fig(fig, OUT_DIR / "step2_grade_progression.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. ABSENCES — binned means + violin by absence band
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 5. Absences vs G3 ---")
abs_bins = [-0.5, 0.5, 2.5, 5.5, 10.5, 32.5]
abs_labels = ["0", "1–2", "3–5", "6–10", "11+"]
df["abs_band"] = pd.cut(df["absences"], bins=abs_bins, labels=abs_labels)
abs_ramp = ORD_BLUE_5

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.4))
# left: jittered scatter + binned mean with 95% CI
x_jitter = df["absences"] + np.random.default_rng(7).normal(0, 0.12, len(df))
ax1.scatter(x_jitter, df["G3"], s=12, color=BLUE, alpha=0.18,
            edgecolor="none", zorder=1)
band_stats = df.groupby("abs_band", observed=False)["G3"].agg(["mean", "count"])
centres = [0, 1.5, 4, 8, 15]
means = band_stats["mean"].values
errors = []
for band in abs_labels:
    vals = df.loc[df["abs_band"] == band, "G3"].values
    se = vals.std(ddof=1) / np.sqrt(len(vals))
    errors.append(1.96 * se)
ax1.errorbar(centres, means, yerr=errors, fmt="o-", color=ORANGE,
             ecolor=ORANGE, capsize=4, lw=2.6, ms=9, zorder=4,
             label="mean G3 per band (95% CI)")
for x, mval, band in zip(centres, means, abs_labels):
    ax1.annotate(f"{mval:.1f}", xy=(x, mval), xytext=(0, 12),
                 textcoords="offset points", ha="center", fontsize=8.5,
                 color=ORANGE, fontweight="bold")
ax1.axhline(10, color=FAIL, ls=":", lw=1.2, alpha=0.8)
rho, pval = stats.spearmanr(df["absences"], df["G3"])
ax1.set_xlim(-0.5, 21)
ax1.set_ylim(0, 20)
ax1.set_xlabel("Number of absences")
ax1.set_ylabel("Final grade (G3)")
ax1.set_title(f"Trend is weak overall (ρ={rho:.3f}), but the 11+ band drops",
              loc="left", fontsize=10.5)
ax1.legend(loc="upper right", fontsize=8.5)

p, eps = violin_by_level(
    ax2, "abs_band", "G3", abs_labels, abs_ramp,
    [f"{lab}\n(n={(df['abs_band'] == lab).sum()})" for lab in abs_labels],
    ylabel="Final grade (G3)", threshold=10,
)
ax2.set_xlabel("Absence band (days)")
ax2.set_title("G3 distribution by absence band", loc="left", fontsize=10.5)
mwu_abs = stats.mannwhitneyu(
    df.loc[df["absences"] == 0, "G3"],
    df.loc[df["absences"] >= 11, "G3"],
    alternative="two-sided",
).pvalue
fig_headline(
    fig,
    "Absences: correlation is weak, but heavy absence is a real risk flag",
    f"Spearman ρ = {rho:.2f} across the whole range; the 11+ band averages "
    f"{band_stats.loc['11+', 'mean']:.1f} vs {band_stats.loc['0', 'mean']:.1f} for zero absences "
    f"(Mann-Whitney p={mwu_abs:.3f}).",
    top=0.84,
)
save_fig(fig, OUT_DIR / "step2_absences_G3.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. PAST FAILURES
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 6. Failures vs G3 ---")
fail_order = [0, 1, 2, 3]
fig, ax = plt.subplots(figsize=(8.8, 5.6))
p_fail, eps_fail = violin_by_level(
    ax, "failures", "G3", fail_order, ORD_BLUE_4,
    [f"{v} failure{'s' if v != 1 else ''}\n(n={(df['failures'] == v).sum()})"
     for v in fail_order],
)
ax.set_xlabel("Number of past class failures")
ax_headline(
    ax,
    "Past failures are the strongest background predictor of G3",
    f"Median G3 falls from {df.loc[df.failures == 0, 'G3'].median():.0f} (0 failures) to "
    f"{df.loc[df.failures == 3, 'G3'].median():.0f} (3 failures); "
    f"Kruskal-Wallis ε² = {eps_fail:.3f}.",
)
save_fig(fig, OUT_DIR / "step2_failures_G3.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. STUDY TIME
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 7. Study time vs G3 ---")
fig, ax = plt.subplots(figsize=(8.8, 5.6))
p_st, eps_st = violin_by_level(
    ax, "studytime", "G3", [1, 2, 3, 4], ORD_BLUE_4,
    [f"{lab}\n(n={(df['studytime'] == v).sum()})"
     for v, lab in zip([1, 2, 3, 4], ["<2 h", "2–5 h", "5–10 h", ">10 h"])],
)
ax.set_xlabel("Weekly study time")
ax_headline(
    ax,
    "More study time helps, but the step is modest",
    f"Median G3 rises from {df.loc[df.studytime == 1, 'G3'].median():.0f} to "
    f"{df.loc[df.studytime == 4, 'G3'].median():.0f}; ε² = {eps_st:.3f} — "
    "much smaller than the failures effect.",
)
save_fig(fig, OUT_DIR / "step2_studytime_G3.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. ALCOHOL
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 8. Alcohol vs G3 ---")
alc_labels = {1: "Very low", 2: "Low", 3: "Medium", 4: "High", 5: "Very high"}
fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.5), sharey=True)
for ax, col, title in zip(axes, ["Dalc", "Walc"],
                          ["Workday alcohol", "Weekend alcohol"]):
    order_alc = sorted(df[col].unique())
    p, eps = violin_by_level(
        ax, col, "G3", order_alc, ORD_BLUE_5,
        [f"{alc_labels[v]}\n(n={(df[col] == v).sum()})" for v in order_alc],
    )
    ax.set_xlabel("Consumption level")
    ax.set_title(f"{title}  (ε² = {eps:.3f})", loc="left", fontsize=10.8)
fig_headline(
    fig,
    "Higher alcohol consumption tracks lower grades",
    "Both measures are right-skewed (most students report 'very low'), but the downward gradient is visible in both.",
    top=0.84,
)
save_fig(fig, OUT_DIR / "step2_alcohol_G3.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 9. PARENTAL EDUCATION
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 9. Parental education vs G3 ---")
edu_labels = {0: "None", 1: "Primary", 2: "5–9th", 3: "Secondary", 4: "Higher"}
fig, axes = plt.subplots(1, 2, figsize=(13.4, 5.5), sharey=True)
for ax, col, title in zip(axes, ["Medu", "Fedu"],
                          ["Mother's education", "Father's education"]):
    order_edu = sorted(df[col].unique())
    p, eps = violin_by_level(
        ax, col, "G3", order_edu, ORD_BLUE_5,
        [f"{edu_labels[v]}\n(n={(df[col] == v).sum()})" for v in order_edu],
    )
    ax.set_xlabel("Education level")
    ax.set_title(f"{title}  (ε² = {eps:.3f})", loc="left", fontsize=10.8)
fig_headline(
    fig,
    "Parental education shows a clear upward gradient",
    f"Mother's education has the stronger rank association "
    f"(ρ = {stats.spearmanr(df['Medu'], df['G3']).statistic:.2f} vs "
    f"{stats.spearmanr(df['Fedu'], df['G3']).statistic:.2f}).  "
    "The jump is concentrated between 'none/primary' and 'secondary/higher'.",
    top=0.84,
)
save_fig(fig, OUT_DIR / "step2_parental_education_G3.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 10. BINARY FEATURE PASS-RATE GAPS (dumbbell)
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 10. Binary pass-rate gaps ---")
gap_rows = []
for col, (c0, c1) in BINARY_FEATURES.items():
    g0 = df.loc[df[col] == 0, "Pass"]
    g1 = df.loc[df[col] == 1, "Pass"]
    p0, p1 = g0.mean() * 100, g1.mean() * 100
    l0, h0 = wilson_ci(int(g0.sum()), len(g0))
    l1, h1 = wilson_ci(int(g1.sum()), len(g1))
    gap_rows.append((col, c0, c1, p0, p1, l0, l1, h0, h1, len(g0), len(g1)))
gaps = pd.DataFrame(gap_rows, columns=[
    "feature", "c0", "c1", "p0", "p1", "l0", "l1", "h0", "h1", "n0", "n1",
])
gaps["gap"] = gaps["p1"] - gaps["p0"]
gaps = gaps.reindex(gaps["gap"].abs().sort_values(ascending=False).index)

fig, ax = plt.subplots(figsize=(11.6, 7.6))
y = np.arange(len(gaps))[::-1]
for yi, row in zip(y, gaps.itertuples()):
    ax.plot([row.p0, row.p1], [yi, yi], color=GRID, lw=4, solid_capstyle="round",
            zorder=1)
    ax.errorbar(row.p0, yi, xerr=[[row.p0 - row.l0 * 100],
                                  [row.h0 * 100 - row.p0]],
                fmt="o", color=BLUE, ms=9, capsize=3, lw=1.4, zorder=3)
    ax.errorbar(row.p1, yi, xerr=[[row.p1 - row.l1 * 100],
                                  [row.h1 * 100 - row.p1]],
                fmt="o", color=ORANGE, ms=9, capsize=3, lw=1.4, zorder=3)
    sign = "+" if row.gap >= 0 else "−"
    ax.text(103, yi, f"{sign}{abs(row.gap):.0f} pp", va="center", ha="left",
            fontsize=8.6, color=INK2, fontweight="bold")
ax.axvline(PASS_RATE, color=INK2, ls="--", lw=1.2,
           label=f"overall pass rate = {PASS_RATE:.1f}%")
ax.set_yticks(y)
ax.set_yticklabels([f"{r.feature}  ({r.c0} → {r.c1})" for r in gaps.itertuples()],
                   fontsize=9)
ax.set_xlim(20, 112)
ax.set_xticks([25, 50, 75, 100])
ax.set_xticklabels(["25%", "50%", "75%", "100%"])
ax.set_xlabel("Pass rate (%)")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.grid(axis="y", visible=False)
ax.legend(handles=[
    plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=8, label="Category 0 (left label)"),
    plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=8, label="Category 1 (right label)"),
    plt.Line2D([], [], color=INK2, ls="--", label=f"Overall ({PASS_RATE:.1f}%)"),
], loc="lower center", bbox_to_anchor=(0.5, -0.15), ncol=3, fontsize=8.8)
ax.set_ylim(-0.8, len(gaps) - 0.2)
top2 = gaps.head(2)
ax_headline(
    ax,
    "Pass-rate gaps across binary features",
    f"{top2.iloc[0].feature.capitalize()} ({top2.iloc[0].gap:+.0f} pp) and "
    f"{top2.iloc[1].feature.capitalize()} ({top2.iloc[1].gap:+.0f} pp) dwarf the rest.  "
    "Whiskers are Wilson 95% CIs — tiny groups have wide intervals.",
)
save_fig(fig, OUT_DIR / "step2_binary_passrate_gaps.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 11. PARENT'S JOB — G3 and absences
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 11. Parent's job vs G3 and absences ---")
job_df = df.copy()
job_df["Mjob"] = mjob.values
job_df["Fjob"] = fjob.values
mjob_order = sorted(job_df["Mjob"].unique())
fjob_order = sorted(job_df["Fjob"].unique())

fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.4))
for ax, col, order_j, title in [
    (axes[0, 0], "Mjob", mjob_order, "Mother's job → G3"),
    (axes[0, 1], "Fjob", fjob_order, "Father's job → G3"),
]:
    sns.violinplot(data=job_df, x=col, y="G3", order=order_j, color=BLUE,
                   inner="quart", cut=0, linewidth=1.0, ax=ax)
    sns.stripplot(data=job_df, x=col, y="G3", order=order_j, color=INK,
                  alpha=0.15, size=2.2, jitter=0.22, ax=ax, zorder=1)
    groups = [job_df[job_df[col] == v]["G3"].values for v in order_j]
    h, p, eps = kruskal_epsilon_sq(groups)
    meds = job_df.groupby(col)["G3"].median().reindex(order_j)
    for i, mv in enumerate(meds.values):
        ax.text(i, mv + 0.35, f"{mv:g}", ha="center", va="bottom",
                fontsize=8.2, color=INK, fontweight="bold")
    ax.axhline(10, color=FAIL, ls=":", lw=1.2, alpha=0.75)
    ax.set_xticklabels([f"{v}\n(n={(job_df[col] == v).sum()})" for v in order_j],
                       fontsize=8.4)
    ax.set_xlabel("")
    ax.set_ylabel("Final grade (G3)")
    ax.set_ylim(-0.5, 20.5)
    ax.set_title(f"{title}   (p={p:.3g}, ε²={eps:.3f})", loc="left", fontsize=10.5)

for ax, col, order_j, title in [
    (axes[1, 0], "Mjob", mjob_order, "Mother's job → absences"),
    (axes[1, 1], "Fjob", fjob_order, "Father's job → absences"),
]:
    sns.boxplot(data=job_df, x=col, y="absences", order=order_j, color=ORANGE,
                width=0.55, linewidth=1.2, ax=ax,
                flierprops=dict(marker="o", markerfacecolor=MUTED,
                                markersize=3.5, alpha=0.4))
    sns.stripplot(data=job_df, x=col, y="absences", order=order_j, color=INK,
                  alpha=0.15, size=2.2, jitter=0.22, ax=ax, zorder=1)
    groups = [job_df.loc[job_df[col] == v, "absences"].values for v in order_j]
    h, p, eps = kruskal_epsilon_sq(groups)
    ax.set_xticklabels([f"{v}\n(n={(job_df[col] == v).sum()})" for v in order_j],
                       fontsize=8.4)
    ax.set_xlabel("")
    ax.set_ylabel("Absences")
    ax.set_ylim(0, 16)
    ax.set_title(f"{title}   (p={p:.3g}, ε²={eps:.3f})", loc="left", fontsize=10.5)

fig_headline(
    fig,
    "Parent's job: grade and absence differences are modest",
    "Top row: violins; bottom row: boxes (median, IQR); dots are individual students.  "
    "Job category is a weak signal once education is available.",
    top=0.85,
)
fig.subplots_adjust(hspace=0.40)
save_fig(fig, OUT_DIR / "step2_parent_job_G3_absences.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 12. LIFESTYLE FEATURES
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 12. Lifestyle vs G3 ---")
lifestyle = {
    "goout": ("Going out with friends", ORD_BLUE_5),
    "famrel": ("Family relationship quality", ORD_BLUE_5),
    "freetime": ("Free time after school", ORD_BLUE_5),
    "health": ("Health status", ORD_BLUE_5),
}
fig, axes = plt.subplots(1, 4, figsize=(16.2, 5.4), sharey=True)
for ax, (col, (title, ramp)) in zip(axes, lifestyle.items()):
    order_l = sorted(df[col].unique())
    p, eps = violin_by_level(
        ax, col, "G3", order_l, ramp,
        [f"{v}\n(n={(df[col] == v).sum()})" for v in order_l],
    )
    ax.set_xlabel("1 = low → 5 = high")
    ax.set_title(f"{title}\nε² = {eps:.3f}", loc="left", fontsize=10.2)
axes[0].set_ylabel("Final grade (G3)")
fig_headline(
    fig,
    "Lifestyle: going out and free time show the largest — though small — gradients",
    "ε² is 0.024 for both going out and free time, 0.013 for family relations and 0.011 for health.",
    top=0.82,
)
save_fig(fig, OUT_DIR / "step2_lifestyle_G3.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 13. GRADE TRAJECTORY G1 → G2 → G3
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 13. Grade trajectory ---")
traj_groups = [
    ("failures", {0: "0 failures", 1: "1", 2: "2", 3: "3"}, ORD_BLUE_4,
     "Past failures"),
    ("studytime", {1: "<2 h", 2: "2–5 h", 3: "5–10 h", 4: ">10 h"},
     ORD_BLUE_4, "Study time"),
    ("Medu", {0: "None", 1: "Primary", 2: "5–9th", 3: "Secondary", 4: "Higher"},
     ORD_BLUE_5, "Mother's education"),
    ("higher", {0: "No aspiration", 1: "Aspires to higher ed"},
     [FAIL, PASS], "Higher-education aspiration"),
]
fig, axes = plt.subplots(2, 2, figsize=(13.6, 9.0))
for ax, (col, lmap, palette, title) in zip(axes.flatten(), traj_groups):
    for (value, label), color in zip(lmap.items(), palette):
        sub = df[df[col] == value]
        if len(sub) == 0:
            continue
        meds = [sub["G1"].median(), sub["G2"].median(), sub["G3"].median()]
        ax.plot([1, 2, 3], meds, marker="o", lw=2.4, color=color,
                ms=7, label=f"{label} (n={len(sub)})  ·  G3={meds[-1]:.0f}")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["G1", "G2", "G3"])
    ax.set_xlim(0.85, 3.25)
    ax.set_ylim(5, 18)
    ax.axhline(10, color=FAIL, ls=":", lw=1.1, alpha=0.7)
    ax.set_ylabel("Median grade")
    ax.set_title(title, loc="left", fontsize=10.6)
    ax.legend(fontsize=6.9, loc="upper left")
fig_headline(
    fig,
    "Grade trajectories: gaps are already present in G1 and persist to G3",
    "The final grade mostly amplifies differences that exist from the first period; it does not create them.",
    top=0.88,
)
save_fig(fig, OUT_DIR / "step2_grade_trajectory.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 14. HIGHER-EDUCATION ASPIRATION
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 14. Higher aspiration vs G3 ---")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.4, 5.2),
                               gridspec_kw={"width_ratios": [1.5, 1]})
for value, label, color in [(0, "No aspiration", FAIL),
                            (1, "Aspires to higher ed", PASS)]:
    subset = df.loc[df["higher"] == value, "G3"]
    sns.kdeplot(subset, color=color, fill=True, alpha=0.22, lw=2.4,
                bw_adjust=0.8, cut=0, ax=ax1,
                label=f"{label}  n={len(subset)}  med={subset.median():.0f}")
    ax1.axvline(subset.median(), color=color, ls="--", lw=1.3, alpha=0.85)
ax1.axvline(10, color=INK2, ls=":", lw=1.2, alpha=0.8)
ax1.set_xlim(0, 20)
ax1.set_xlabel("Final grade (G3)")
ax1.set_ylabel("Density")
ax1.set_title("G3 distribution by aspiration", loc="left", fontsize=10.8)
ax1.legend(fontsize=8.5, loc="upper left")

rates, lows, highs, ns, labels = [], [], [], [], []
for value, label in [(0, "No aspiration"), (1, "Aspires to\nhigher ed")]:
    g = df.loc[df["higher"] == value, "Pass"]
    p = g.mean() * 100
    l, h = wilson_ci(int(g.sum()), len(g))
    rates.append(p); lows.append(p - l * 100); highs.append(h * 100 - p)
    ns.append(len(g)); labels.append(label)
bars = ax2.bar(labels, rates, color=[FAIL, PASS], width=0.55,
               edgecolor=SURFACE, linewidth=1.2, zorder=2)
ax2.errorbar(labels, rates, yerr=[lows, highs], fmt="none",
             ecolor=INK2, capsize=6, lw=1.4, zorder=3)
for i, (p, n) in enumerate(zip(rates, ns)):
    ax2.text(i, p + 3, f"{p:.1f}%\n(n={n})", ha="center", va="bottom",
             fontsize=9.5, color=INK2, fontweight="bold")
ax2.axhline(PASS_RATE, color=INK2, ls="--", lw=1.1,
            label=f"overall = {PASS_RATE:.1f}%")
ax2.set_ylim(0, 115)
ax2.set_ylabel("Pass rate (%)")
ax2.set_title("Pass rate with Wilson 95% CI", loc="left", fontsize=10.8)
ax2.legend(fontsize=8.5, loc="upper left")
fig_headline(
    fig,
    "Higher-education aspiration is the strongest binary predictor",
    f"{df['higher'].mean() * 100:.0f}% of students aspire to higher education; "
    f"their pass rate is {rates[1] - rates[0]:.0f} pp higher than the "
    f"{100 - df['higher'].mean() * 100:.0f}% who do not.",
    top=0.84,
)
save_fig(fig, OUT_DIR / "step2_higher_aspiration_G3.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 15. PAIRPLOT OF CORE PREDICTORS
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 15. Pairplot core predictors ---")
PAIR_COLS = ["G1", "G2", "G3", "failures", "studytime", "absences"]
pair_df = df[PAIR_COLS].copy()
pair_df["Outcome"] = df["Pass"].map({1: "Pass", 0: "Fail"})
g = sns.pairplot(
    pair_df, vars=PAIR_COLS, hue="Outcome", corner=True,
    palette={"Pass": PASS, "Fail": FAIL},
    plot_kws={"alpha": 0.38, "s": 12, "edgecolor": "none"},
    diag_kind="kde",
    diag_kws={"fill": True, "alpha": 0.30},
)
g.figure.suptitle("Core predictors — pairplot coloured by pass / fail",
                  y=1.01, fontsize=13, fontweight="bold", color=INK)
g.figure.text(0.5, 0.975,
              "The G1–G2–G3 block is tight; failures separates the outcomes best among the background variables.",
              ha="center", fontsize=9.5, color=INK2)
g.figure.set_size_inches(11.5, 11.5)
save_fig(g.figure, OUT_DIR / "step2_pairplot_core_predictors.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 16. CATEGORICAL ASSOCIATION STRUCTURE (Cramér's V)
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 16. Categorical association structure ---")


def cramers_v(x, y):
    table = pd.crosstab(x, y)
    if table.shape[0] < 2 or table.shape[1] < 2:
        return 0.0
    chi2 = stats.chi2_contingency(table)[0]
    n = table.values.sum()
    phi2 = chi2 / n
    r, k = table.shape
    phi2corr = max(0.0, phi2 - ((k - 1) * (r - 1)) / (n - 1))
    rcorr = r - (r - 1) ** 2 / (n - 1)
    kcorr = k - (k - 1) ** 2 / (n - 1)
    denom = min(kcorr - 1, rcorr - 1)
    return np.sqrt(phi2corr / denom) if denom > 0 else 0.0


cat_data = pd.DataFrame(index=df.index)
for col in ["school", "sex", "address", "famsize", "Pstatus", "schoolsup",
            "famsup", "paid", "activities", "nursery", "higher", "internet",
            "romantic", "Medu", "Fedu", "traveltime", "studytime", "failures",
            "famrel", "freetime", "goout", "Dalc", "Walc", "health"]:
    cat_data[col] = df[col]
cat_data["Mjob"] = mjob.values
cat_data["Fjob"] = fjob.values
cat_data["reason"] = nominal_from_dummies("reason").values
cat_data["guardian"] = nominal_from_dummies("guardian").values

cats = list(cat_data.columns)
v_mat = pd.DataFrame(np.eye(len(cats)), index=cats, columns=cats)
for i, a in enumerate(cats):
    for b in cats[i + 1:]:
        v = cramers_v(cat_data[a], cat_data[b])
        v_mat.loc[a, b] = v_mat.loc[b, a] = v

pair_vals = []
for i, a in enumerate(cats):
    for b in cats[i + 1:]:
        pair_vals.append((a, b, v_mat.loc[a, b]))
pair_vals.sort(key=lambda t: t[2], reverse=True)
top_pairs_txt = ", ".join(f"{a}–{b} ({v:.2f})" for a, b, v in pair_vals[:4])

v_order = clustered_order(v_mat)
v_sorted = v_mat.loc[v_order, v_order]
v_mask = np.triu(np.ones_like(v_sorted, dtype=bool), k=1)
v_annot = np.where(
    (~v_mask) & (v_sorted.values >= 0.10),
    np.char.mod("%.2f", v_sorted.values), "",
)

fig, ax = plt.subplots(figsize=(15.2, 12.6))
sns.heatmap(v_sorted, mask=v_mask, annot=v_annot, fmt="",
            annot_kws={"size": 6.2}, cmap=SEQ_CMAP, vmin=0, vmax=1,
            linewidths=0.4, linecolor=SURFACE, square=True, ax=ax,
            cbar_kws={"shrink": 0.58, "label": "Cramér's V", "pad": 0.015})
ax.tick_params(axis="x", rotation=45, labelsize=8.4)
ax.tick_params(axis="y", rotation=0, labelsize=8.4)
recolor_heatmap_text(ax, dark_threshold=0.55)
ax.set_title("Categorical association structure (Cramér's V)", loc="left", pad=40)
ax.text(0.0, 1.035,
        f"Values below 0.10 are left blank.  Strongest pairs: {top_pairs_txt} — "
        "candidates for latent factors later in the project.",
        transform=ax.transAxes, fontsize=9.5, color=INK2, ha="left", va="bottom")
save_fig(fig, OUT_DIR / "step2_categorical_association_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════════
# WRITTEN SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("STEP 2 — KEY BIVARIATE FINDINGS")
print("=" * 78)
print("  Grade leakage variables (excluded from the ranking):")
for c in ["G1", "G2"]:
    print(f"    {c}: Pearson r={pearson.loc[c, 'G3']:+.3f}, "
          f"Spearman rho={spearman.loc[c, 'G3']:+.3f}")
print("\n  Top background associations with G3 (Spearman):")
for r in assoc.reindex(assoc["rho"].abs().sort_values(ascending=False).index).head(10).itertuples():
    print(f"    {r.feature:<12s} rho={r.rho:+.3f}  p={r.p:.2e}")
print("\n  Largest binary pass-rate gaps:")
for r in gaps.head(6).itertuples():
    print(f"    {r.feature:<10s} {r.c0} {r.p0:5.1f}% -> {r.c1} {r.p1:5.1f}%  "
          f"gap={r.gap:+.1f} pp")
print("=" * 78)
