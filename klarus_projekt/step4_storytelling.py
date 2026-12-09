# -*- coding: utf-8 -*-
"""
Step 4: Final Storytelling Visualizations
=========================================
Publication-ready, multi-variable views for the final presentation:
  - FacetGrid: absences vs G3 across sex and address
  - FacetGrid: past failures vs G3 across sex and higher-education aspiration
  - Parallel coordinates: individual profiles across 11 metrics, by grade band
  - Key-number stat panel for the opening/closing slide
  - Final project summary markdown

Pass mark
---------
PASS_MARK = 10 (Portuguese 0-20 convention).  This is an explicit assumption:
the supplied dataset_description.md only says "Pass/Fail binary" without a cutoff.

Outputs
-------
step4_facet_absences_G3.png
step4_facet_failures_G3.png
step4_parallel_coordinates.png
step4_key_numbers.png
step4_summary.md
"""

import os
import sys
from pathlib import Path

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.collections import LineCollection
from scipy import stats

from viz_style import (
    AQUA, BASELINE, BLUE, CAT, FAIL, GRID, INK, INK2, MUTED, ORANGE,
    ORD_BLUE_5, PASS, SURFACE, VIOLET, WHITE,
    ax_headline, fig_headline, kruskal_epsilon_sq, p_stars, save_fig,
)

sys.stdout.reconfigure(encoding="utf-8")

DATA_FILE = Path(__file__).resolve().parent / "student_cleaned.csv"
OUT_DIR = Path(__file__).resolve().parent
PASS_MARK = 10          # assumption: Portuguese 0-20 scale; not stated in the supplied docs
RANDOM_STATE = 42

# ─── remove previous step4 images ────────────────────────────────────────────
old = sorted(f for f in os.listdir(OUT_DIR)
             if f.startswith("step4_") and f.endswith(".png"))
for f in old:
    os.remove(OUT_DIR / f)
print(f"Removed {len(old)} previous step4 PNGs\n")

# ─── load data ───────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
df["Sex"] = df["sex"].map({0: "Female", 1: "Male"})
df["Address"] = df["address"].map({0: "Rural", 1: "Urban"})
df["Aspiration"] = df["higher"].map({0: "No aspiration", 1: "Aspires"})
df["Outcome"] = np.where(df["G3"] >= PASS_MARK, "Pass", "Fail")
df["abs_band"] = pd.cut(df["absences"], bins=[-0.5, 0.5, 2.5, 5.5, 10.5, 32.5],
                        labels=["0", "1–2", "3–5", "6–10", "11+"])
df["failures_cat"] = df["failures"].astype(str)
BAND_ORDER = ["Fail", "Sufficient", "Good", "Very good", "Excellent"]
df["grade_band"] = pd.cut(df["G3"], bins=[-1, 9, 11, 13, 15, 20],
                          labels=BAND_ORDER)
BAND_COLORS = [FAIL] + ORD_BLUE_5[1:]
print(f"Loaded: {df.shape[0]} rows; pass rate {(df['Outcome'] == 'Pass').mean() * 100:.1f}%\n")


# ═══════════════════════════════════════════════════════════════════════════════
# 1. FACET GRID — absences vs G3 across sex and address
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 1. FacetGrid: absences vs G3 ---")
g = sns.FacetGrid(
    df, row="Sex", col="Address", hue="Outcome",
    row_order=["Female", "Male"], col_order=["Rural", "Urban"],
    palette={"Pass": PASS, "Fail": FAIL},
    height=3.5, aspect=1.15, margin_titles=True,
    sharex=True, sharey=True,
)
g.map_dataframe(sns.scatterplot, x="absences", y="G3",
                alpha=0.38, s=18, edgecolor="none")
g.add_legend(title="Outcome", fontsize=8.5)

centres = np.array([0, 1.5, 4, 8, 15])
for (sex, addr), ax in g.axes_dict.items():
    sub = df[(df["Sex"] == sex) & (df["Address"] == addr)]
    band_stats = sub.groupby("abs_band", observed=False)["G3"].agg(
        ["mean", "count", "std"])
    valid = band_stats["count"].values > 0
    means = band_stats["mean"].values[valid]
    errors = 1.96 * band_stats["std"].values[valid] / np.sqrt(
        band_stats["count"].values[valid])
    ax.errorbar(centres[valid], means, yerr=errors, fmt="o-",
                color=INK, lw=2.0, ms=6, capsize=3, zorder=4,
                label="binned mean (95% CI)")
    rho, pval = stats.spearmanr(sub["absences"], sub["G3"])
    ax.axhline(PASS_MARK, color=FAIL, ls=":", lw=1.2, alpha=0.75)
    ax.text(0.03, 0.06, f"n={len(sub)}   ρ={rho:+.2f}",
            transform=ax.transAxes, fontsize=8.2, color=INK2,
            bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec=GRID, alpha=0.9))
    ax.set_xlim(-0.5, 20.5)
    ax.set_ylim(-0.5, 20.5)
    ax.grid(axis="y", color=GRID, lw=0.7)

g.set_axis_labels("Number of absences", "Final grade (G3)")
g.set_titles("Sex: {row_name}   |   Address: {col_name}")
g.figure.suptitle("Absences vs final grade — faceted by sex and address",
                  y=1.03, fontsize=14, fontweight="bold", color=INK)
g.figure.text(0.5, 0.965,
              "Each point is a student; the dark line is the binned mean G3 with a 95% CI.  "
              "The relationship is weak overall, but the 11+ band sits lower in most facets.",
              ha="center", fontsize=9.3, color=INK2)
g.figure.subplots_adjust(top=0.86)
save_fig(g.figure, OUT_DIR / "step4_facet_absences_G3.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. FACET GRID — failures vs G3 across sex and aspiration
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 2. FacetGrid: failures vs G3 ---")
g = sns.FacetGrid(
    df, row="Sex", col="Aspiration",
    row_order=["Female", "Male"], col_order=["No aspiration", "Aspires"],
    height=3.5, aspect=1.15, margin_titles=True,
    sharex=True, sharey=True,
)
g.map_dataframe(sns.boxplot, x="failures_cat", y="G3",
                order=["0", "1", "2", "3"], color=BLUE,
                width=0.55, linewidth=1.1, fliersize=3)
g.map_dataframe(sns.stripplot, x="failures_cat", y="G3",
                order=["0", "1", "2", "3"], color=INK,
                alpha=0.18, size=2.1, jitter=0.18)

for (sex, asp), ax in g.axes_dict.items():
    sub = df[(df["Sex"] == sex) & (df["Aspiration"] == asp)]
    groups = [sub.loc[sub["failures"] == v, "G3"].values for v in [0, 1, 2, 3]]
    groups = [g_ for g_ in groups if len(g_) > 0]
    if len(groups) >= 2:
        h, pval, eps = kruskal_epsilon_sq(groups)
        ax.text(0.03, 0.97, f"KW p={pval:.2g}\nε²={eps:.2f}",
                transform=ax.transAxes, va="top", fontsize=8.0, color=INK2,
                bbox=dict(boxstyle="round,pad=0.25", fc=WHITE, ec=GRID, alpha=0.9))
    ax.axhline(PASS_MARK, color=FAIL, ls=":", lw=1.2, alpha=0.75)
    ax.set_ylim(-0.5, 20.5)
    ax.grid(axis="y", color=GRID, lw=0.7)

g.set_axis_labels("Past class failures", "Final grade (G3)")
g.set_titles("Sex: {row_name}   |   Aspiration: {col_name}")
g.figure.suptitle("Past failures vs final grade — within sex and aspiration groups",
                  y=1.03, fontsize=14, fontweight="bold", color=INK)
g.figure.text(0.5, 0.965,
              "The downward step is visible in most facets; the no-aspiration groups are small, "
              "so their confidence intervals are wide (the male no-aspiration group is inconclusive).",
              ha="center", fontsize=9.3, color=INK2)
g.figure.subplots_adjust(top=0.86)
save_fig(g.figure, OUT_DIR / "step4_facet_failures_G3.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. PARALLEL COORDINATES — individual profiles by grade band
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 3. Parallel coordinates ---")
METRICS = ["Medu", "Fedu", "studytime", "failures", "absences",
           "goout", "Dalc", "Walc", "G1", "G2", "G3"]
SHORT = {
    "Medu": "Mother's\neducation", "Fedu": "Father's\neducation",
    "studytime": "Study\ntime", "failures": "Past\nfailures",
    "absences": "Absences", "goout": "Going\nout",
    "Dalc": "Workday\nalcohol", "Walc": "Weekend\nalcohol",
    "G1": "G1", "G2": "G2", "G3": "G3",
}
Z = (df[METRICS] - df[METRICS].mean()) / df[METRICS].std(ddof=0)
xs = np.arange(len(METRICS))
rng = np.random.default_rng(RANDOM_STATE)
sample_idx = rng.choice(len(df), size=300, replace=False)

segments, seg_colors = [], []
for i in sample_idx:
    y = Z.iloc[i].values
    band = df["grade_band"].iloc[i]
    color = dict(zip(BAND_ORDER, BAND_COLORS))[band]
    for j in range(len(METRICS) - 1):
        segments.append([(xs[j], y[j]), (xs[j + 1], y[j + 1])])
        seg_colors.append(color)

fig, ax = plt.subplots(figsize=(14.2, 6.6))
fig.subplots_adjust(bottom=0.28)
lc = LineCollection(segments, colors=seg_colors, linewidths=0.7,
                    alpha=0.09, zorder=1)
ax.add_collection(lc)
for x in xs:
    ax.axvline(x, color=GRID, lw=0.9, zorder=0)
ax.axhline(0, color=INK2, lw=1.0, alpha=0.6, zorder=2)

handles = []
for band, color in zip(BAND_ORDER, BAND_COLORS):
    mask = df["grade_band"] == band
    med = Z[mask].median().values
    line, = ax.plot(xs, med, color=color, lw=3.0, marker="o", ms=5,
                    zorder=3, label=f"{band} (n={int(mask.sum())})")
    handles.append(line)

ax.set_xlim(-0.25, len(METRICS) - 0.75)
ax.set_ylim(-4.2, 2.6)
ax.set_xticks(xs)
ax.set_xticklabels([SHORT[m] for m in METRICS], fontsize=8.2)
ax.set_ylabel("Standardized value (z-score)")
ax.grid(axis="y", color=GRID, lw=0.7)
ax.grid(axis="x", visible=False)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.20),
          ncol=5, fontsize=8.4, frameon=False)
ax_headline(
    ax,
    "Parallel coordinates — student profiles across 11 metrics",
    "Thin lines = 300 randomly sampled students; thick lines = median profile per grade band. "
    "All axes are z-scores. For failures, absences and alcohol, higher is worse.",
)
save_fig(fig, OUT_DIR / "step4_parallel_coordinates.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. KEY-NUMBER STAT PANEL
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 4. Key-number panel ---")
n_students = len(df)
n_pass = int((df["G3"] >= PASS_MARK).sum())
pass_pct = n_pass / n_students * 100
mean_g3 = df["G3"].mean()
median_g3 = df["G3"].median()
rho_fail = stats.spearmanr(df["failures"], df["G3"]).statistic
p_hi = (df.loc[df["higher"] == 1, "G3"] >= PASS_MARK).mean() * 100
p_lo = (df.loc[df["higher"] == 0, "G3"] >= PASS_MARK).mean() * 100
gap_higher = p_hi - p_lo

try:
    cluster_summary = pd.read_csv(OUT_DIR / "step3_cluster_summary.csv")
    n_clusters = len(cluster_summary)
    cluster_names_txt = " / ".join(
        cluster_summary["name"].str.replace(r"^C\d+ · ", "", regex=True))
except Exception:
    n_clusters = 3
    cluster_names_txt = "high-risk / lower-SES / higher-SES"

tiles = [
    (f"{n_students}", "Students",
     "UCI Student Performance\nPortuguese secondary schools", BLUE),
    (f"{pass_pct:.1f}%", "Pass rate",
     f"G3 ≥ {PASS_MARK}  ({n_pass} / {n_students})", PASS),
    (f"{mean_g3:.1f}", "Mean final grade",
     f"out of 20  ·  median {median_g3:.0f}", AQUA),
    (f"{rho_fail:+.2f}", "Past failures",
     "Spearman ρ with G3\nstrongest background signal", FAIL),
    (f"{gap_higher:+.0f} pp", "Higher-ed aspiration",
     f"pass-rate gap\n({p_hi:.0f}% vs {p_lo:.0f}%)", VIOLET),
    (f"{n_clusters}", "Student segments",
     "soft KMeans groups\nrisk behaviour + SES", ORANGE),
]

fig = plt.figure(figsize=(13.2, 6.8))
fig.patch.set_facecolor(SURFACE)
fig.text(0.035, 0.94, "Student performance at a glance",
         fontsize=19, fontweight="bold", color=INK, ha="left", va="top")
fig.text(0.035, 0.885,
         "649 students · 33 raw attributes · final grade G3 (0–20)",
         fontsize=10.5, color=INK2, ha="left", va="top")

for i, (value, label, context, color) in enumerate(tiles):
    row, col = divmod(i, 3)
    x0 = 0.035 + col * 0.325
    y0 = 0.49 - row * 0.41
    ax = fig.add_axes([x0, y0, 0.29, 0.34])
    ax.set_xlim(0, 1)
    ax.set_ylim(0, 1)
    ax.axis("off")
    ax.add_patch(mpatches.FancyBboxPatch(
        (0.01, 0.01), 0.98, 0.98, boxstyle="round,pad=0.01,rounding_size=0.04",
        facecolor=WHITE, edgecolor=GRID, linewidth=1.1, transform=ax.transAxes))
    ax.add_patch(mpatches.Rectangle(
        (0.01, 0.90), 0.98, 0.09, facecolor=color, edgecolor="none",
        transform=ax.transAxes))
    ax.text(0.07, 0.58, value, fontsize=29, fontweight="bold",
            color=INK, transform=ax.transAxes, va="center")
    ax.text(0.07, 0.37, label, fontsize=11.5, fontweight="bold",
            color=INK2, transform=ax.transAxes, va="center")
    ax.text(0.07, 0.18, context, fontsize=8.3, color=MUTED,
            transform=ax.transAxes, va="center", linespacing=1.35)

save_fig(fig, OUT_DIR / "step4_key_numbers.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. FINAL PROJECT SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 5. Final summary ---")
md = []
md.append("# Final Project Summary — Student Performance (UCI)\n\n")
md.append("## 1. Dataset and preprocessing\n\n")
md.append(
    f"The cleaned analysis file contains **{n_students} students** and 33 raw attributes "
    "(demographic, family, school, behavioural and three period grades). Step 0 validated every "
    "numeric bound, converted out-of-range values to missing, imputed with KNN, encoded binary "
    "variables as 0/1 and one-hot encoded the nominal job/reason/guardian variables. "
    "The raw file (`student_performance_Final.csv`) was never modified.\n\n"
)
md.append(
    f"**Pass-mark assumption:** G3 ≥ **{PASS_MARK}** on the 0–20 Portuguese scale. "
    "This is not stated in `dataset_description.md`; it is the conventional Portuguese pass mark "
    "and should be stated explicitly in the presentation or confirmed with the supervisor.\n\n"
)
md.append("## 2. Research questions\n\n")
md.append(
    "1. **Which background and behavioural factors are most strongly associated with the final grade?**\n"
    "2. **What latent dimensions underlie the descriptive student characteristics?**\n"
    "3. **Do students form distinct performance-related segments?**\n"
    "4. **How do these patterns differ across sex, address and school context?**\n\n"
)
md.append("## 3. Pipeline\n\n")
md.append(
    "- **Step 1 — Univariate:** distributions, skewness, class balance, pass/fail split.\n"
    "- **Step 2 — Bivariate:** Pearson/Spearman matrices, ranked associations, effect sizes, "
    "pass-rate gaps, categorical association structure.\n"
    "- **Step 3 — Multivariate:** PCA (parallel analysis, 8 components), EFA (4 varimax factors), "
    "FAMD (mixed data, 5 dimensions), KMeans (k = 3), t-SNE, silhouette and dendrogram.\n"
    "- **Step 4 — Storytelling:** FacetGrids, parallel coordinates, key-number panel.\n\n"
)
md.append("## 4. Key findings\n\n")
md.append("### 4.1 Performance and balance\n\n")
md.append(
    f"- Mean final grade **{mean_g3:.1f}/20** (median {median_g3:.0f}); **{pass_pct:.1f}%** pass "
    f"({n_pass}/{n_students}).\n"
    "- Grade bands: Fail 15.4%, Sufficient 31.0%, Good 23.7%, Very good 17.3%, Excellent 12.6%.\n"
    "- Absences are zero-inflated (27% zero, median 2, max 32); failures are heavily right-skewed "
    "(skew +3.09).\n\n"
)
md.append("### 4.2 What moves the final grade\n\n")
md.append(
    "- **Prior grades dominate:** G2 correlates with G3 at r = .919 / ρ = .944; G1 at r = .826 / ρ = .883.\n"
    "- **Strongest background signals (Spearman ρ):** past failures −0.45, higher-education "
    "aspiration +0.35, school −0.29, mother's education +0.28, study time +0.28, father's education +0.23.\n"
    "- **Largest binary pass-rate gaps:** higher-ed aspiration +36 pp (52% → 88%), school −23 pp "
    "(GP 92% vs MS 70%).\n"
    "- **Absences:** weak overall (ρ = −0.09), but the 11+ band averages 10.8 vs 11.9 for zero "
    "absences (Mann-Whitney p = .009).\n\n"
)
md.append("### 4.3 Latent structure\n\n")
md.append(
    "- **PCA:** parallel analysis retains 8 components (50.2% variance); PC1 (10.7%) = socioeconomic "
    "advantage / academic engagement, PC2 (9.0%) = risk behaviour / social life. PC1 correlates with "
    "G3 at r = +0.47.\n"
    "- **EFA (4 varimax factors, 20.6% variance):** F1 risk behaviour, F2 socioeconomic advantage, "
    "F3 rural / MS school context, F4 academic risk history.\n"
    "- **FAMD:** dimension 1 (8.7% inertia) is led by mother's education (16.5%), father's education "
    "(13.0%), school (7.7%) and higher-ed aspiration (6.3%); dimension 2 (6.4%) is led by weekend "
    "alcohol (22.6%), workday alcohol (18.8%), sex (11.8%) and going out (10.0%).\n\n"
)
md.append("### 4.4 Student segments (KMeans, k = 3)\n\n")
md.append(
    "| Segment | n | Mean G3 | Pass rate | Profile |\n"
    "|---|---:|---:|---:|---|\n"
    "| C0 · High-risk, lower-SES | 140 | 9.8 | 68% | High alcohol, male-dominated, more failures, "
    "low study time/aspiration |\n"
    "| C1 · Low-risk, lower-SES | 213 | 11.4 | 79% | Low alcohol/risk, lowest parental education, "
    "rural/MS |\n"
    "| C2 · Low-risk, higher-SES | 296 | 13.2 | 96% | Low alcohol/risk, highest parental education, "
    "more urban/GP |\n\n"
)
md.append(
    "Silhouette is modest (0.14 at k = 3; best k = 2 at 0.16), so these are **soft segments, not "
    "clear-cut groups**. They were built without G3; the grade differences are external validation.\n\n"
)
md.append("## 5. Suggested presentation flow\n\n")
md.append(
    "1. **Context:** 649 Portuguese secondary students; three period grades; pass mark assumption.\n"
    "2. **Distributions and balance:** G3 is left-skewed; 84.6% pass; absences zero-inflated.\n"
    "3. **Drivers:** past failures, higher-ed aspiration, school, parental education and study time "
    "lead; G1/G2 dominate if included.\n"
    "4. **Latent structure:** two main axes — socioeconomic advantage and risk behaviour; four "
    "interpretable EFA factors.\n"
    "5. **Segments:** three soft clusters that differ sharply in G3; high-risk/lower-SES group is "
    "the priority for intervention.\n"
    "6. **Takeaways and limitations:** observational data, modest factor/cluster separation, pass-mark "
    "assumption.\n\n"
)
md.append("## 6. Limitations\n\n")
md.append(
    "- **Pass mark:** G3 ≥ 10 is an assumption, not a dataset fact.\n"
    "- **Observational data:** associations are not causal.\n"
    "- **Factorability:** KMO = 0.64; the first 8 PCs explain only ~50% of variance.\n"
    "- **Cluster separation:** silhouette ≈ 0.14; segments overlap and should be read descriptively.\n"
    "- **Grade leakage:** G1/G2 are excluded from the multivariate models; any predictive model "
    "must choose deliberately between full prediction (no G1/G2) and sequential tracking (with them).\n"
    "- **Imputation:** KNN imputation was applied to injected missing values; sensitivity to the "
    "imputation model was not tested.\n\n"
)
md.append("## 7. Visual index\n\n")
md.append(
    "| Stage | File | What it shows |\n"
    "|---|---|---|\n"
    "| Step 1 | `step1_grades_distribution.png` | G1/G2/G3 overlay, skewness and pass threshold |\n"
    "| Step 1 | `step1_target_class_balance.png` | Grade-band composition and pass/fail donut |\n"
    "| Step 1 | `step1_skewness_profile.png` | Which features need a transform |\n"
    "| Step 2 | `step2_g3_association_ranking.png` | Ranked Spearman associations with G3 |\n"
    "| Step 2 | `step2_binary_passrate_gaps.png` | Pass-rate gaps for all binary flags |\n"
    "| Step 2 | `step2_categorical_association_heatmap.png` | Cramér's V structure |\n"
    "| Step 3 | `step3_scree_plot.png` | PCA variance + parallel analysis |\n"
    "| Step 3 | `step3_pca_biplot.png` | PC1–PC2 biplot with loading arrows |\n"
    "| Step 3 | `step3_factor_loadings.png` | Four varimax factors |\n"
    "| Step 3 | `step3_factor_scores_by_grade.png` | Factor scores across G3 bands |\n"
    "| Step 3 | `step3_famd_biplot.png` | FAMD axes with nominal variables |\n"
    "| Step 3 | `step3_cluster_profiles.png` | Cluster z-score profiles |\n"
    "| Step 3 | `step3_tsne_clusters.png` | t-SNE cluster separability |\n"
    "| Step 3 | `step3_silhouette_plot.png` | Per-student cluster cohesion |\n"
    "| Step 3 | `step3_dendrogram.png` | Hierarchical structure and cluster mixing |\n"
    "| Step 4 | `step4_facet_absences_G3.png` | Absences vs G3 by sex and address |\n"
    "| Step 4 | `step4_facet_failures_G3.png` | Failures vs G3 by sex and aspiration |\n"
    "| Step 4 | `step4_parallel_coordinates.png` | Individual profiles by grade band |\n"
    "| Step 4 | `step4_key_numbers.png` | Opening/closing stat panel |\n"
)

(OUT_DIR / "step4_summary.md").write_text("".join(md), encoding="utf-8")
print("  saved: step4_summary.md")
print("\n=== Step 4 complete. ===")
