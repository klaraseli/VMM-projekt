# -*- coding: utf-8 -*-
"""
Step 2 — Bivariate analysis (8 figures)
=======================================
fig06  clustered Pearson correlation heatmap
fig07  ranked Spearman association with G3
fig08  grade progression: G1/G2 → G3 with regression
fig09  academic drivers: past failures, study time, higher-ed aspiration
fig10  socioeconomic gradient: mother's and father's education
fig11  lifestyle and risk: absences, going out, workday and weekend alcohol
fig12  pass-rate gaps for every binary flag (dumbbell + Wilson CI)
fig13  grade trajectories G1 → G2 → G3 by group
"""

from __future__ import annotations

import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import leaves_list, linkage
from scipy.spatial.distance import squareform

from vmm import (BASELINE, BLUE, DIVERGING, FAIL, GREEN, GRID, INK, INK2,
                 MUTED, ORANGE, ORD_BLUE_4, ORD_BLUE_5, PASS, SEQ_CMAP,
                 SURFACE, WHITE, ax_headline, fig_headline,
                 kruskal_epsilon_sq, load_data, p_stars, recolor_heatmap_text,
                 save_fig, wilson_ci, write_json, BINARY_FEATURES)

sys.stdout.reconfigure(encoding="utf-8")
df = load_data()
OHE_PREFIXES = ("Mjob_", "Fjob_", "reason_", "guardian_")
OHE_COLS = [c for c in df.columns if c.startswith(OHE_PREFIXES)]
NUM_CORE = [c for c in df.columns if c not in OHE_COLS + ["Pass"]]
PASS_RATE = df["Pass"].mean() * 100
print(f"Loaded {len(df)} students; {len(NUM_CORE)} numeric core variables")


def clustered_order(corr):
    dist = 1 - corr.abs().values
    np.fill_diagonal(dist, 0)
    dist = (dist + dist.T) / 2
    link = linkage(squareform(dist, checks=False), method="average")
    return list(corr.index[leaves_list(link)])


def violin_g3(ax, col, order, palette, labels, ylabel="Final grade (G3)",
              threshold=10, ylim=(-0.5, 20.5), show_epsilon=True):
    """Violin + student strip + median labels + Kruskal-Wallis effect size."""
    sns.violinplot(data=df, x=col, y="G3", order=order, hue=col,
                   palette=palette, inner="quart", cut=0, linewidth=1.1,
                   legend=False, saturation=1.0, density_norm="width",
                   dodge=False, ax=ax)
    sns.stripplot(data=df, x=col, y="G3", order=order, color=INK,
                  alpha=0.16, size=2.4, jitter=0.22, ax=ax, zorder=1)
    medians = df.groupby(col)["G3"].median().reindex(order)
    for i, value in enumerate(medians.values):
        if pd.notna(value):
            ax.text(i, value + 0.45, f"{value:g}", ha="center", va="bottom",
                    fontsize=8.8, color=INK, fontweight="bold")
    groups = [df.loc[df[col] == v, "G3"].dropna().values for v in order]
    h, p, eps = kruskal_epsilon_sq(groups)
    if show_epsilon and pd.notna(p):
        ax.text(0.02, 0.97, f"Kruskal–Wallis p={p:.2g} {p_stars(p)}\nε² = {eps:.3f}",
                transform=ax.transAxes, va="top", fontsize=8.2, color=INK2,
                bbox=dict(boxstyle="round,pad=0.32", fc=WHITE, ec=GRID, lw=1.0))
    ax.set_xticks(np.arange(len(order)))
    ax.set_xticklabels(labels, fontsize=8.7)
    ax.set_xlabel("")
    ax.set_ylabel(ylabel)
    if threshold is not None:
        ax.axhline(threshold, color=FAIL, ls=":", lw=1.3, alpha=0.85)
    ax.set_ylim(*ylim)
    ax.grid(axis="y", color=GRID, lw=0.9)
    ax.grid(axis="x", visible=False)
    return p, eps


# ═══════════════════════════════════════════════════════════════════════════
# fig06 — clustered Pearson correlation heatmap
# ═══════════════════════════════════════════════════════════════════════════
print("fig06 — correlation heatmap")
pearson = df[NUM_CORE].corr(method="pearson")
spearman = df[NUM_CORE].corr(method="spearman")
order = clustered_order(pearson)
order = [c for c in order if c != "G3"] + ["G3"]
p_mat = pearson.loc[order, order]
mask = np.triu(np.ones_like(p_mat, dtype=bool), k=1)
n_var = len(order)

fig, ax = plt.subplots(figsize=(15.8, 13.0))
sns.heatmap(p_mat, mask=mask, annot=True, fmt=".2f",
            annot_kws={"size": 6.4},
            cmap=DIVERGING, center=0, vmin=-1, vmax=1,
            linewidths=0.5, linecolor=WHITE, square=True, ax=ax,
            cbar_kws={"shrink": 0.56, "label": "Pearson r", "pad": 0.012})
ax.tick_params(axis="x", rotation=45, labelsize=8.4)
ax.tick_params(axis="y", rotation=0, labelsize=8.4)
ax.axhspan(n_var - 1, n_var, color=INK, alpha=0.06, zorder=0)
ax.axhline(n_var - 1, color=INK, lw=1.8, zorder=4)
ax.axvline(n_var - 1, color=INK, lw=1.8, zorder=4)
for label in ax.get_xticklabels() + ax.get_yticklabels():
    if label.get_text() == "G3":
        label.set_fontweight("bold")
        label.set_color(INK)
recolor_heatmap_text(ax, dark_threshold=0.42)
ax.set_title("Pearson correlation matrix — features seriated so related blocks touch",
             loc="left", pad=42)
ax.text(0.0, 1.032,
        f"G1–G2 = {pearson.loc['G1', 'G2']:.2f}, G2–G3 = {pearson.loc['G2', 'G3']:.2f}; "
        f"Medu–Fedu = {pearson.loc['Medu', 'Fedu']:.2f}, Dalc–Walc = {pearson.loc['Dalc', 'Walc']:.2f}. "
        "The G3 row/column is highlighted.",
        transform=ax.transAxes, fontsize=9.6, color=INK2, ha="left", va="bottom")
save_fig(fig, "fig06_correlation_heatmap.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig07 — ranked Spearman association with G3
# ═══════════════════════════════════════════════════════════════════════════
print("fig07 — ranked association with G3")
rank_features = [c for c in NUM_CORE if c not in ("G1", "G2", "G3")]
rows = []
for col in rank_features:
    rho, pval = stats.spearmanr(df[col], df["G3"])
    rows.append((col, rho, pval))
assoc = pd.DataFrame(rows, columns=["feature", "rho", "p"]).sort_values("rho")

fig, ax = plt.subplots(figsize=(10.0, 9.6))
colors = [BLUE if v >= 0 else FAIL for v in assoc["rho"]]
y = np.arange(len(assoc))
ax.barh(y, assoc["rho"], color=colors, edgecolor=WHITE, linewidth=0.8,
        height=0.70, zorder=2)
for yi, (value, pval) in zip(y, zip(assoc["rho"], assoc["p"])):
    offset = 0.007 if value >= 0 else -0.007
    ax.text(value + offset, yi, f"{value:+.2f} {p_stars(pval)}",
            va="center", ha="left" if value >= 0 else "right",
            fontsize=8.3, color=INK2, fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(assoc["feature"], fontsize=9.4)
ax.axvline(0, color=INK2, lw=1.1)
r_crit = stats.norm.ppf(0.975) / np.sqrt(len(df) - 1)
for crit in (-r_crit, r_crit):
    ax.axvline(crit, color=BASELINE, ls="--", lw=1.0, zorder=1)
ax.set_xlim(-0.56, 0.45)
ax.set_xlabel("Spearman ρ with final grade (G3)")
ax.grid(axis="x", color=GRID, lw=0.9)
ax.grid(axis="y", visible=False)
top = assoc.reindex(assoc["rho"].abs().sort_values(ascending=False).index).head(4)
top_txt = ", ".join(f"{r.feature} ({r.rho:+.2f})" for r in top.itertuples())
ax_headline(ax, "What moves the final grade — ranked associations",
            f"G1 and G2 are excluded to avoid grade leakage. Strongest: {top_txt}. "
            f"Dashed lines mark the |ρ| needed for p < .05 (n={len(df)}).")
save_fig(fig, "fig07_g3_association_ranking.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig08 — grade progression
# ═══════════════════════════════════════════════════════════════════════════
print("fig08 — grade progression")
fig, axes = plt.subplots(1, 2, figsize=(13.2, 5.7))
for ax, xcol in zip(axes, ["G1", "G2"]):
    r = stats.pearsonr(df[xcol], df["G3"]).statistic
    rho = stats.spearmanr(df[xcol], df["G3"]).statistic
    hb = ax.hexbin(df[xcol], df["G3"], gridsize=18, cmap=SEQ_CMAP,
                   mincnt=1, linewidths=0.25, extent=(0, 20, 0, 20))
    fig.colorbar(hb, ax=ax, label="Students", shrink=0.85)
    ax.plot([0, 20], [0, 20], color=MUTED, ls="--", lw=1.3, label="y = x")
    m, b = np.polyfit(df[xcol], df["G3"], 1)
    xr = np.linspace(0, 20, 100)
    ax.plot(xr, m * xr + b, color=ORANGE, lw=2.8,
            label=f"fit: y = {m:.2f}x + {b:.1f}")
    ax.axhline(10, color=FAIL, ls=":", lw=1.4, alpha=0.85, label="pass mark")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_xlabel(xcol)
    ax.set_ylabel("Final grade (G3)")
    ax.set_title(f"{xcol} → G3   r = {r:.3f}   ρ = {rho:.3f}   r² = {r * r:.3f}",
                 loc="left", fontsize=11)
    ax.legend(loc="upper left", fontsize=8.4)
fig_headline(fig, "The final grade is almost a continuation of earlier marks",
             "G2 alone explains about 85% of G3 variance. The regression line sits just above y = x, "
             "so most students improve slightly.", top=0.83)
save_fig(fig, "fig08_grade_progression.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig09 — academic drivers
# ═══════════════════════════════════════════════════════════════════════════
print("fig09 — academic drivers")
fig, axes = plt.subplots(1, 3, figsize=(15.6, 5.6), sharey=True)
fail_order = [0, 1, 2, 3]
p_fail, eps_fail = violin_g3(
    axes[0], "failures", fail_order, ORD_BLUE_4,
    [f"{v}\n(n={(df['failures'] == v).sum()})" for v in fail_order])
axes[0].set_xlabel("Past class failures")
axes[0].set_title("Past failures", loc="left", fontsize=11)

p_st, eps_st = violin_g3(
    axes[1], "studytime", [1, 2, 3, 4], ORD_BLUE_4,
    [f"{lab}\n(n={(df['studytime'] == v).sum()})"
     for v, lab in zip([1, 2, 3, 4], ["<2 h", "2–5 h", "5–10 h", ">10 h"])])
axes[1].set_xlabel("Weekly study time")
axes[1].set_title("Study time", loc="left", fontsize=11)

p_hi, eps_hi = violin_g3(
    axes[2], "higher", [0, 1], {0: FAIL, 1: PASS},
    [f"No aspiration\n(n={(df['higher'] == 0).sum()})",
     f"Aspires to higher ed\n(n={(df['higher'] == 1).sum()})"])
axes[2].set_xlabel("Higher-education aspiration")
axes[2].set_title("Higher-ed aspiration", loc="left", fontsize=11)

fig_headline(fig, "Three academic drivers separate the final grade",
             f"Past failures are the strongest background signal (ε² = {eps_fail:.3f}); "
             f"study time is weaker (ε² = {eps_st:.3f}); higher-ed aspiration shows the largest "
             f"binary grade gap (ε² = {eps_hi:.3f}).", top=0.82)
save_fig(fig, "fig09_academic_drivers.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig10 — parental education
# ═══════════════════════════════════════════════════════════════════════════
print("fig10 — parental education")
edu_labels = {0: "None", 1: "Primary", 2: "5–9th", 3: "Secondary", 4: "Higher"}
fig, axes = plt.subplots(1, 2, figsize=(13.6, 5.6), sharey=True)
for ax, col, title in zip(axes, ["Medu", "Fedu"],
                          ["Mother's education", "Father's education"]):
    order_edu = sorted(df[col].unique())
    p, eps = violin_g3(
        ax, col, order_edu, ORD_BLUE_5,
        [f"{edu_labels[v]}\n(n={(df[col] == v).sum()})" for v in order_edu])
    ax.set_xlabel("Education level")
    ax.set_title(f"{title}  (ε² = {eps:.3f})", loc="left", fontsize=10.6)
fig_headline(fig, "Parental education shows a clear, though moderate, gradient",
             f"Mother's education is the stronger of the two "
             f"(ρ = {stats.spearmanr(df['Medu'], df['G3']).statistic:.2f} vs "
             f"{stats.spearmanr(df['Fedu'], df['G3']).statistic:.2f}). "
             "The step is concentrated between primary and secondary/higher.", top=0.82)
save_fig(fig, "fig10_parental_education.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig11 — lifestyle / risk
# ═══════════════════════════════════════════════════════════════════════════
print("fig11 — lifestyle and risk")
df["abs_band"] = pd.cut(df["absences"], bins=[-0.5, 0.5, 2.5, 5.5, 10.5, 32.5],
                        labels=["0", "1–2", "3–5", "6–10", "11+"])
abs_labels = ["0", "1–2", "3–5", "6–10", "11+"]
fig, axes = plt.subplots(1, 4, figsize=(17.4, 5.6), sharey=True)

p_abs, eps_abs = violin_g3(
    axes[0], "abs_band", abs_labels, ORD_BLUE_5,
    [f"{lab}\n(n={(df['abs_band'] == lab).sum()})" for lab in abs_labels])
axes[0].set_xlabel("Absence band (days)")
axes[0].set_title("Absences", loc="left", fontsize=10.8)

p_go, eps_go = violin_g3(
    axes[1], "goout", [1, 2, 3, 4, 5], ORD_BLUE_5,
    [f"{v}\n(n={(df['goout'] == v).sum()})" for v in [1, 2, 3, 4, 5]])
axes[1].set_xlabel("1 = very low → 5 = very high")
axes[1].set_title("Going out", loc="left", fontsize=10.8)

p_d, eps_d = violin_g3(
    axes[2], "Dalc", [1, 2, 3, 4, 5], ORD_BLUE_5,
    [f"{v}\n(n={(df['Dalc'] == v).sum()})" for v in [1, 2, 3, 4, 5]])
axes[2].set_xlabel("1 = very low → 5 = very high")
axes[2].set_title("Workday alcohol", loc="left", fontsize=10.8)

p_w, eps_w = violin_g3(
    axes[3], "Walc", [1, 2, 3, 4, 5], ORD_BLUE_5,
    [f"{v}\n(n={(df['Walc'] == v).sum()})" for v in [1, 2, 3, 4, 5]])
axes[3].set_xlabel("1 = very low → 5 = very high")
axes[3].set_title("Weekend alcohol", loc="left", fontsize=10.8)

band0 = df.loc[df["abs_band"] == "0", "G3"].mean()
band11 = df.loc[df["abs_band"] == "11+", "G3"].mean()
fig_headline(fig, "Absence and lifestyle effects are real but modest",
             f"Whole-range associations are weak (absences ρ = "
             f"{stats.spearmanr(df['absences'], df['G3']).statistic:+.2f}), yet the 11+ absence "
             f"band averages {band11:.1f} vs {band0:.1f} for zero absences. "
             f"Going out has the largest lifestyle ε² ({eps_go:.3f}).", top=0.82)
save_fig(fig, "fig11_lifestyle_risk.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig12 — binary pass-rate gaps
# ═══════════════════════════════════════════════════════════════════════════
print("fig12 — binary pass-rate gaps")
gap_rows = []
for col, (c0, c1) in BINARY_FEATURES.items():
    g0 = df.loc[df[col] == 0, "Pass"]
    g1 = df.loc[df[col] == 1, "Pass"]
    p0, p1 = g0.mean() * 100, g1.mean() * 100
    l0, h0 = wilson_ci(int(g0.sum()), len(g0))
    l1, h1 = wilson_ci(int(g1.sum()), len(g1))
    gap_rows.append((col, c0, c1, p0, p1, l0, l1, h0, h1, len(g0), len(g1)))
gaps = pd.DataFrame(gap_rows, columns=[
    "feature", "c0", "c1", "p0", "p1", "l0", "l1", "h0", "h1", "n0", "n1"])
gaps["gap"] = gaps["p1"] - gaps["p0"]
gaps = gaps.reindex(gaps["gap"].abs().sort_values(ascending=False).index)

fig, ax = plt.subplots(figsize=(12.0, 7.8))
y = np.arange(len(gaps))[::-1]
for yi, row in zip(y, gaps.itertuples()):
    ax.plot([row.p0, row.p1], [yi, yi], color=GRID, lw=4.5,
            solid_capstyle="round", zorder=1)
    ax.errorbar(row.p0, yi, xerr=[[row.p0 - row.l0 * 100],
                                  [row.h0 * 100 - row.p0]],
                fmt="o", color=BLUE, ms=9.5, capsize=3, lw=1.5, zorder=3)
    ax.errorbar(row.p1, yi, xerr=[[row.p1 - row.l1 * 100],
                                  [row.h1 * 100 - row.p1]],
                fmt="o", color=ORANGE, ms=9.5, capsize=3, lw=1.5, zorder=3)
    sign = "+" if row.gap >= 0 else "−"
    ax.text(106.5, yi, f"{sign}{abs(row.gap):.0f} pp", va="center", ha="left",
            fontsize=8.8, color=INK, fontweight="bold")
ax.axvline(PASS_RATE, color=INK2, ls="--", lw=1.3,
           label=f"overall pass rate = {PASS_RATE:.1f}%")
ax.set_yticks(y)
ax.set_yticklabels([f"{r.feature}  ({r.c0} → {r.c1})" for r in gaps.itertuples()],
                   fontsize=9.3)
ax.set_xlim(35, 113)
ax.set_xticks([40, 60, 80, 100])
ax.set_xticklabels(["40%", "60%", "80%", "100%"])
ax.set_xlabel("Pass rate (%)")
ax.grid(axis="x", color=GRID, lw=0.9)
ax.grid(axis="y", visible=False)
ax.legend(handles=[
    plt.Line2D([], [], marker="o", ls="", color=BLUE, ms=9, label="Category 0"),
    plt.Line2D([], [], marker="o", ls="", color=ORANGE, ms=9, label="Category 1"),
    plt.Line2D([], [], color=INK2, ls="--", label=f"Overall ({PASS_RATE:.1f}%)"),
], loc="lower center", bbox_to_anchor=(0.5, -0.135), ncol=3, fontsize=9)
ax.set_ylim(-0.8, len(gaps) - 0.2)
top2 = gaps.head(2)
ax_headline(ax, "Pass-rate gaps across binary features",
            f"{top2.iloc[0].feature.capitalize()} ({top2.iloc[0].gap:+.0f} pp) and "
            f"{top2.iloc[1].feature.capitalize()} ({top2.iloc[1].gap:+.0f} pp) dwarf the rest. "
            "Whiskers are Wilson 95% CIs.")
save_fig(fig, "fig12_binary_passrate_gaps.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig13 — grade trajectories
# ═══════════════════════════════════════════════════════════════════════════
print("fig13 — grade trajectories")
traj_groups = [
    ("failures", {0: "0 failures", 1: "1", 2: "2", 3: "3"}, ORD_BLUE_4,
     "Past failures"),
    ("studytime", {1: "<2 h", 2: "2–5 h", 3: "5–10 h", 4: ">10 h"},
     ORD_BLUE_4, "Study time"),
    ("Medu", {0: "None", 1: "Primary", 2: "5–9th", 3: "Secondary", 4: "Higher"},
     ORD_BLUE_5, "Mother's education"),
    ("higher", {0: "No aspiration", 1: "Aspires"}, [FAIL, PASS],
     "Higher-ed aspiration"),
]
fig, axes = plt.subplots(2, 2, figsize=(13.8, 9.2))
for ax, (col, lmap, palette, title) in zip(axes.flatten(), traj_groups):
    for (value, label), color in zip(lmap.items(), palette):
        sub = df[df[col] == value]
        if len(sub) == 0:
            continue
        meds = [sub["G1"].median(), sub["G2"].median(), sub["G3"].median()]
        ax.plot([1, 2, 3], meds, marker="o", lw=2.6, color=color, ms=8,
                markeredgecolor=WHITE, markeredgewidth=1.4,
                label=f"{label} (n={len(sub)}) · G3={meds[-1]:.0f}")
    ax.set_xticks([1, 2, 3])
    ax.set_xticklabels(["G1", "G2", "G3"])
    ax.set_xlim(0.85, 3.25)
    ax.set_ylim(5, 18)
    ax.axhline(10, color=FAIL, ls=":", lw=1.2, alpha=0.75)
    ax.set_ylabel("Median grade")
    ax.set_title(title, loc="left", fontsize=10.8)
    ax.legend(fontsize=7.4, loc="upper left")
fig_headline(fig, "Grade gaps are present from the first period and persist to the end",
             "Median G1 → G2 → G3 for each group. The final grade mostly amplifies differences "
             "that already exist in G1; it does not create them.", top=0.88)
save_fig(fig, "fig13_grade_trajectory.png")


# ═══════════════════════════════════════════════════════════════════════════
# saved numbers for the report
# ═══════════════════════════════════════════════════════════════════════════
results = {
    "pass_rate": round(float(PASS_RATE), 1),
    "pearson_g3": {c: round(float(pearson.loc[c, "G3"]), 3) for c in ["G1", "G2"]},
    "spearman_g3": {c: round(float(spearman.loc[c, "G3"]), 3) for c in ["G1", "G2"]},
    "associations": [
        {"feature": r.feature, "rho": round(float(r.rho), 3), "p": float(r.p)}
        for r in assoc.itertuples()
    ],
    "association_top": [
        {"feature": r.feature, "rho": round(float(r.rho), 3), "p": float(r.p)}
        for r in assoc.reindex(assoc["rho"].abs().sort_values(ascending=False).index)
        .head(8).itertuples()
    ],
    "binary_gaps": [
        {"feature": r.feature, "p0": round(float(r.p0), 1),
         "p1": round(float(r.p1), 1), "gap": round(float(r.gap), 1),
         "n0": int(r.n0), "n1": int(r.n1)}
        for r in gaps.itertuples()
    ],
    "eps_academic": {"failures": round(float(eps_fail), 3),
                     "studytime": round(float(eps_st), 3),
                     "higher": round(float(eps_hi), 3)},
    "eps_lifestyle": {"absences_band": round(float(eps_abs), 3),
                      "goout": round(float(eps_go), 3),
                      "Dalc": round(float(eps_d), 3),
                      "Walc": round(float(eps_w), 3)},
    "absence_band_means": {
        lab: round(float(df.loc[df["abs_band"] == lab, "G3"].mean()), 2)
        for lab in abs_labels
    },
    "parental_rho": {
        "Medu": round(float(stats.spearmanr(df["Medu"], df["G3"]).statistic), 3),
        "Fedu": round(float(stats.spearmanr(df["Fedu"], df["G3"]).statistic), 3),
    },
}
write_json("results_step2.json", results)
print("Step 2 complete.")
