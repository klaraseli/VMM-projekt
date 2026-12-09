# -*- coding: utf-8 -*-
"""
Step 1 (REVISED): Univariate Analysis — insight-led, vibrant plots
==================================================================
Each figure answers a question about distribution shape, skewness or class
balance.  Redundant one-variable bar plots are replaced by compact, annotated
multi-panel summaries.  The old step1_*.png files are removed first so the
folder only contains the current set.

Outputs
-------
step1_grades_distribution.png      G1 / G2 / G3 overlay + KDE + stats
step1_absences_distribution.png    histogram + ECDF, zero-inflation call-out
step1_age_distribution.png         age counts + pass rate with Wilson CIs
step1_target_class_balance.png     grade-band bars + pass/fail donut
step1_binary_feature_balance.png   100% stacked bars for all 13 binary flags
step1_ordinal_feature_grid.png     distribution of all 11 ordinal features
step1_nominal_feature_grid.png     Mjob / Fjob / reason / guardian shares
step1_skewness_profile.png         ranked skewness, transform guidance
"""

import os
import sys
from pathlib import Path

sys.stdout.reconfigure(encoding="utf-8")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats

from viz_style import (
    AQUA, BASELINE, BLUE, FAIL, GRID, INK, INK2, MUTED, ORANGE, PASS,
    ORD_BLUE_4, ORD_BLUE_5, SEQ_BLUE, SERIOUS, SURFACE, WHITE,
    annotate_bars, ax_headline, fig_headline, save_fig, wilson_ci,
)

# ─── config ──────────────────────────────────────────────────────────────────
DATA_FILE = Path(__file__).resolve().parent / "student_cleaned.csv"
OUT_DIR = Path(__file__).resolve().parent
RNG = np.random.default_rng(42)

# ─── delete previous step1 images ────────────────────────────────────────────
old = sorted(f for f in os.listdir(OUT_DIR)
             if f.startswith("step1_") and f.endswith(".png"))
for f in old:
    os.remove(OUT_DIR / f)
print(f"Removed {len(old)} previous step1 PNGs\n")

# ─── load data ───────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_FILE)
print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n")

# reconstructed nominal columns (present as one-hot dummies in the cleaned file)
def nominal_from_dummies(prefix):
    cols = [c for c in df.columns if c.startswith(prefix + "_")]
    return (df[cols].idxmax(axis=1)
            .str.replace(prefix + "_", "", regex=False))


binary_features = {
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

ordinal_features = {
    "Medu": ("Mother's education", ["None", "Primary", "5–9th", "Secondary", "Higher"]),
    "Fedu": ("Father's education", ["None", "Primary", "5–9th", "Secondary", "Higher"]),
    "traveltime": ("Travel time to school", ["<15 m", "15–30 m", "30–60 m", ">1 h"]),
    "studytime": ("Weekly study time", ["<2 h", "2–5 h", "5–10 h", ">10 h"]),
    "failures": ("Past class failures", ["0", "1", "2", "3"]),
    "famrel": ("Family relationship", ["Very bad", "Bad", "Neutral", "Good", "Excellent"]),
    "freetime": ("Free time after school", ["Very low", "Low", "Medium", "High", "Very high"]),
    "goout": ("Going out with friends", ["Very low", "Low", "Medium", "High", "Very high"]),
    "Dalc": ("Workday alcohol", ["Very low", "Low", "Medium", "High", "Very high"]),
    "Walc": ("Weekend alcohol", ["Very low", "Low", "Medium", "High", "Very high"]),
    "health": ("Health status", ["Very bad", "Bad", "Neutral", "Good", "Very good"]),
}

# ═══════════════════════════════════════════════════════════════════════════════
# 1. GRADE DISTRIBUTIONS — one overlay instead of three near-identical plots
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 1. Grade distributions G1 / G2 / G3 ---")
grade_series = [
    ("G1", "G1 · 1st period", BLUE),
    ("G2", "G2 · 2nd period", ORANGE),
    ("G3", "G3 · final (target)", AQUA),
]
fig, ax = plt.subplots(figsize=(9.8, 5.3))
for col, label, color in grade_series:
    data = df[col]
    ax.hist(data, bins=np.arange(-0.5, 21.5, 1), density=True,
            color=color, alpha=0.16, edgecolor="none", zorder=1)
    sns.kdeplot(data, color=color, lw=2.6, bw_adjust=0.75, cut=0,
                ax=ax, label=f"{label}   μ={data.mean():.1f}  med={data.median():.0f}",
                zorder=3)
    ax.axvline(data.mean(), color=color, ls=":", lw=1.2, alpha=0.85, zorder=2)

ax.axvline(10, color=FAIL, lw=1.7, ls="--", alpha=0.95, zorder=2)
ax.text(10.25, 0.018, "pass threshold = 10", color=FAIL,
        fontsize=9, fontweight="bold")

stats_lines = ["        mean  median   std   skew"]
for col, _, _ in grade_series:
    d = df[col]
    stats_lines.append(
        f"{col:>3s}   {d.mean():5.2f}   {d.median():5.0f}  {d.std():5.2f}  {d.skew():+5.2f}"
    )
ax.text(0.015, 0.975, "\n".join(stats_lines), transform=ax.transAxes,
        va="top", ha="left", fontsize=8.4, fontfamily="monospace",
        color=INK2,
        bbox=dict(boxstyle="round,pad=0.45", fc=WHITE, ec=GRID, alpha=0.95))

ax.set_xlim(-0.5, 20.5)
ax.set_ylim(0, 0.26)
ax.set_xlabel("Grade (0–20)")
ax.set_ylabel("Density")
ax.legend(loc="upper right", fontsize=9)
ax_headline(
    ax,
    "Grades rise slightly over the year — G3 is left-skewed",
    "G1 → G2 → G3 means: 11.4 → 11.6 → 11.9.  84.6% of students reach the pass mark.",
)
save_fig(fig, OUT_DIR / "step1_grades_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 2. ABSENCES — zero-inflated, right-skewed
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 2. Absences ---")
absences = df["absences"]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

counts, bins, patches = ax1.hist(
    absences, bins=np.arange(-0.5, absences.max() + 1.5, 1),
    color=BLUE, edgecolor=SURFACE, linewidth=0.6, zorder=2,
)
patches[0].set_facecolor(ORANGE)          # zero absences = the key feature
ax1.axvline(absences.median(), color=INK2, ls="--", lw=1.5,
            label=f"median = {absences.median():.0f}")
ax1.axvline(absences.mean(), color=FAIL, ls=":", lw=1.7,
            label=f"mean = {absences.mean():.1f}")
ax1.set_xlabel("Number of absences")
ax1.set_ylabel("Students")
ax1.set_xlim(-1, absences.max() + 1)
ax1.legend(loc="upper right", fontsize=9)
ax1.text(0.97, 0.72,
         f"{(absences == 0).mean() * 100:.0f}% have zero absences\n"
         f"skewness = {absences.skew():+.2f}",
         transform=ax1.transAxes, ha="right", va="top", fontsize=9,
         color=INK2,
         bbox=dict(boxstyle="round,pad=0.4", fc=WHITE, ec=GRID, alpha=0.95))
ax1.set_title("Count distribution", loc="left", fontsize=11)

x_sorted = np.sort(absences.values)
ecdf = np.arange(1, len(x_sorted) + 1) / len(x_sorted)
ax2.step(x_sorted, ecdf, where="post", color=AQUA, lw=2.6, zorder=3)
ax2.fill_between(x_sorted, 0, ecdf, step="post", color=AQUA, alpha=0.15)
for pct, color in [(50, INK2), (90, ORANGE), (95, FAIL)]:
    q = np.percentile(absences, pct)
    ax2.axhline(pct / 100, color=color, ls=":", lw=1.1, alpha=0.8)
    ax2.plot([q], [pct / 100], "o", color=color, ms=6, zorder=4)
    ax2.annotate(f"{pct}th pct = {q:.0f}", xy=(q, pct / 100),
                 xytext=(6, -10), textcoords="offset points",
                 fontsize=8.5, color=color, fontweight="bold")
ax2.set_xlabel("Number of absences")
ax2.set_ylabel("Cumulative share of students")
ax2.set_xlim(-1, absences.max() + 1)
ax2.set_ylim(0, 1.03)
ax2.set_title("ECDF — how far the tail reaches", loc="left", fontsize=11)

fig_headline(
    fig,
    "Absences are zero-inflated and right-skewed",
    "26% of students miss no school at all; half miss ≤ 2 days, while the top 5% miss ≥ 11.",
    top=0.83,
)
save_fig(fig, OUT_DIR / "step1_absences_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 3. AGE — distribution + pass rate
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 3. Age ---")
age_counts = df["age"].value_counts().sort_index()
age_levels = age_counts.index.tolist()
age_ramp = SEQ_BLUE[4:4 + len(age_levels)]
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.0))

bars = ax1.bar(age_levels, age_counts.values, color=age_ramp,
               edgecolor=SURFACE, linewidth=1.0, zorder=2)
annotate_bars(ax1, bars, age_counts.values, fontsize=8.5)
ax1.set_xticks(age_levels)
ax1.set_xlabel("Age (years)")
ax1.set_ylabel("Students")
ax1.set_ylim(0, age_counts.max() * 1.18)
share_15_18 = df["age"].between(15, 18).mean() * 100
ax1.text(0.97, 0.95, f"{share_15_18:.0f}% are 15–18",
         transform=ax1.transAxes, ha="right", va="top", fontsize=9.5,
         color=INK2, fontweight="bold",
         bbox=dict(boxstyle="round,pad=0.35", fc=WHITE, ec=GRID, alpha=0.95))
ax1.set_title("Age distribution", loc="left", fontsize=11)

# pass rate for 15–19 (20–22 have n ≤ 3, too fragile to plot)
age_focus = [a for a in age_levels if a <= 19 and age_counts[a] >= 5]
pass_rates, lo, hi, ns = [], [], [], []
for a in age_focus:
    sub = df[df["age"] == a]
    k, n = int((sub["G3"] >= 10).sum()), len(sub)
    p = k / n
    l, h = wilson_ci(k, n)
    pass_rates.append(p * 100); lo.append((p - l) * 100)
    hi.append((h - p) * 100); ns.append(n)

ax2.errorbar(age_focus, pass_rates, yerr=[lo, hi], fmt="o-",
             color=BLUE, ecolor=BASELINE, capsize=4,
             lw=2.4, ms=8, zorder=3)
ax2.axhline(df["G3"].ge(10).mean() * 100, color=INK2, ls="--", lw=1.3,
            label=f"overall = {df['G3'].ge(10).mean() * 100:.1f}%")
for a, p, n in zip(age_focus, pass_rates, ns):
    ax2.annotate(f"{p:.0f}%\n(n={n})", xy=(a, p),
                 xytext=(0, 12), textcoords="offset points",
                 ha="center", fontsize=8.3, color=INK2, fontweight="bold")
ax2.set_xticks(age_focus)
ax2.set_xlabel("Age (years)")
ax2.set_ylabel("Pass rate (%)")
ax2.set_ylim(55, 100)
ax2.legend(loc="lower left", fontsize=9)
ax2.set_title("Pass rate by age (Wilson 95% CI)", loc="left", fontsize=11)

fig_headline(
    fig,
    "Students are concentrated at 15–18; pass rates drift down with age",
    "95% of the cohort is 15–18.  Ages 20–22 (n ≤ 3) are omitted from the right panel.",
    top=0.83,
)
save_fig(fig, OUT_DIR / "step1_age_distribution.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 4. TARGET CLASS BALANCE — grade bands + pass/fail split
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 4. Target class balance ---")
band_labels = ["Fail\n(0–9)", "Sufficient\n(10–11)", "Good\n(12–13)",
               "Very good\n(14–15)", "Excellent\n(16–20)"]
band_counts = pd.cut(df["G3"], bins=[-1, 9, 11, 13, 15, 20],
                     labels=band_labels).value_counts().reindex(band_labels)
band_colors = [FAIL] + ORD_BLUE_4

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.6, 5.2),
                               gridspec_kw={"width_ratios": [1.55, 1]})
bars = ax1.bar(band_labels, band_counts.values, color=band_colors,
               edgecolor=SURFACE, linewidth=1.2, zorder=2)
for bar, value in zip(bars, band_counts.values):
    ax1.annotate(f"{value}\n{value / len(df) * 100:.1f}%",
                 xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                 xytext=(0, 4), textcoords="offset points",
                 ha="center", va="bottom", fontsize=9, color=INK2,
                 fontweight="bold")
ax1.set_ylabel("Students")
ax1.set_ylim(0, band_counts.max() * 1.25)
ax1.tick_params(axis="x", labelsize=9)
ax1.set_title("Grade-band composition", loc="left", fontsize=11)

n_pass = int((df["G3"] >= 10).sum())
n_fail = len(df) - n_pass
pass_pct = n_pass / len(df) * 100
ax2.pie([n_pass, n_fail], colors=[PASS, FAIL], startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.40, edgecolor=SURFACE, linewidth=2.5),
        labels=[f"Pass\n{n_pass} ({pass_pct:.1f}%)",
                f"Fail\n{n_fail} ({100 - pass_pct:.1f}%)"],
        labeldistance=1.13,
        textprops=dict(fontsize=9.5, color=INK2, fontweight="bold"))
ax2.text(0, 0.06, f"{pass_pct:.1f}%", ha="center", va="center",
         fontsize=22, fontweight="bold", color=INK)
ax2.text(0, -0.13, "pass rate", ha="center", va="center",
         fontsize=9.5, color=MUTED)
ax2.set_title("Pass / fail split", loc="left", fontsize=11)

fig_headline(
    fig,
    "Class balance: 84.6% pass, but only 12.6% reach the top band",
    "Most students land in the 10–13 range — a useful reminder that accuracy alone is a weak metric here.",
    top=0.83,
)
save_fig(fig, OUT_DIR / "step1_target_class_balance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 5. BINARY FEATURES — one compact balance chart for all 13 flags
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 5. Binary feature balance ---")
rows = []
for col, (c0, c1) in binary_features.items():
    share1 = df[col].mean() * 100
    rows.append((col, c0, c1, share1, len(df)))
rows.sort(key=lambda r: r[3], reverse=True)

fig, ax = plt.subplots(figsize=(11.6, 8.2))
y = np.arange(len(rows))[::-1]
for yi, (col, c0, c1, share1, n) in zip(y, rows):
    share0 = 100 - share1
    ax.barh(yi, share0, color=BLUE, edgecolor=SURFACE, linewidth=1.4,
            height=0.66, zorder=2)
    ax.barh(yi, share1, left=share0, color=ORANGE, edgecolor=SURFACE,
            linewidth=1.4, height=0.66, zorder=2)
    if share0 >= 9:
        ax.text(share0 / 2, yi, f"{share0:.0f}%", va="center", ha="center",
                fontsize=8.5, color=WHITE, fontweight="bold")
    if share1 >= 9:
        ax.text(share0 + share1 / 2, yi, f"{share1:.0f}%", va="center",
                ha="center", fontsize=8.5,
                color=INK if share1 > 55 else WHITE, fontweight="bold")
    else:
        ax.text(share0 - 1.5, yi, f"{share1:.0f}%", va="center",
                ha="right", fontsize=8.5, color=WHITE, fontweight="bold")
    ax.text(103.5, yi, f"n={n}", va="center", ha="left",
            fontsize=7.8, color=MUTED)

ax.set_yticks(y)
ax.set_yticklabels([f"{col}  ({c0} | {c1})" for col, c0, c1, _, _ in rows],
                   fontsize=9)
ax.set_xlim(0, 112)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Share of students")
ax.axvline(50, color=INK2, ls="--", lw=1.1, alpha=0.6, zorder=1)
ax.grid(axis="x", color=GRID, lw=0.8, alpha=0.9)
ax.grid(axis="y", visible=False)
ax.legend(handles=[
    plt.Rectangle((0, 0), 1, 1, fc=BLUE, ec="none", label="Category 0 (left label)"),
    plt.Rectangle((0, 0), 1, 1, fc=ORANGE, ec="none", label="Category 1 (right label)"),
], loc="lower center", bbox_to_anchor=(0.5, -0.12), ncol=2, fontsize=9)
ax_headline(
    ax,
    "Binary feature balance — from 6% (paid support) to 90% (higher-ed aspiration)",
    "Many flags are highly imbalanced; any model must handle that class skew explicitly.",
)
save_fig(fig, OUT_DIR / "step1_binary_feature_balance.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 6. ORDINAL FEATURES — 11 panels, one figure
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 6. Ordinal feature grid ---")
fig, axes = plt.subplots(3, 4, figsize=(16.0, 11.0))
axes = axes.flatten()
fig.subplots_adjust(hspace=0.62, wspace=0.26)
for ax, (col, (title, labels)) in zip(axes, ordinal_features.items()):
    counts = df[col].value_counts().sort_index()
    shares = counts / counts.sum() * 100
    n_levels = len(counts)
    ramp = (ORD_BLUE_4 if n_levels == 4 else ORD_BLUE_5)[:n_levels]
    bars = ax.bar(np.arange(n_levels), shares.values, color=ramp,
                  edgecolor=SURFACE, linewidth=1.0, zorder=2)
    for bar, count, share in zip(bars, counts.values, shares.values):
        ax.annotate(f"{count}", xy=(bar.get_x() + bar.get_width() / 2,
                                    bar.get_height()),
                    xytext=(0, 2), textcoords="offset points",
                    ha="center", va="bottom", fontsize=7.0, color=MUTED)
    ax.set_xticks(np.arange(n_levels))
    ax.set_xticklabels(labels, fontsize=7.4,
                       rotation=0 if n_levels <= 4 else 28,
                       ha="center" if n_levels <= 4 else "right")
    ax.set_xlim(-0.65, n_levels - 0.35)
    ax.set_ylim(0, shares.max() * 1.26)
    ax.set_ylabel("Share (%)", fontsize=8.5)
    ax.tick_params(axis="y", labelsize=7.5)
    ax.set_title(title, loc="left", fontsize=10, pad=6)
    ax.text(0.98, 0.96, f"median = {df[col].median():g}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=7.6, color=INK2, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.7)
    ax.grid(axis="x", visible=False)

for ax in axes[len(ordinal_features):]:
    ax.set_visible(False)

fig_headline(
    fig,
    "Ordinal features — where the mass sits",
    "Bars show the share of students at each level; the number above each bar is the raw count. "
    "Light → dark encodes the level order.",
    top=0.90,
)
save_fig(fig, OUT_DIR / "step1_ordinal_feature_grid.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 7. NOMINAL FEATURES — Mjob / Fjob / reason / guardian
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 7. Nominal feature grid ---")
nominal_cols = {
    "Mjob": "Mother's job",
    "Fjob": "Father's job",
    "reason": "Reason for choosing school",
    "guardian": "Guardian",
}
fig, axes = plt.subplots(2, 2, figsize=(13.2, 8.2))
fig.subplots_adjust(hspace=0.42, wspace=0.30)
for i, (ax, (prefix, title)) in enumerate(zip(axes.flatten(), nominal_cols.items())):
    series = nominal_from_dummies(prefix)
    counts = series.value_counts()
    pct = counts / counts.sum() * 100
    ypos = np.arange(len(counts))[::-1]
    bars = ax.barh(ypos, counts.values, color=BLUE, edgecolor=SURFACE,
                   linewidth=1.2, height=0.64, zorder=2)
    for yi, (bar, value, share) in zip(ypos, zip(bars, counts.values, pct.values)):
        ax.text(value + counts.max() * 0.015, yi, f"{value}  ({share:.1f}%)",
                va="center", ha="left", fontsize=8.6, color=INK2,
                fontweight="bold")
    ax.set_yticks(ypos)
    ax.set_yticklabels(counts.index, fontsize=9)
    ax.set_xlim(0, counts.max() * 1.40)
    if i >= 2:
        ax.set_xlabel("Students")
    ax.set_title(f"{title}  (n={len(series)})", loc="left", fontsize=10.5)
    ax.grid(axis="x", color=GRID, lw=0.7)
    ax.grid(axis="y", visible=False)

fig_headline(
    fig,
    "Nominal features — 'other' dominates both parents' job categories",
    "Job categories are uneven (Fjob 'other' = 57%), which makes one-hot columns sparse and collinear.",
    top=0.86,
)
save_fig(fig, OUT_DIR / "step1_nominal_feature_grid.png")


# ═══════════════════════════════════════════════════════════════════════════════
# 8. SKEWNESS PROFILE — which features need a transform
# ═══════════════════════════════════════════════════════════════════════════════
print("--- 8. Skewness profile ---")
skew_cols = ["age", "absences", "Medu", "Fedu", "traveltime", "studytime",
             "failures", "famrel", "freetime", "goout", "Dalc", "Walc",
             "health", "G1", "G2", "G3"]
skews = df[skew_cols].skew().sort_values()

fig, ax = plt.subplots(figsize=(9.6, 7.6))
colors = [FAIL if abs(v) > 1 else (SERIOUS if abs(v) > 0.5 else BLUE)
          for v in skews.values]
y = np.arange(len(skews))
bars = ax.barh(y, skews.values, color=colors, edgecolor=SURFACE,
               linewidth=1.0, height=0.66, zorder=2)
for yi, value in zip(y, skews.values):
    offset = 0.04 if value >= 0 else -0.04
    ax.text(value + offset, yi, f"{value:+.2f}", va="center",
            ha="left" if value >= 0 else "right", fontsize=8.5,
            color=INK2, fontweight="bold")
ax.set_yticks(y)
ax.set_yticklabels(skews.index, fontsize=9)
ax.axvline(0, color=INK2, lw=1.0)
for threshold in (-1, -0.5, 0.5, 1):
    ax.axvline(threshold, color=GRID if abs(threshold) == 0.5 else BASELINE,
               ls="--", lw=1.0, zorder=1)
ax.set_xlim(min(-1.8, skews.min() - 0.4), max(1.8, skews.max() + 0.4))
ax.set_xlabel("Skewness")
ax.grid(axis="x", color=GRID, lw=0.8)
ax.grid(axis="y", visible=False)
ax.legend(handles=[
    plt.Rectangle((0, 0), 1, 1, fc=FAIL, ec="none", label="|skew| > 1 — transform likely useful"),
    plt.Rectangle((0, 0), 1, 1, fc=SERIOUS, ec="none", label="0.5 < |skew| ≤ 1 — moderate"),
    plt.Rectangle((0, 0), 1, 1, fc=BLUE, ec="none", label="|skew| ≤ 0.5 — roughly symmetric"),
], loc="lower right", fontsize=8.4)
ax_headline(
    ax,
    "Skewness profile — failures and absences are the heavy tails",
    "failures (+3.09), absences (+2.40) and Dalc (+2.14) are strongly right-skewed; G3 (−0.91) is mildly left-skewed.",
)
save_fig(fig, OUT_DIR / "step1_skewness_profile.png")


# ═══════════════════════════════════════════════════════════════════════════════
# WRITTEN SUMMARY
# ═══════════════════════════════════════════════════════════════════════════════
print("\n" + "=" * 78)
print("STEP 1 — DISTRIBUTION SUMMARY")
print("=" * 78)
print(f"  Cohort: {len(df)} students")
print(f"  Grades: G1 mean {df.G1.mean():.2f} (skew {df.G1.skew():+.2f}), "
      f"G2 {df.G2.mean():.2f} ({df.G2.skew():+.2f}), "
      f"G3 {df.G3.mean():.2f} ({df.G3.skew():+.2f})")
print(f"  Pass rate (G3 ≥ 10): {(df.G3 >= 10).mean() * 100:.1f}%  "
      f"({int((df.G3 >= 10).sum())}/{len(df)})")
print(f"  Absences: median {df.absences.median():.0f}, mean {df.absences.mean():.1f}, "
      f"max {df.absences.max()}, {(df.absences == 0).mean() * 100:.0f}% zero")
print(f"  Age: 15–18 covers {df.age.between(15, 18).mean() * 100:.1f}% of students")
print(f"  Most imbalanced binary flags: "
      + ", ".join(f"{c}={df[c].mean()*100:.0f}% yes"
                  for c in ["paid", "schoolsup", "higher", "internet"]))
print("=" * 78)
