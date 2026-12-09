# -*- coding: utf-8 -*-
"""
Step 1 — Univariate analysis (5 figures)
========================================
Reads `student_cleaned.csv`, writes PNGs to `plots/` and `results_step1.json`.

fig01  grade distributions G1 / G2 / G3 with the pass threshold
fig02  grade-band composition + pass/fail split
fig03  balance of all 13 binary flags
fig04  12-panel descriptive landscape: 11 ordinal features + age
fig05  the two heavy-tailed count variables: absences and past failures
"""

from __future__ import annotations

import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from vmm import (AMBER, BASELINE, BLUE, FAIL, GRID, INK, INK2, MUTED, ORANGE,
                 ORD_BLUE_4, ORD_BLUE_5, PASS, SEQ_BLUE, SURFACE, VIOLET,
                 WHITE, annotate_bars, ax_headline, fig_headline, load_data,
                 save_fig, write_json, BINARY_FEATURES, ORDINAL_FEATURES)

sys.stdout.reconfigure(encoding="utf-8")
df = load_data()
print(f"Loaded {len(df)} students x {df.shape[1]} columns")

results: dict = {"n": int(len(df))}


# ═══════════════════════════════════════════════════════════════════════════
# fig01 — grade distributions
# ═══════════════════════════════════════════════════════════════════════════
print("fig01 — grade distributions")
grade_series = [("G1", "G1 · 1st period", BLUE),
                ("G2", "G2 · 2nd period", ORANGE),
                ("G3", "G3 · final (target)", VIOLET)]
fig, ax = plt.subplots(figsize=(10.2, 5.6))
bins = np.arange(-0.5, 21.5, 1)
for col, label, color in grade_series:
    data = df[col]
    ax.hist(data, bins=bins, density=True, color=color, alpha=0.14,
            edgecolor="none", zorder=1)
    sns.kdeplot(data, color=color, lw=2.8, bw_adjust=0.75, cut=0, ax=ax,
                label=f"{label}   mean {data.mean():.1f} · median {data.median():.0f}",
                zorder=3)
    ax.axvline(data.mean(), color=color, ls=":", lw=1.4, alpha=0.9, zorder=2)

ax.axvline(10, color=FAIL, lw=2.0, ls="--", zorder=2)
ax.text(9.72, 0.245, "pass mark = 10", color=FAIL, fontsize=9.2,
        fontweight="bold", ha="right", va="top")

stats_txt = ["      mean  median   std   skew"]
for col, _, _ in grade_series:
    d = df[col]
    stats_txt.append(f"{col:>3s}  {d.mean():5.2f}   {d.median():5.0f}   "
                     f"{d.std():4.2f}  {d.skew():+5.2f}")
ax.text(0.015, 0.965, "\n".join(stats_txt), transform=ax.transAxes,
        va="top", ha="left", fontsize=8.4, fontfamily="monospace", color=INK2,
        bbox=dict(boxstyle="round,pad=0.45", fc=WHITE, ec=GRID, lw=1.0))

ax.set_xlim(-0.6, 20.6)
ax.set_ylim(0, 0.27)
ax.set_xlabel("Grade (0–20)")
ax.set_ylabel("Density")
ax.legend(loc="upper right", fontsize=9)
ax_headline(ax, "Final grades are left-skewed and improve slightly over the year",
            f"Means: G1 {df.G1.mean():.1f} → G2 {df.G2.mean():.1f} → "
            f"G3 {df.G3.mean():.1f}.  {(df.G3 >= 10).mean() * 100:.1f}% of "
            f"students reach the pass mark.")
save_fig(fig, "fig01_grades_distribution.png")

results["grades"] = {
    "mean": {c: round(float(df[c].mean()), 2) for c in ["G1", "G2", "G3"]},
    "median": {c: float(df[c].median()) for c in ["G1", "G2", "G3"]},
    "std": {c: round(float(df[c].std()), 2) for c in ["G1", "G2", "G3"]},
    "skew": {c: round(float(df[c].skew()), 2) for c in ["G1", "G2", "G3"]},
}


# ═══════════════════════════════════════════════════════════════════════════
# fig02 — class balance
# ═══════════════════════════════════════════════════════════════════════════
print("fig02 — class balance")
band_labels = ["Fail\n(0–9)", "Sufficient\n(10–11)", "Good\n(12–13)",
               "Very good\n(14–15)", "Excellent\n(16–20)"]
band_counts = pd.cut(df["G3"], bins=[-1, 9, 11, 13, 15, 20],
                     labels=band_labels).value_counts().reindex(band_labels)
band_colors = [FAIL] + ORD_BLUE_4

fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.0, 5.4),
                               gridspec_kw={"width_ratios": [1.6, 1]})
bars = ax1.bar(band_labels, band_counts.values, color=band_colors,
               edgecolor=WHITE, linewidth=1.5, zorder=2)
for bar, value in zip(bars, band_counts.values):
    ax1.annotate(f"{value}\n{value / len(df) * 100:.1f}%",
                 xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                 xytext=(0, 5), textcoords="offset points", ha="center",
                 va="bottom", fontsize=9.2, color=INK, fontweight="bold")
ax1.set_ylabel("Students")
ax1.set_ylim(0, band_counts.max() * 1.27)
ax1.tick_params(axis="x", labelsize=9)
ax1.set_title("Grade-band composition", loc="left")

n_pass = int((df["G3"] >= 10).sum())
n_fail = len(df) - n_pass
pass_pct = n_pass / len(df) * 100
ax2.pie([n_pass, n_fail], colors=[PASS, FAIL], startangle=90,
        counterclock=False,
        wedgeprops=dict(width=0.42, edgecolor=WHITE, linewidth=3),
        labels=[f"Pass\n{n_pass} ({pass_pct:.1f}%)",
                f"Fail\n{n_fail} ({100 - pass_pct:.1f}%)"],
        labeldistance=1.14,
        textprops=dict(fontsize=10, color=INK2, fontweight="bold"))
ax2.text(0, 0.07, f"{pass_pct:.1f}%", ha="center", va="center",
         fontsize=25, fontweight="bold", color=INK)
ax2.text(0, -0.14, "pass rate", ha="center", va="center",
         fontsize=10, color=MUTED)
ax2.set_title("Pass / fail split", loc="left")

fig_headline(fig, "Class balance: most students pass, but few reach the top band",
             "Pass mark is an explicit assumption (G3 ≥ 10 on the Portuguese 0–20 scale). "
             "Accuracy alone is a weak metric on this split.", top=0.82)
save_fig(fig, "fig02_class_balance.png")

results["class_balance"] = {
    "n_pass": n_pass, "n_fail": n_fail,
    "pass_pct": round(pass_pct, 1),
    "bands": {str(k).replace("\n", " "): int(v) for k, v in band_counts.items()},
}


# ═══════════════════════════════════════════════════════════════════════════
# fig03 — binary flag balance
# ═══════════════════════════════════════════════════════════════════════════
print("fig03 — binary flag balance")
rows = []
for col, (c0, c1) in BINARY_FEATURES.items():
    share1 = df[col].mean() * 100
    rows.append((col, c0, c1, 100 - share1, share1))
rows.sort(key=lambda r: r[3], reverse=True)

fig, ax = plt.subplots(figsize=(11.8, 8.0))
y = np.arange(len(rows))[::-1]
for yi, (col, c0, c1, share0, share1) in zip(y, rows):
    ax.barh(yi, share0, color=BLUE, edgecolor=WHITE, linewidth=1.5,
            height=0.68, zorder=2)
    ax.barh(yi, share1, left=share0, color=ORANGE, edgecolor=WHITE,
            linewidth=1.5, height=0.68, zorder=2)
    if share0 >= 9:
        ax.text(share0 / 2, yi, f"{share0:.0f}%", va="center", ha="center",
                fontsize=8.7, color=WHITE, fontweight="bold")
    if share1 >= 9:
        ax.text(share0 + share1 / 2, yi, f"{share1:.0f}%", va="center",
                ha="center", fontsize=8.7, color=WHITE, fontweight="bold")
    else:
        ax.text(100.8, yi, f"{share1:.0f}%", va="center", ha="left",
                fontsize=8.5, color=ORANGE, fontweight="bold")

ax.set_yticks(y)
ax.set_yticklabels([f"{col}  ({c0} | {c1})" for col, c0, c1, _, _ in rows],
                   fontsize=9.2)
ax.set_xlim(0, 108)
ax.set_xticks([0, 25, 50, 75, 100])
ax.set_xticklabels(["0%", "25%", "50%", "75%", "100%"])
ax.set_xlabel("Share of students")
ax.axvline(50, color=INK2, ls="--", lw=1.1, alpha=0.55, zorder=1)
ax.grid(axis="x", color=GRID, lw=0.9)
ax.grid(axis="y", visible=False)
ax.legend(handles=[
    plt.Rectangle((0, 0), 1, 1, fc=BLUE, ec="none", label="Category 0 (left label)"),
    plt.Rectangle((0, 0), 1, 1, fc=ORANGE, ec="none", label="Category 1 (right label)"),
], loc="lower center", bbox_to_anchor=(0.5, -0.145), ncol=2, fontsize=9.5)
ax_headline(ax, "Binary flags run from rare (paid support, 6%) to near-universal (aspiration, 89%)",
            "Strong imbalance on several flags means any model must handle class skew explicitly.")
save_fig(fig, "fig03_binary_balance.png")

results["binary_shares"] = {col: round(float(df[col].mean() * 100), 1)
                            for col in BINARY_FEATURES}


# ═══════════════════════════════════════════════════════════════════════════
# fig04 — ordinal landscape + age
# ═══════════════════════════════════════════════════════════════════════════
print("fig04 — ordinal feature landscape")
panels = [(col, title, labels) for col, (title, labels) in ORDINAL_FEATURES.items()]
age_counts = df["age"].value_counts().sort_index()
panels.append(("age", "Age", [str(v) for v in age_counts.index]))

fig, axes = plt.subplots(3, 4, figsize=(16.4, 11.4))
axes = axes.flatten()
fig.subplots_adjust(hspace=0.70, wspace=0.28)
for ax, (col, title, labels) in zip(axes, panels):
    counts = df[col].value_counts().sort_index()
    shares = counts / counts.sum() * 100
    n_levels = len(counts)
    if col == "age":
        ramp = [SEQ_BLUE[min(len(SEQ_BLUE) - 1, 3 + i)] for i in range(n_levels)]
    else:
        ramp = (ORD_BLUE_4 if n_levels == 4 else ORD_BLUE_5)[:n_levels]
    bars = ax.bar(np.arange(n_levels), shares.values, color=ramp,
                  edgecolor=WHITE, linewidth=1.2, zorder=2)
    for bar, count in zip(bars, counts.values):
        ax.annotate(f"{count}", xy=(bar.get_x() + bar.get_width() / 2,
                                    bar.get_height()),
                    xytext=(0, 2), textcoords="offset points", ha="center",
                    va="bottom", fontsize=7.0, color=MUTED)
    ax.set_xticks(np.arange(n_levels))
    ax.set_xticklabels(labels, fontsize=7.6,
                       rotation=0 if n_levels <= 4 else 30,
                       ha="center" if n_levels <= 4 else "right")
    ax.set_xlim(-0.65, n_levels - 0.35)
    ax.set_ylim(0, shares.max() * 1.26)
    ax.set_ylabel("Share (%)", fontsize=8.8)
    ax.tick_params(axis="y", labelsize=8)
    ax.set_title(title, loc="left", fontsize=10.5, pad=7)
    stat = f"median {df[col].median():g}" if col != "age" else f"mean {df[col].mean():.1f}"
    ax.text(0.98, 0.96, stat, transform=ax.transAxes, ha="right", va="top",
            fontsize=8.0, color=INK2, fontweight="bold")
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.grid(axis="x", visible=False)

fig_headline(fig, "Descriptive landscape — where the cohort's mass sits",
             "Bars are the share of students at each level; the small number above each bar is the raw count. "
             "Light → dark encodes the order of the scale.", top=0.91)
save_fig(fig, "fig04_ordinal_landscape.png")


# ═══════════════════════════════════════════════════════════════════════════
# fig05 — heavy tails: absences + failures
# ═══════════════════════════════════════════════════════════════════════════
print("fig05 — heavy-tailed counts")
fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.2, 5.2))

absences = df["absences"]
counts, bins_, patches = ax1.hist(
    absences, bins=np.arange(-0.5, absences.max() + 1.5, 1),
    color=BLUE, edgecolor=WHITE, linewidth=0.8, zorder=2)
patches[0].set_facecolor(ORANGE)
ax1.axvline(absences.median(), color=INK2, ls="--", lw=1.5,
            label=f"median = {absences.median():.0f}")
ax1.axvline(absences.mean(), color=FAIL, ls=":", lw=1.9,
            label=f"mean = {absences.mean():.1f}")
ax1.set_xlim(-1, 21)
ax1.set_xlabel("Number of absences")
ax1.set_ylabel("Students")
ax1.legend(loc="upper right", fontsize=9)
ax1.text(0.97, 0.70,
         f"{(absences == 0).mean() * 100:.0f}% have zero absences\n"
         f"skewness = {absences.skew():+.2f}\n"
         f"top 5% miss ≥ {np.percentile(absences, 95):.0f} days",
         transform=ax1.transAxes, ha="right", va="top", fontsize=9,
         color=INK2, bbox=dict(boxstyle="round,pad=0.4", fc=WHITE, ec=GRID))
ax1.set_title("Absences — zero-inflated with a long tail", loc="left", fontsize=11)

fail_counts = df["failures"].value_counts().sort_index()
bars = ax2.bar(fail_counts.index.astype(str), fail_counts.values,
               color=ORD_BLUE_4, edgecolor=WHITE, linewidth=1.3, zorder=2)
for bar, value in zip(bars, fail_counts.values):
    ax2.annotate(f"{value}\n{value / len(df) * 100:.1f}%",
                 xy=(bar.get_x() + bar.get_width() / 2, bar.get_height()),
                 xytext=(0, 4), textcoords="offset points", ha="center",
                 va="bottom", fontsize=9.2, color=INK, fontweight="bold")
ax2.set_ylim(0, fail_counts.max() * 1.20)
ax2.set_xlabel("Number of past class failures")
ax2.set_ylabel("Students")
ax2.text(0.97, 0.72,
         f"skewness = {df['failures'].skew():+.2f}\n"
         f"{(df['failures'] == 0).mean() * 100:.0f}% have no failures",
         transform=ax2.transAxes, ha="right", va="top", fontsize=9,
         color=INK2, bbox=dict(boxstyle="round,pad=0.4", fc=WHITE, ec=GRID))
ax2.set_title("Past failures — strongly right-skewed", loc="left", fontsize=11)

fig_headline(fig, "Two count variables drive the heavy tails",
             "Absences are zero-inflated; failures are concentrated at zero but reach 3. "
             "Both need rank-based methods or transformation.", top=0.82)
save_fig(fig, "fig05_heavy_tails.png")

results["absences"] = {
    "mean": round(float(absences.mean()), 2),
    "median": float(absences.median()),
    "max": int(absences.max()),
    "zero_pct": round(float((absences == 0).mean() * 100), 1),
    "p95": float(np.percentile(absences, 95)),
    "skew": round(float(absences.skew()), 2),
}
results["failures"] = {
    "skew": round(float(df["failures"].skew()), 2),
    "counts": {str(k): int(v) for k, v in fail_counts.items()},
}

write_json("results_step1.json", results)
print("Step 1 complete.")
