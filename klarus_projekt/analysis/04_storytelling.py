# -*- coding: utf-8 -*-
"""
Step 4 — Storytelling (1 figure)
================================
fig20  parallel coordinates: individual student profiles across 11 metrics,
       coloured by final-grade band.  This is the single high-impact chart for
       the presentation; the facet grids from the original pipeline were folded
       into the multi-panel driver figures (fig09–fig11), which carry the same
       information without four near-identical scatter panels.
"""

from __future__ import annotations

import sys

import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.collections import LineCollection

from vmm import (FAIL, GRID, INK, INK2, MUTED, ORD_BLUE_5, RANDOM_STATE,
                 SURFACE, WHITE, ax_headline, load_data, save_fig, write_json)

sys.stdout.reconfigure(encoding="utf-8")
df = load_data()
print(f"Loaded {len(df)} students")

BAND_ORDER = ["Fail", "Sufficient", "Good", "Very good", "Excellent"]
BAND_COLORS = [FAIL] + ORD_BLUE_5[1:]
df["grade_band"] = pd.cut(df["G3"], bins=[-1, 9, 11, 13, 15, 20],
                          labels=BAND_ORDER)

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
band_color_map = dict(zip(BAND_ORDER, BAND_COLORS))
for i in sample_idx:
    y = Z.iloc[i].values
    color = band_color_map[df["grade_band"].iloc[i]]
    for j in range(len(METRICS) - 1):
        segments.append([(xs[j], y[j]), (xs[j + 1], y[j + 1])])
        seg_colors.append(color)

fig, ax = plt.subplots(figsize=(15.0, 7.0))
fig.subplots_adjust(bottom=0.24)
lc = LineCollection(segments, colors=seg_colors, linewidths=0.8,
                    alpha=0.10, zorder=1)
ax.add_collection(lc)
for x in xs:
    ax.axvline(x, color=GRID, lw=1.0, zorder=0)
ax.axhline(0, color=INK2, lw=1.1, alpha=0.65, zorder=2)

handles = []
for band, color in zip(BAND_ORDER, BAND_COLORS):
    mask = df["grade_band"] == band
    med = Z.loc[mask, METRICS].median().values
    line, = ax.plot(xs, med, color=color, lw=3.4, marker="o", ms=6.5,
                    markeredgecolor=WHITE, markeredgewidth=1.3,
                    zorder=3, label=f"{band} (n={int(mask.sum())})")
    handles.append(line)

ax.set_xlim(-0.25, len(METRICS) - 0.75)
ax.set_ylim(-4.0, 2.6)
ax.set_xticks(xs)
ax.set_xticklabels([SHORT[m] for m in METRICS], fontsize=9.0)
ax.set_ylabel("Standardized value (z-score)")
ax.grid(axis="y", color=GRID, lw=0.9)
ax.grid(axis="x", visible=False)
ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.13),
          ncol=5, fontsize=9.2, frameon=False)
ax_headline(ax, "Parallel coordinates — 300 individual student profiles",
            "Thin lines are sampled students; thick lines are the median profile per grade band. "
            "All axes are z-scores. For failures, absences and alcohol, higher is worse.")
save_fig(fig, "fig20_parallel_coordinates.png")

write_json("results_step4.json", {
    "n_sampled": int(len(sample_idx)),
    "band_counts": {b: int((df["grade_band"] == b).sum()) for b in BAND_ORDER},
})
print("Step 4 complete.")
