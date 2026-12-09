# -*- coding: utf-8 -*-
"""
Step 1: Univariate Analysis
============================
- Histograms with KDE for continuous numerical features
- Bar plots for ordinal + binary categorical variables
- Saves all plots as PNG files
"""

import matplotlib
matplotlib.use("Agg")  # non-interactive backend, no display needed

import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd
import numpy as np
from pathlib import Path

# ─── config ──────────────────────────────────────────────────────────────────
DATA_FILE = Path(__file__).resolve().parent / "student_cleaned.csv"
OUT_DIR = Path(__file__).resolve().parent   # save PNGs next to this script

PALETTE_HIST = "#4C72B0"
PALETTE_BAR  = "muted"

sns.set_theme(style="whitegrid", palette=PALETTE_BAR, font_scale=1.1)

# Numerical features for histograms
NUM_FEATS = ["age", "absences", "G1", "G2", "G3"]

# Ordinal/binary features for bar plots (original scale labels where known)
ORDINAL_FEATS = {
    "studytime":  {1: "<2 h", 2: "2-5 h", 3: "5-10 h", 4: ">10 h"},
    "traveltime": {1: "<15 min", 2: "15-30 min", 3: "30-60 min", 4: ">1 h"},
    "Medu":       {0: "None", 1: "Primary", 2: "5th-9th", 3: "Secondary", 4: "Higher"},
    "Fedu":       {0: "None", 1: "Primary", 2: "5th-9th", 3: "Secondary", 4: "Higher"},
    "famrel":     {1: "Very bad", 2: "Bad", 3: "Neutral", 4: "Good", 5: "Excellent"},
    "freetime":   {1: "Very low", 2: "Low", 3: "Medium", 4: "High", 5: "Very high"},
    "goout":      {1: "Very low", 2: "Low", 3: "Medium", 4: "High", 5: "Very high"},
    "Dalc":       {1: "Very low", 2: "Low", 3: "Medium", 4: "High", 5: "Very high"},
    "Walc":       {1: "Very low", 2: "Low", 3: "Medium", 4: "High", 5: "Very high"},
    "health":     {1: "Very bad", 2: "Bad", 3: "Neutral", 4: "Good", 5: "Very good"},
    "failures":   {0: "0", 1: "1", 2: "2", 3: "3"},
}

BINARY_FEATS = {
    "sex":        {0: "Female", 1: "Male"},
    "school":     {0: "GP", 1: "MS"},
    "address":    {0: "Rural", 1: "Urban"},
    "famsize":    {0: "<=3", 1: ">3"},
    "Pstatus":    {0: "Apart", 1: "Together"},
    "schoolsup":  {0: "No", 1: "Yes"},
    "famsup":     {0: "No", 1: "Yes"},
    "paid":       {0: "No", 1: "Yes"},
    "activities": {0: "No", 1: "Yes"},
    "nursery":    {0: "No", 1: "Yes"},
    "higher":     {0: "No", 1: "Yes"},
    "internet":   {0: "No", 1: "Yes"},
    "romantic":   {0: "No", 1: "Yes"},
}

# ─── helpers ─────────────────────────────────────────────────────────────────

def savefig(fig, name):
    path = OUT_DIR / name
    fig.savefig(path, dpi=150, bbox_inches="tight")
    plt.close(fig)
    print(f"  Saved: {path}")


def histogram_kde(df, col, xlabel=None, title=None):
    fig, ax = plt.subplots(figsize=(7, 4))
    data = df[col].dropna()
    # bin count: Sturges rule capped
    nbins = min(int(np.ceil(np.log2(len(data)) + 1)), 30)
    sns.histplot(data, bins=nbins, kde=True, color=PALETTE_HIST,
                 edgecolor="white", linewidth=0.5, ax=ax)
    ax.set_xlabel(xlabel or col)
    ax.set_ylabel("Count")
    ax.set_title(title or f"Distribution of {col}")
    # annotate skewness
    skew = data.skew()
    ax.text(0.98, 0.95, f"Skewness: {skew:.2f}",
            transform=ax.transAxes, ha="right", va="top",
            fontsize=9, color="#444",
            bbox=dict(boxstyle="round,pad=0.3", fc="white", ec="#ccc", alpha=0.8))
    fig.tight_layout()
    return fig


def barplot_cat(df, col, label_map, title=None, color_palette="muted"):
    counts = df[col].value_counts().sort_index()
    labels = [label_map.get(k, str(k)) for k in counts.index]
    colors = sns.color_palette(color_palette, n_colors=len(counts))
    fig, ax = plt.subplots(figsize=(max(5, len(counts) * 1.1), 4))
    bars = ax.bar(labels, counts.values, color=colors, edgecolor="white", linewidth=0.6)
    # add count labels on top
    for bar, val in zip(bars, counts.values):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + counts.values.max() * 0.015,
                str(val), ha="center", va="bottom", fontsize=9)
    ax.set_xlabel(col)
    ax.set_ylabel("Count")
    ax.set_title(title or f"Frequency Distribution: {col}")
    pct = counts / counts.sum() * 100
    ax.set_xticklabels(
        [f"{l}\n({p:.1f}%)" for l, p in zip(labels, pct)],
        rotation=15 if len(labels) > 4 else 0
    )
    fig.tight_layout()
    return fig


# ─── main ────────────────────────────────────────────────────────────────────

def main():
    df = pd.read_csv(DATA_FILE)
    print(f"Loaded: {df.shape[0]} rows x {df.shape[1]} columns\n")

    # ── 1. Histograms with KDE ───────────────────────────────────────────────
    print("=== Histograms (KDE) ===")
    hist_meta = {
        "age":      ("Age (years)",                  "Student Age Distribution"),
        "absences": ("Number of absences",           "School Absences Distribution"),
        "G1":       ("Grade G1 (0-20)",               "1st Period Grade Distribution"),
        "G2":       ("Grade G2 (0-20)",               "2nd Period Grade Distribution"),
        "G3":       ("Grade G3 / Final (0-20)",       "Final Grade (G3) Distribution"),
    }
    for col, (xlabel, title) in hist_meta.items():
        fig = histogram_kde(df, col, xlabel=xlabel, title=title)
        savefig(fig, f"step1_histogram_{col}.png")

    # ── 2. Bar plots — ordinal ───────────────────────────────────────────────
    print("\n=== Bar Plots (Ordinal) ===")
    for col, lmap in ORDINAL_FEATS.items():
        fig = barplot_cat(df, col, lmap)
        savefig(fig, f"step1_barplot_{col}.png")

    # ── 3. Bar plots — binary ────────────────────────────────────────────────
    print("\n=== Bar Plots (Binary) ===")
    for col, lmap in BINARY_FEATS.items():
        fig = barplot_cat(df, col, lmap, color_palette="pastel")
        savefig(fig, f"step1_barplot_{col}.png")

    # ── 4. Summary stats ─────────────────────────────────────────────────────
    print("\n=== Descriptive Statistics (numerical) ===")
    desc = df[NUM_FEATS].describe().round(2)
    skews = df[NUM_FEATS].skew().round(3)
    desc.loc["skewness"] = skews
    print(desc.to_string())

    print("\n=== Done. All Step 1 plots saved. ===")
    return df


if __name__ == "__main__":
    main()
