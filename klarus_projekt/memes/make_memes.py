"""Vtipné obrázky na závěr prezentace (všechna data jsou vymyšlená, jen pro pobavení)."""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

OUT = Path(__file__).parent
rng = np.random.default_rng(7)

BLUE, ORANGE, AQUA, YELLOW, MAGENTA, GREEN, VIOLET, RED = (
    "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647")
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 15, "axes.edgecolor": INK2,
    "axes.labelcolor": INK2, "xtick.color": INK2, "ytick.color": INK2,
    "axes.spines.top": False, "axes.spines.right": False, "axes.titleweight": "bold",
    "axes.titlesize": 20, "axes.titlecolor": INK,
})


def save(fig, name, note="ilustrační data – vtip"):
    fig.text(0.99, 0.01, note, ha="right", va="bottom", fontsize=10, color="#9c9c9c", style="italic")
    fig.savefig(OUT / name, dpi=150, facecolor="white")
    plt.close(fig)


# 1 ─ Očekávání vs. realita: shluky ────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 9))
centers = [(-3, 2), (3, 2), (0, -3)]
for (cx, cy), col in zip(centers, [BLUE, ORANGE, AQUA]):
    pts = rng.normal([cx, cy], 0.7, size=(80, 2))
    axes[0].scatter(*pts.T, s=70, color=col, edgecolors="white", linewidths=1.5)
pts = rng.normal(0, 1.6, size=(240, 2))
axes[1].scatter(*pts.T, s=70, c=rng.choice([BLUE, ORANGE, AQUA], 240), edgecolors="white", linewidths=1.5)
axes[0].set_title("OČEKÁVÁNÍ\n3 krásně oddělené shluky", color=GREEN, pad=16)
axes[1].set_title("REALITA\nsilueta 0,07", color=RED, pad=16)
for ax in axes:
    ax.set_xticks([]); ax.set_yticks([]); ax.set_xlim(-6, 6); ax.set_ylim(-6, 6)
    ax.spines[["left", "bottom"]].set_color(GRID)
fig.suptitle("Shluková analýza", fontsize=28, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
save(fig, "meme_1_shluky.png")

# 2 ─ Kde je loket? ───────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 9))
x = np.arange(1, 27)
eig = 2.9 * np.exp(-0.055 * x) + rng.normal(0, 0.04, x.size)
ax.plot(x, eig, color=BLUE, lw=2.5, marker="o", ms=10, markeredgecolor="white", markeredgewidth=1.5)
for xi, yi in [(4, eig[3]), (9, eig[8]), (15, eig[14]), (21, eig[20])]:
    ax.annotate("loket?", (xi, yi), xytext=(xi + 0.6, yi + 0.75), fontsize=17, color=RED, fontweight="bold",
                arrowprops=dict(arrowstyle="->", color=RED, lw=2))
ax.set_xlabel("komponenta"); ax.set_ylabel("vlastní číslo")
ax.set_ylim(0, 3.6); ax.grid(axis="y", color=GRID); ax.set_axisbelow(True)
ax.set_title("Když hledáš „loket“ na scree plotu", fontsize=26, pad=20)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "meme_2_loket.png")

# 3 ─ Na co padl čas ──────────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 9))
labels = ["čištění dat", "proč to sakra nefunguje", "formátování slidů", "samotná analýza"]
vals = [52, 28, 16, 4]
cols = [BLUE, ORANGE, AQUA, MAGENTA]
wedges, _ = ax.pie(vals, colors=cols, startangle=90, counterclock=False,
                   wedgeprops=dict(width=0.45, edgecolor="white", linewidth=3))
ax.legend(wedges, [f"{v} %  {l}" for v, l in zip(vals, labels)], loc="center left",
          bbox_to_anchor=(0.95, 0.5), frameon=False, fontsize=21, labelcolor=INK)
ax.text(0, 0, "100 %\nnašeho\nčasu", ha="center", va="center", fontsize=22, fontweight="bold", color=INK)
ax.set_title("Na co reálně padl čas při projektu", fontsize=28, pad=20, x=0.9)
fig.subplots_adjust(left=0.02, right=0.55, top=0.88, bottom=0.05)
save(fig, "meme_3_cas.png")

# 4 ─ Učebnice vs. naše data ──────────────────────────────────────────────────
fig, axes = plt.subplots(1, 2, figsize=(16, 9), sharey=False)
xs = np.linspace(-4, 4, 300)
axes[0].fill_between(xs, np.exp(-xs ** 2 / 2), color=GREEN, alpha=0.85)
axes[0].set_title("V UČEBNICI", color=GREEN, pad=16)
bins = np.arange(-1, 21)
counts = np.array([30, 15, 1, 0, 0, 1, 3, 10, 35, 35, 97, 104, 72, 82, 63, 49, 36, 29, 15, 2, 0, 0])[:len(bins)]
bar_cols = [RED if b in (-1, 0) else VIOLET for b in bins]
axes[1].bar(bins, counts, color=bar_cols, width=0.8)
axes[1].annotate("−1 ???", (-1, 30), xytext=(1.5, 100), fontsize=17, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=2))
axes[1].annotate("0 ???", (0, 15), xytext=(3.5, 85), fontsize=17, color=RED, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=RED, lw=2))
axes[1].set_title("V NAŠICH DATECH", color=RED, pad=16)
for ax in axes:
    ax.set_yticks([]); ax.spines["left"].set_visible(False)
axes[0].set_xticks([])
axes[1].set_xticks([0, 5, 10, 15, 20])
fig.suptitle("Normální rozdělení", fontsize=28, fontweight="bold", color=INK)
fig.tight_layout(rect=(0, 0.03, 1, 0.95))
save(fig, "meme_4_normalita.png")

# 5 ─ Nálada vs. p-hodnota ───────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 9))
p = np.linspace(0, 0.2, 400)
mood = np.where(p < 0.05, 9.5 - 10 * p, 0.6 + 0.4 * np.sin(p * 60))
ax.plot(p, mood, color=VIOLET, lw=3)
ax.axvline(0.05, color=INK2, ls="--", lw=1.5)
ax.text(0.052, 9.3, "p = 0,05", color=INK2, fontsize=15)
ax.annotate("p = 0,049\n„VÝZNAMNÉ!“", (0.049, 9.0), xytext=(0.07, 6.5), fontsize=18, color=GREEN,
            fontweight="bold", arrowprops=dict(arrowstyle="->", color=GREEN, lw=2))
ax.annotate("p = 0,051\n„trend k významnosti…“", (0.051, 0.9), xytext=(0.09, 3.2), fontsize=18, color=RED,
            fontweight="bold", arrowprops=dict(arrowstyle="->", color=RED, lw=2))
ax.set_xlabel("p-hodnota"); ax.set_ylabel("nálada analytika")
ax.set_ylim(0, 10.5); ax.set_xlim(0, 0.2); ax.set_yticks([])
ax.grid(axis="x", color=GRID); ax.set_axisbelow(True)
ax.set_title("Nálada analytika v závislosti na p-hodnotě", fontsize=26, pad=20)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "meme_5_p_hodnota.png")

# 6 ─ Korelace ≠ kauzalita ────────────────────────────────────────────────────
fig, ax = plt.subplots(figsize=(16, 9))
coffee = rng.uniform(0, 12, 40)
slides = np.clip(1.7 * coffee + rng.normal(0, 1.6, 40), 0.3, None)
ax.scatter(coffee, slides, s=140, color=ORANGE, edgecolors="white", linewidths=1.5, zorder=3)
k, q = np.polyfit(coffee, slides, 1)
ax.plot([0, 12], [q, q + 12 * k], color=INK2, lw=2, ls="--")
r = np.corrcoef(coffee, slides)[0, 1]
ax.text(0.3, 19.5, f"r = {r:.2f}".replace(".", ","), fontsize=24, fontweight="bold", color=INK)
ax.text(0.3, 17.4, "korelace ≠ kauzalita\n(ale kafe fakt pomáhá)", fontsize=18, color=INK2, va="top")
ax.set_xlabel("vypitá kafe za noc před odevzdáním"); ax.set_ylabel("hotové slidy")
ax.grid(color=GRID); ax.set_axisbelow(True)
ax.set_title("Nejsilnější vztah v celém projektu", fontsize=26, pad=20)
fig.tight_layout(rect=(0, 0.03, 1, 1))
save(fig, "meme_6_kafe.png")

print("hotovo:", sorted(q.name for q in OUT.glob("meme_*.png")))
