# -*- coding: utf-8 -*-
"""
Generátor reportu – Vícerozměrná analýza dat (VMM), projekt „Úspěšnost studentů“.

Spuštění (z libovolné složky):
    python projekt/report/generate_report.py

Vstup:
    projekt/student_performance_Final.csv   (surová data ze zadání)

Výstupy (do složky projekt/report/):
    figures/*.png   – všechny obrázky
    report.html     – samostatný HTML report (obrázky jsou vložené přímo v souboru)
    report.pdf      – PDF export (přes Microsoft Edge / Google Chrome v headless režimu)

Všechna čísla v textu reportu se počítají při běhu skriptu; nic není ručně
přepsané. Náhodné kroky (train/test split, k-means, t-SNE, Random Forest,
permutační testy) mají pevné random_state = 42, takže výsledek je reprodukovatelný.
"""
from __future__ import annotations

import base64
import html as html_lib
import shutil
import subprocess
import sys
import tempfile
import warnings
from datetime import date
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy import stats
from scipy.cluster.hierarchy import dendrogram, fcluster, linkage, set_link_color_palette
from sklearn.cluster import KMeans
from sklearn.compose import ColumnTransformer
from sklearn.decomposition import PCA, FactorAnalysis
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import KNNImputer, SimpleImputer
from sklearn.inspection import permutation_importance
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.manifold import TSNE
from sklearn.metrics import (adjusted_rand_score, mean_absolute_error, mean_squared_error,
                             r2_score, silhouette_score)
from sklearn.model_selection import RepeatedKFold, cross_validate, train_test_split
from sklearn.neighbors import NearestNeighbors
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

warnings.filterwarnings("ignore")
sys.stdout.reconfigure(encoding="utf-8")

# ════════════════════════════════════════════════════════════════════════════
# Cesty a konstanty
# ════════════════════════════════════════════════════════════════════════════
HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RAW_FILE = ROOT / "student_performance_Final.csv"
FIG_DIR = HERE / "figures"
FIG_DIR.mkdir(exist_ok=True)
for old in FIG_DIR.glob("*.png"):
    old.unlink()

ALPHA = 0.05
RS = 42
RNG = np.random.default_rng(RS)

# ════════════════════════════════════════════════════════════════════════════
# Barvy a styl grafů (pestré, dobře rozlišitelné palety)
# ════════════════════════════════════════════════════════════════════════════
_TAB = plt.get_cmap("tab10").colors
# tab10 přeskládaná tak, aby dvojice skupin nebyla „modrá + oranžová“
PAL = [_TAB[2], _TAB[4], _TAB[3], _TAB[9], _TAB[5], _TAB[6], _TAB[8], _TAB[0], _TAB[1], _TAB[7]]
SET2 = plt.get_cmap("Set2").colors
DIV = "PiYG"          # divergentní škála (korelace, zátěže) – neutrální střed
SEQ = "viridis"       # sekvenční škála
SEQ2 = "plasma"       # sekvenční škála (druhá)


def seq_colors(n, cmap=SEQ, lo=0.12, hi=0.88):
    cm = plt.get_cmap(cmap)
    return [cm(v) for v in np.linspace(lo, hi, n)]


plt.rcParams.update({
    "figure.dpi": 110,
    "savefig.dpi": 150,
    "font.size": 10.5,
    "axes.titlesize": 12.5,
    "axes.titleweight": "bold",
    "axes.labelsize": 10.5,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.grid": True,
    "grid.color": "#e6e6e6",
    "grid.linewidth": 0.8,
    "axes.axisbelow": True,
    "legend.frameon": False,
})

# ════════════════════════════════════════════════════════════════════════════
# Popis proměnných
# ════════════════════════════════════════════════════════════════════════════
BIN_MAP = {
    "school": {"GP": 0, "MS": 1},
    "sex": {"F": 0, "M": 1},
    "address": {"R": 0, "U": 1},
    "famsize": {"LE3": 0, "GT3": 1},
    "Pstatus": {"A": 0, "T": 1},
    **{c: {"no": 0, "yes": 1} for c in
       ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]},
}
BIN = list(BIN_MAP)
ORD = ["Medu", "Fedu", "traveltime", "studytime", "failures", "famrel", "freetime",
       "goout", "Dalc", "Walc", "health"]
NUM = ["age", "absences"]
NOM = ["Mjob", "Fjob", "reason", "guardian"]
GR = ["G1", "G2", "G3"]
DESC = BIN + ORD + NUM            # 26 popisných proměnných kódovaných čísly

LAB = {
    "school": "škola (MS)", "sex": "pohlaví (muž)", "age": "věk",
    "address": "bydliště (město)", "famsize": "rodina > 3 členové",
    "Pstatus": "rodiče žijí spolu", "Medu": "vzdělání matky", "Fedu": "vzdělání otce",
    "traveltime": "doba cesty do školy", "studytime": "čas na studium",
    "failures": "dřívější neúspěchy", "schoolsup": "podpora školy",
    "famsup": "podpora rodiny", "paid": "placené doučování",
    "activities": "mimoškolní aktivity", "nursery": "mateřská škola",
    "higher": "chce na VŠ", "internet": "internet doma",
    "romantic": "romantický vztah", "famrel": "vztahy v rodině",
    "freetime": "volný čas", "goout": "chození ven",
    "Dalc": "alkohol – všední dny", "Walc": "alkohol – víkend",
    "health": "zdraví", "absences": "absence",
    "Mjob": "povolání matky", "Fjob": "povolání otce", "reason": "důvod výběru školy",
    "guardian": "zákonný zástupce", "G1": "G1", "G2": "G2", "G3": "G3",
}
LEVELS = {
    "school": {"GP": "GP", "MS": "MS"},
    "sex": {"F": "ženy", "M": "muži"},
    "address": {"R": "venkov", "U": "město"},
    "famsize": {"LE3": "≤ 3", "GT3": "> 3"},
    "Pstatus": {"A": "odděleně", "T": "spolu"},
    **{c: {"no": "ne", "yes": "ano"} for c in
       ["schoolsup", "famsup", "paid", "activities", "nursery", "higher", "internet", "romantic"]},
    "Mjob": {"at_home": "v domácnosti", "health": "zdravotnictví", "other": "jiné",
             "services": "služby", "teacher": "školství"},
    "Fjob": {"at_home": "v domácnosti", "health": "zdravotnictví", "other": "jiné",
             "services": "služby", "teacher": "školství"},
    "reason": {"course": "nabídka kurzů", "home": "blízko domova", "other": "jiný",
               "reputation": "pověst školy"},
    "guardian": {"mother": "matka", "father": "otec", "other": "jiná osoba"},
}
VAR_INFO = [  # (proměnná, popis, typ, hodnoty)
    ("school", "škola", "binární", "GP / MS"),
    ("sex", "pohlaví", "binární", "F / M"),
    ("age", "věk", "numerická (diskrétní)", "15–22 let"),
    ("address", "bydliště", "binární", "U město / R venkov"),
    ("famsize", "velikost rodiny", "binární", "LE3 ≤ 3 / GT3 > 3"),
    ("Pstatus", "soužití rodičů", "binární", "T spolu / A odděleně"),
    ("Medu", "vzdělání matky", "ordinální", "0 žádné … 4 VŠ"),
    ("Fedu", "vzdělání otce", "ordinální", "0 žádné … 4 VŠ"),
    ("Mjob", "povolání matky", "nominální", "5 kategorií"),
    ("Fjob", "povolání otce", "nominální", "5 kategorií"),
    ("reason", "důvod výběru školy", "nominální", "4 kategorie"),
    ("guardian", "zákonný zástupce", "nominální", "matka / otec / jiný"),
    ("traveltime", "doba cesty do školy", "ordinální", "1 (< 15 min) … 4 (> 1 h)"),
    ("studytime", "čas na studium týdně", "ordinální", "1 (< 2 h) … 4 (> 10 h)"),
    ("failures", "počet dřívějších neúspěchů", "ordinální", "0–3"),
    ("schoolsup … romantic", "8 ano/ne příznaků (podpora školy a rodiny, doučování, aktivity, "
     "mateřská škola, chce na VŠ, internet, vztah)", "binární", "yes / no"),
    ("famrel, freetime, goout", "vztahy v rodině, volný čas, chození ven", "ordinální", "1–5"),
    ("Dalc, Walc", "alkohol ve všední dny / o víkendu", "ordinální", "1–5"),
    ("health", "zdravotní stav", "ordinální", "1–5"),
    ("absences", "počet absencí", "numerická (počet)", "0–93"),
    ("G1, G2, G3", "známka v 1., 2. a 3. období (G3 = cílová proměnná)", "numerická", "0–20"),
]


def var_type(c):
    if c in BIN:
        return "binární"
    if c in ORD:
        return "ordinální"
    if c in NUM:
        return "numerická"
    return "nominální"


TYPE_COLOR = {"binární": SET2[0], "ordinální": SET2[2], "numerická": SET2[1], "nominální": SET2[3]}

# ════════════════════════════════════════════════════════════════════════════
# Formátování čísel (česká desetinná čárka)
# ════════════════════════════════════════════════════════════════════════════


def nf(x, d=2):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    if round(x, d) == 0:
        x = 0.0
    s = f"{x:.{d}f}".replace(".", ",")
    return s.replace("-", "−")


def pct(x, d=1):
    return nf(100 * x, d) + " %"


def fp(p):
    if p < 0.001:
        return "p &lt; 0,001"
    return f"p = {nf(p, 3)}"


def holm(pvals):
    p = np.asarray(pvals, float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    run = 0.0
    for i, idx in enumerate(order):
        run = max(run, (m - i) * p[idx])
        adj[idx] = min(1.0, run)
    return adj


def concl(p, yes, no):
    """Závěr testu na hladině α = 0,05."""
    if p < 0.001:
        return f"{fp(p)} → <b>H0 zamítáme</b>. {yes}"
    if p < ALPHA:
        return f"{fp(p)} &lt; 0,05 → <b>H0 zamítáme</b>. {yes}"
    return f"{fp(p)} ≥ 0,05 → <b>H0 nezamítáme</b>. {no}"


def esc(s):
    return html_lib.escape(str(s))

# ════════════════════════════════════════════════════════════════════════════
# Statistické pomocné funkce
# ════════════════════════════════════════════════════════════════════════════


def two_group(a, b):
    """Srovnání dvou nezávislých skupin – volba testu podle normality."""
    a, b = np.asarray(pd.Series(a).dropna(), float), np.asarray(pd.Series(b).dropna(), float)
    sa, sb = stats.shapiro(a).pvalue, stats.shapiro(b).pvalue
    if min(sa, sb) > ALPHA:
        lev = stats.levene(a, b).pvalue
        r = stats.ttest_ind(a, b, equal_var=lev > ALPHA)
        name = "Studentův t-test" if lev > ALPHA else "Welchův t-test"
        why = (f"Shapiro–Wilk normalitu v žádné skupině nezamítl (p = {nf(sa, 3)}; {nf(sb, 3)}), "
               f"Levene p = {nf(lev, 3)}")
        return dict(name=name, stat=f"t = {nf(r.statistic)}", p=r.pvalue, why=why, eff="")
    u = stats.mannwhitneyu(a, b, alternative="two-sided")
    rb = 2 * u.statistic / (len(a) * len(b)) - 1
    why = (f"Shapiro–Wilk zamítl normalitu (min. {fp(min(sa, sb))}) a G3 je diskrétní "
           f"škála, proto neparametrický test")
    return dict(name="Mann–Whitneyův U test", stat=f"U = {nf(u.statistic, 0)}", p=u.pvalue,
                why=why, eff=f"rank-biseriální r = {nf(rb)}")


def k_group(groups):
    """Srovnání ≥ 3 skupin – ANOVA, pokud jsou splněné předpoklady, jinak Kruskal–Wallis."""
    groups = [np.asarray(pd.Series(g).dropna(), float) for g in groups]
    sh = [stats.shapiro(g).pvalue for g in groups if len(g) >= 3]
    lev = stats.levene(*groups).pvalue
    n = sum(len(g) for g in groups)
    k = len(groups)
    if min(sh) > ALPHA and lev > ALPHA:
        r = stats.f_oneway(*groups)
        allv = np.concatenate(groups)
        ssb = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in groups)
        eta2 = ssb / ((allv - allv.mean()) ** 2).sum()
        return dict(name="jednofaktorová ANOVA", stat=f"F = {nf(r.statistic)}", p=r.pvalue,
                    why=f"normalita ve skupinách nezamítnuta a Levene p = {nf(lev, 3)}",
                    eff=f"η² = {nf(eta2, 3)}")
    r = stats.kruskal(*groups)
    eps2 = (r.statistic - k + 1) / (n - k)
    return dict(name="Kruskal–Wallisův test", stat=f"H = {nf(r.statistic)}", p=r.pvalue,
                why=(f"Shapiro–Wilk zamítl normalitu alespoň v jedné skupině (min. {fp(min(sh))}), "
                     f"Levene {fp(lev)}, proto neparametrický test místo ANOVA"),
                eff=f"ε² = {nf(eps2, 3)}")


def pairwise_mw(groups, names):
    pairs, ps = [], []
    for i in range(len(groups)):
        for j in range(i + 1, len(groups)):
            pairs.append(f"{esc(names[i])} vs {esc(names[j])}")
            ps.append(stats.mannwhitneyu(groups[i], groups[j], alternative="two-sided").pvalue)
    adj = holm(ps)
    return list(zip(pairs, adj))


def ols(X, y):
    """Lineární regrese metodou nejmenších čtverců s klasickou inferencí."""
    X = np.asarray(X, float)
    y = np.asarray(y, float)
    X1 = np.column_stack([np.ones(len(X)), X])
    n, k = X1.shape
    beta, *_ = np.linalg.lstsq(X1, y, rcond=None)
    fitted = X1 @ beta
    resid = y - fitted
    rss = resid @ resid
    tss = ((y - y.mean()) ** 2).sum()
    s2 = rss / (n - k)
    cov = s2 * np.linalg.inv(X1.T @ X1)
    se = np.sqrt(np.diag(cov))
    t = beta / se
    p = 2 * stats.t.sf(np.abs(t), n - k)
    r2 = 1 - rss / tss
    adj = 1 - (1 - r2) * (n - 1) / (n - k)
    F = ((tss - rss) / (k - 1)) / s2
    pF = stats.f.sf(F, k - 1, n - k)
    return dict(beta=beta, se=se, t=t, p=p, r2=r2, adj=adj, F=F, pF=pF, n=n, k=k, rss=rss,
                resid=resid, fitted=fitted, s2=s2, df=n - k,
                ci_lo=beta - stats.t.ppf(0.975, n - k) * se,
                ci_hi=beta + stats.t.ppf(0.975, n - k) * se)


def bartlett_sphericity(X):
    n, p = X.shape
    R = np.corrcoef(X, rowvar=False)
    chi2 = -(n - 1 - (2 * p + 5) / 6) * np.log(np.linalg.det(R))
    df = p * (p - 1) / 2
    return chi2, df, stats.chi2.sf(chi2, df)


def kmo(X):
    R = np.corrcoef(X, rowvar=False)
    Ri = np.linalg.inv(R)
    P = -Ri / np.sqrt(np.outer(np.diag(Ri), np.diag(Ri)))
    np.fill_diagonal(R, 0)
    np.fill_diagonal(P, 0)
    return (R ** 2).sum() / ((R ** 2).sum() + (P ** 2).sum())


def mardia(X):
    X = np.asarray(X, float)
    n, p = X.shape
    Xc = X - X.mean(0)
    S = np.cov(X, rowvar=False, bias=True)
    D = Xc @ np.linalg.inv(S) @ Xc.T
    b1 = (D ** 3).sum() / n ** 2
    b2 = (np.diag(D) ** 2).sum() / n
    skew_stat = n * b1 / 6
    df = p * (p + 1) * (p + 2) / 6
    kurt_z = (b2 - p * (p + 2)) / np.sqrt(8 * p * (p + 2) / n)
    return skew_stat, df, stats.chi2.sf(skew_stat, df), kurt_z, 2 * stats.norm.sf(abs(kurt_z))


def corrected_ttest(diff, n_train, n_test):
    """Nadeau–Bengio korigovaný t-test pro výsledky opakované křížové validace."""
    diff = np.asarray(diff, float)
    J = len(diff)
    v = diff.var(ddof=1)
    t = diff.mean() / np.sqrt((1 / J + n_test / n_train) * v)
    return t, 2 * stats.t.sf(abs(t), J - 1)


def cramers_v(tab):
    chi2 = stats.chi2_contingency(tab)[0]
    n = tab.values.sum()
    return np.sqrt(chi2 / (n * (min(tab.shape) - 1)))

# ════════════════════════════════════════════════════════════════════════════
# HTML stavebnice
# ════════════════════════════════════════════════════════════════════════════
SECTIONS: list[tuple[str, str, list[str]]] = []
SUMMARY_ROWS: list[dict] = []
_FIGNO = [0]


def section(sid, title):
    SECTIONS.append((sid, title, []))
    return SECTIONS[-1][2]


def para(body, text):
    body.append(f"<p>{text}</p>")


def table_html(df, dec=2, index=True, caption=None):
    d = df.copy()
    for c in d.columns:
        if pd.api.types.is_float_dtype(d[c]):
            d[c] = d[c].map(lambda v: "–" if pd.isna(v) else nf(v, dec))
    t = d.to_html(index=index, escape=False, border=0, classes="tbl")
    cap = f"<div class='tcap'>{caption}</div>" if caption else ""
    return f"<div class='twrap'>{cap}{t}</div>"


def add_fig(body, fig, name, title, popis, h0, h1, test, vysledek, zaver, p_summary, verdict):
    _FIGNO[0] += 1
    no = _FIGNO[0]
    path = FIG_DIR / f"{no:02d}_{name}.png"
    fig.savefig(path, dpi=150, bbox_inches="tight", facecolor="white")
    plt.close(fig)
    b64 = base64.b64encode(path.read_bytes()).decode()
    body.append(f"""
<figure class="fig" id="obr{no}">
  <img src="data:image/png;base64,{b64}" alt="{esc(title)}">
  <figcaption>
    <p class="ftitle">Obrázek {no}: {title}</p>
    <p>{popis}</p>
    <table class="hyp">
      <tr><th>Hypotéza</th><td><b>H0:</b> {h0}<br><b>H1:</b> {h1}</td></tr>
      <tr><th>Test</th><td>{test}</td></tr>
      <tr><th>Výsledek</th><td>{vysledek}</td></tr>
      <tr><th>Závěr</th><td>{zaver}</td></tr>
    </table>
  </figcaption>
</figure>""")
    SUMMARY_ROWS.append(dict(obr=no, title=title, h0=h0, p=p_summary, verdict=verdict, name=name,
                             popis=popis, h1=h1, test=test, vysledek=vysledek, zaver=zaver))
    print(f"  obr. {no:02d}: {name}")


def verdict_of(p):
    return "zamítnuta" if p < ALPHA else "nezamítnuta"

# ════════════════════════════════════════════════════════════════════════════
# 1. Načtení a předzpracování dat
# ════════════════════════════════════════════════════════════════════════════
print("Načítám data …")
raw = pd.read_csv(RAW_FILE)           # řetězce 'NaN' a prázdné buňky → NaN
N_RAW = len(raw)
df = raw.copy()
inv_age = int((df["age"] == 0).sum())
inv_abs = int((df["absences"] < 0).sum())
df.loc[df["age"] == 0, "age"] = np.nan
df.loc[df["absences"] < 0, "absences"] = np.nan
RANGES = {"Medu": (0, 4), "Fedu": (0, 4), "traveltime": (1, 4), "studytime": (1, 4),
          "failures": (0, 3), "famrel": (1, 5), "freetime": (1, 5), "goout": (1, 5),
          "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5), "G1": (0, 20), "G2": (0, 20),
          "G3": (0, 20)}
range_viol = sum(int((~df[c].between(*r) & df[c].notna()).sum()) for c, r in RANGES.items())
n_dup = int(df.duplicated().sum())
nom_block = int(df[NOM].isna().all(axis=1).sum())


def encode(frame):
    """Binární kategorie → 0/1 (NaN zůstává), ostatní beze změny."""
    e = frame.copy()
    for c, m in BIN_MAP.items():
        e[c] = e[c].map(m).astype(float)
    return e


ZERO = df[df["G3"] == 0].copy()
d = df[df["G3"] > 0].reset_index(drop=True)          # hlavní analytický soubor
N = len(d)
E = encode(d)


def knn_impute(frame_enc, frame_raw):
    """KNN imputace (k = 5) popisných proměnných včetně nominálních (přes dummy kódování)."""
    dums = []
    for c in NOM:
        dm = pd.get_dummies(frame_raw[c], prefix=c).astype(float)
        dm[frame_raw[c].isna().values] = np.nan
        dums.append(dm)
    X = pd.concat([frame_enc[DESC].astype(float)] + dums, axis=1)
    mn, mx = X.min(), X.max()
    span = (mx - mn).replace(0, 1)
    Xi = KNNImputer(n_neighbors=5).fit_transform((X - mn) / span)
    Xi = pd.DataFrame(Xi, columns=X.columns, index=X.index) * span + mn
    out = Xi[DESC].round()
    noms = {}
    for c, dm in zip(NOM, dums):
        noms[c] = Xi[dm.columns].idxmax(axis=1).str.replace(c + "_", "", regex=False)
    return out, pd.DataFrame(noms)


IMP, IMP_NOM = knn_impute(E, d)
ZS = StandardScaler().fit_transform(IMP[DESC])          # standardizovaná matice 26 proměnných

# Všichni studenti včetně G3 = 0: popis proměnných a vícerozměrné metody, do kterých G3 nevstupuje
A = df.reset_index(drop=True)
NA_ = len(A)
EA = encode(A)
IMPA, IMPA_NOM = knn_impute(EA, A)
ZSA = StandardScaler().fit_transform(IMPA[DESC])
POS = A["G3"].values > 0                                 # studenti se skutečnou známkou G3
G3A = A["G3"].values.astype(float)

# ════════════════════════════════════════════════════════════════════════════
# 1. Úvod
# ════════════════════════════════════════════════════════════════════════════
print("Kapitola 1 – úvod")
body = section("uvod", "1. Úvod a popis dat")
para(body, f"""Analyzujeme datový soubor <i>student_performance_Final.csv</i> ze zadání projektu
(téma 7 – Úspěšnost studentů). Obsahuje <b>{N_RAW} studentů</b> dvou portugalských středních škol
(Gabriel Pereira – GP, Mousinho da Silveira – MS) a <b>33 proměnných</b>: demografické údaje,
rodinné zázemí, studijní návyky, volný čas a tři známky G1, G2, G3 na škále 0–20.
<b>Cílovou proměnnou je finální známka G3</b>, kterou bereme jako spojitou (numerickou) veličinu.
Úlohu proto řešíme jako <b>regresi</b>. Studenty nedělíme podle známek do žádných skupin
(žádná hranice „prospěl/neprospěl“). Skupiny tvoříme jen podle jiných proměnných, např. pohlaví,
školy nebo vzdělání rodičů.""")
para(body, "<b>Výzkumné otázky:</b>")
body.append("""<ol>
<li>Které vlastnosti studentů (mimo předchozí známky) souvisejí s finální známkou G3?</li>
<li>Jaká je vnitřní struktura popisných proměnných (PCA, faktorová analýza) a dají se studenti
přirozeně rozdělit do skupin podle svého profilu (shluková analýza)?</li>
<li>Je G3 jen jednoduchou funkcí G1 a G2 (např. jejich průměrem)?</li>
<li>Jak přesně lze G3 předpovědět s G1 a G2 a jak přesně bez nich?</li>
</ol>""")
vi = pd.DataFrame(VAR_INFO, columns=["proměnná", "popis", "typ", "hodnoty"]).apply(lambda col: col.map(esc))
body.append(table_html(vi, index=False, caption="Tabulka 1: Přehled proměnných (typy dat podle přednášky VMM-1)."))
para(body, "<b>Metody z přednášek a kde jsou v reportu použity:</b>")
lect = pd.DataFrame([
    ("VMM-1", "typy dat, zdrojová matice, klasifikace metod", "kap. 1 (typy proměnných)"),
    ("VMM-2", "vektor průměrů, kovarianční matice, ověřování normality (Shapiro–Wilk, Q-Q graf, "
              "χ² diagram s Mahalanobisovou vzdáleností), Hotellingův T² test", "kap. 3, 4"),
    ("VMM-3", "předzpracování: nevalidní/chybějící hodnoty, kódování kategorií (0/1, one-hot), "
              "imputace, standardizace", "kap. 2, 5, 7"),
    ("VMM-4", "vizualizace vztahů (histogramy, hustotní grafy), regrese, Pearsonova a Spearmanova "
              "korelace, korelační matice, multikolinearita (VIF), ANOVA + Tukey HSD", "kap. 4, 6, 7"),
    ("VMM-5", "shluková analýza: hierarchická (Ward, dendrogram), k-means, metoda lokte, silueta",
     "kap. 5"),
    ("VMM-6, VMM-8", "PCA (spektrální rozklad / SVD), scree plot, Kaiserovo kritérium, zátěže, biplot",
     "kap. 5"),
    ("VMM-7", "kernel PCA", "nepoužito: lineární PCA i t-SNE ukazují difuzní strukturu bez "
                            "nelineárních shluků, kernel PCA by nepřinesla novou informaci"),
    ("VMM-9", "faktorová analýza, rotace varimax, komunality, faktorové skóre", "kap. 5"),
    ("VMM-10", "t-SNE", "kap. 5"),
    ("VMM-11", "UMAP", "nepoužito (knihovna umap-learn není v prostředí); roli nelineární "
                       "projekce plní t-SNE"),
], columns=["přednáška", "metody", "použití v reportu"])
body.append(table_html(lect, index=False))

# ════════════════════════════════════════════════════════════════════════════
# 2. Předzpracování
# ════════════════════════════════════════════════════════════════════════════
print("Kapitola 2 – předzpracování")
body = section("predzpracovani", "2. Předzpracování dat")
prob = pd.DataFrame([
    ("sex", "chybí (prázdná buňka)", int(raw["sex"].isna().sum()), "ponecháno jako chybějící; imputace KNN pro vícerozměrné metody"),
    ("internet", "chybí (prázdná buňka)", int(raw["internet"].isna().sum()), "dtto"),
    ("Mjob, Fjob, reason, guardian", "chybí (text „NaN“) – vždy u stejných studentů",
     nom_block, "dtto"),
    ("age", "nevalidní hodnota 0", inv_age, "→ chybějící hodnota"),
    ("absences", "nevalidní hodnota −1", inv_abs, "→ chybějící hodnota"),
    ("G3", "hodnota 0 (pravděpodobně nedokončený kurz)", len(ZERO),
     "vyřazeno jen z analýz, kde je G3 cílová proměnná (viz kap. 6)"),
], columns=["proměnná", "problém", "počet", "řešení"])
para(body, f"""Postupovali jsme podle přednášky VMM-3: nejdřív jsme zkontrolovali rozsahy všech
proměnných a hodnoty, které nedávají smysl (věk 0, absence −1), jsme převedli na chybějící.
Ostatní ordinální proměnné a známky jsou v povolených rozsazích (porušení: {range_viol}),
duplicitní řádky: {n_dup}. Velké odlehlé hodnoty absencí (max. {int(df['absences'].max())})
jsou reálně možné (rozsah ze zadání je 0–93), proto je <b>nemažeme</b>.""")
body.append(table_html(prob, index=False, caption="Tabulka 2: Nalezené problémy v datech a jejich řešení."))
para(body, f"""<b>Jak s chybějícími hodnotami nakládáme:</b> jednorozměrné a dvourozměrné testy
počítáme na dostupných hodnotách (pairwise deletion). Pro vícerozměrné metody (PCA, FA,
shlukování) chybějící hodnoty doplňujeme metodou KNN (k = 5, na proměnných škálovaných do
0–1, nominální proměnné přes dummy kódování). V prediktivním modelu je imputace součástí
pipeline a učí se jen na trénovacích datech, aby nedocházelo k úniku informace.
Kategoriální proměnné kódujeme 0/1 (binární) nebo one-hot (nominální). Před PCA, FA,
shlukováním a lineárními modely data standardizujeme (z-skóre).
<b>Se kterými studenty počítáme:</b> popis proměnných a vícerozměrné metody (PCA, FA,
shlukování, t-SNE), do kterých G3 nevstupuje, počítáme na <b>všech {NA_} studentech</b>. Analýzy,
kde je G3 cílovou nebo srovnávanou proměnnou (korelace s G3, srovnání skupin, regrese,
prediktivní model), počítáme na <b>{N} studentech s G3 &gt; 0</b>. Nula v G3 totiž neznamená
známku, ale nedokončený kurz (zdůvodnění v kap. 6). Studenty s G3 = 0 popisujeme zvlášť
v kap. 6 a v kap. 7 ukazujeme, jak by se výsledky změnily, kdyby zůstali ve všech analýzách.""")

# --- Obr: chybějící hodnoty
miss_vars = ["sex", "internet", "age", "absences", "Mjob"]
miss_lab = ["pohlaví", "internet doma", "věk", "absence", "povolání rodičů, důvod, zástupce"]
cnt_missing = [int(raw[c].isna().sum()) for c in miss_vars]
cnt_invalid = [0, 0, inv_age, inv_abs, 0]
fig, ax = plt.subplots(figsize=(8, 3.6))
y = np.arange(len(miss_vars))
ax.barh(y, cnt_missing, color=PAL[1], label="chybějící hodnota", height=0.6)
ax.barh(y, cnt_invalid, left=cnt_missing, color=PAL[2], label="nevalidní hodnota", height=0.6)
ax.set_yticks(y, miss_lab)
ax.set_xlabel("počet studentů")
ax.set_title("Chybějící a nevalidní hodnoty")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
ps, rows = [], []
for c, lab in zip(miss_vars, miss_lab):
    m = d[c].isna()
    a, b = d.loc[m, "G3"], d.loc[~m, "G3"]
    ps.append(stats.mannwhitneyu(a, b).pvalue)
    rows.append((lab, int(m.sum()), a.mean(), b.mean()))
padj = holm(ps)
res_txt = "; ".join(f"{lab} (chybí {k_}): průměr G3 {nf(m1)} vs {nf(m2)}, p = {nf(pr_, 3)}, p<sub>Holm</sub> = {nf(pa, 3)}"
                    for (lab, k_, m1, m2), pr_, pa in zip(rows, ps, padj))
n_rej = int((padj < ALPHA).sum())
add_fig(body, fig, "chybejici_hodnoty", "Chybějící a nevalidní hodnoty podle proměnné",
        f"""Nejvíc problémů mají absence ({inv_abs} hodnot −1, tj. {pct(inv_abs / N_RAW, 0)} studentů)
        a internet ({cnt_missing[1]} prázdných buněk). Povolání rodičů, důvod výběru školy a zástupce
        chybí vždy současně u {nom_block} stejných studentů. Takto vysoký podíl chybějících hodnot
        nemůžeme vyřešit vyřazením řádků, protože bychom přišli o velkou část souboru.
        Testem proto ověřujeme, jestli chybějící hodnoty nesouvisejí s G3.""",
        "rozdělení G3 je stejné u studentů s chybějící a s vyplněnou hodnotou dané proměnné "
        "(chybění nesouvisí se známkou).",
        "rozdělení G3 se mezi studenty s chybějící a vyplněnou hodnotou liší.",
        "Mann–Whitneyův U test pro každou z 5 proměnných. Zvolen proto, že G3 nemá normální rozdělení "
        "(viz kap. 3) a skupiny jsou nestejně velké. Pět testů najednou → <b>Holmova korekce</b>.",
        res_txt,
        (f"H0 zamítnuta u {n_rej} z 5 proměnných. " if n_rej else "H0 nezamítnuta u žádné proměnné. ")
        + ("Chybění tedy se známkou zřejmě nesouvisí a imputace ani pairwise deletion výsledky "
           "systematicky nezkreslí." if n_rej == 0 else
           "U těchto proměnných chybění se známkou souvisí. Imputaci proto bereme s rezervou "
           "a výsledky pro tyto proměnné interpretujeme opatrně."),
        f"5 testů, Holm: {n_rej}× zamítnuto", f"{n_rej}/5 zamítnuto")

# ════════════════════════════════════════════════════════════════════════════
# 3. Popisná statistika
# ════════════════════════════════════════════════════════════════════════════
print("Kapitola 3 – popisná statistika")
body = section("popisna", "3. Popisná statistika")


def describe(s):
    s = pd.Series(s).dropna().astype(float)
    return dict(n=len(s), průměr=s.mean(), sd=s.std(), min=s.min(), Q1=s.quantile(.25),
                medián=s.median(), Q3=s.quantile(.75), max=s.max(), šikmost=stats.skew(s),
                špičatost=stats.kurtosis(s))


desc_rows = {f"{LAB[c]} ({c})": describe(df[c]) for c in NUM + ["G1", "G2"]}
desc_rows[f"G3 bez nul (n = {N})"] = describe(d["G3"])
desc_rows[f"G3 včetně nul (n = {NA_})"] = describe(df["G3"])
for c in ORD:
    desc_rows[f"{LAB[c]} ({c})"] = describe(df[c])
desc_df = pd.DataFrame(desc_rows).T
desc_df["n"] = desc_df["n"].astype(int)
para(body, f"""Tabulka shrnuje základní charakteristiky polohy (průměr, medián, kvartily), variability
(směrodatná odchylka, rozsah) a tvaru rozdělení (šikmost, špičatost – u normálního rozdělení jsou
obě ≈ 0). Popisné proměnné a známky G1, G2 počítáme na všech {NA_} studentech, G3 uvádíme
bez nul (n = {N}) i s nimi.""")
body.append(table_html(desc_df, dec=2, caption="Tabulka 3: Popisná statistika numerických a ordinálních proměnných."))

gm = d[GR].mean()
gcov = d[GR].cov()
gcor = d[GR].corr()
para(body, f"""<b>Vektor průměrů a kovarianční matice známek</b> (přednáška VMM-2; n = {N} studentů
s G3 &gt; 0, nula v G3 není známka): centroid
x̄ = ({nf(gm['G1'])}; {nf(gm['G2'])}; {nf(gm['G3'])}). Na diagonále kovarianční matice jsou rozptyly,
mimo diagonálu kovariance. Všechny kovariance jsou kladné a velké, takže známky silně
lineárně souvisejí (korelace {nf(gcor.loc['G1', 'G2'])} až {nf(gcor.loc['G2', 'G3'])}).""")
body.append(table_html(gcov, dec=2, caption="Tabulka 4: Výběrová kovarianční matice S známek G1, G2, G3."))

# --- Obr: histogramy G1–G3 (všech 649 studentů)
fig, axes = plt.subplots(1, 3, figsize=(12, 3.8), sharey=True)
bins = np.arange(-0.5, 21, 1)
sh_p, sh_w = [], []
for ax, g, col in zip(axes, GR, PAL[:3]):
    ax.hist(df[g], bins=bins, color=col, edgecolor="white")
    ax.set_title(g)
    ax.set_xlabel("známka (0–20)")
    r = stats.shapiro(df[g])
    sh_p.append(r.pvalue)
    sh_w.append(r.statistic)
axes[0].set_ylabel("počet studentů")
fig.suptitle("Rozdělení známek G1, G2 a G3 (všichni studenti)", fontweight="bold")
fig.tight_layout()
sh_adj = holm(sh_p)
add_fig(body, fig, "histogramy_znamek", "Histogramy známek G1, G2, G3",
        f"""Všechny tři známky mají jeden vrchol kolem 10–13 bodů a jsou jen mírně zešikmené.
        U G3 (a částečně G2) je vidět oddělený sloupec na nule ({len(ZERO)} studentů s G3 = 0).
        Tito studenti netvoří plynulé pokračování rozdělení, ale samostatnou skupinu.
        Pravděpodobně kurz nedokončili (rozbor v kap. 6). Průměr G3 všech studentů je
        {nf(df['G3'].mean())}, bez nul {nf(d['G3'].mean())}.""",
        "známka má normální rozdělení.", "známka nemá normální rozdělení.",
        "Shapiro–Wilkův test normality (přednáška VMM-2), vhodný pro spojitou proměnnou a n &lt; 5000. "
        "Tři testy najednou → <b>Holmova korekce</b>.",
        "; ".join(f"{g}: W = {nf(w, 3)}, p<sub>Holm</sub> {fp(pa)[2:]}" for g, w, pa in zip(GR, sh_w, sh_adj)),
        "H0 zamítáme u všech tří známek (p<sub>Holm</sub> &lt; 0,05). Rozdělení známek není normální, "
        "hlavně kvůli nulám a diskrétní škále. Pro skupinová srovnání s G3 proto používáme převážně "
        "neparametrické testy (Mann–Whitney, Kruskal–Wallis, Spearman)." if (sh_adj < ALPHA).all() else
        "Normalitu nelze u všech známek zamítnout.",
        "3 testy, Holm", f"{int((sh_adj < ALPHA).sum())}/3 zamítnuto")

# --- Obr: Q-Q graf G3 bez nul
fig, ax = plt.subplots(figsize=(5.6, 4.6))
(osm, osr), (slope, inter, _) = stats.probplot(d["G3"], dist="norm")
ax.plot(osm, osr, "o", color=PAL[1], ms=4, alpha=0.6, label="data")
ax.plot(osm, slope * osm + inter, color=PAL[2], lw=2, label="normální rozdělení")
ax.set_xlabel("teoretické kvantily N(0, 1)")
ax.set_ylabel("výběrové kvantily G3")
ax.set_title("Q-Q graf G3 (bez nulových známek)")
ax.legend()
k2 = stats.normaltest(d["G3"])
sk, ku = stats.skew(d["G3"]), stats.kurtosis(d["G3"])
add_fig(body, fig, "qq_g3", "Q-Q graf finální známky G3 (n = %d)" % N,
        f"""Po vyřazení nul leží body téměř na přímce. Odchylky jsou malé a jsou vidět hlavně jako
        „schody“, protože G3 nabývá jen celých hodnot. Šikmost je {nf(sk)} a špičatost {nf(ku)},
        obojí blízko 0. Prakticky je tedy G3 bez nul přibližně normální. Odchylka od normality
        v obr. 2 tedy byla způsobená hlavně nulami (přednáška VMM-2: testy normality doplňovat
        vizuální kontrolou).""",
        "G3 (bez nul) má normální rozdělení.", "G3 (bez nul) nemá normální rozdělení.",
        "D'Agostino–Pearsonův K² test (kombinuje šikmost a špičatost; odpovídá tomu, co ukazuje Q-Q graf).",
        f"K² = {nf(k2.statistic)}, {fp(k2.pvalue)}; šikmost {nf(sk)}, špičatost {nf(ku)}",
        concl(k2.pvalue, "Odchylka od normality je statisticky významná, ale věcně malá "
                         "(diskrétní škála). Parametrické metody (lineární regrese, ANOVA) jsou "
                         "díky velkému n použitelné, výsledky ale ověřujeme i neparametricky.",
              "G3 bez nul lze považovat za přibližně normálně rozdělenou, takže parametrické metody "
              "(lineární regrese, ANOVA) jsou pro ni použitelné. Shapiro–Wilk je na diskrétní hodnoty "
              f"citlivější (W = {nf(stats.shapiro(d['G3']).statistic, 3)}, {fp(stats.shapiro(d['G3']).pvalue)}), "
              "proto u skupinových srovnání kontrolujeme normalitu ve skupinách a případně volíme neparametrický test."),
        fp(k2.pvalue), verdict_of(k2.pvalue))

# --- Obr: histogramy věku a absencí
fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
axes[0].hist(df["age"].dropna(), bins=np.arange(14.5, 23, 1), color=PAL[3], edgecolor="white")
axes[0].set_title("Věk")
axes[0].set_xlabel("věk (roky)")
axes[0].set_ylabel("počet studentů")
axes[1].hist(df["absences"].dropna(), bins=np.arange(-0.5, 33.5, 1), color=PAL[4], edgecolor="white")
axes[1].set_title("Absence")
axes[1].set_xlabel("počet absencí")
fig.tight_layout()
st_age, st_abs = stats.skewtest(df["age"].dropna()), stats.skewtest(df["absences"].dropna())
sk_adj = holm([st_age.pvalue, st_abs.pvalue])
n_abs = int(df["absences"].notna().sum())
add_fig(body, fig, "histogramy_vek_absence", "Histogramy věku a počtu absencí",
        f"""Věk je soustředěný mezi 15 a 18 lety, starších studentů je jen několik.
        Absence jsou silně zešikmené doprava: většina studentů má 0–8 absencí (medián
        {nf(df['absences'].median(), 0)}), několik jich má přes 20. Zajímavé je, že sudé počty jsou
        mnohem častější než liché, zřejmě se zapisují po dvouhodinových blocích. Kvůli šikmosti
        absencí používáme v korelacích Spearmanův koeficient.""",
        "šikmost rozdělení je nulová (rozdělení je symetrické).",
        "rozdělení je zešikmené.",
        "Test šikmosti (D'Agostino skewtest), přímo testuje symetrii, kterou ukazuje histogram. "
        "Dva testy → <b>Holmova korekce</b>.",
        f"věk: šikmost {nf(stats.skew(df['age'].dropna()))}, z = {nf(st_age.statistic)}, "
        f"p<sub>Holm</sub> {fp(sk_adj[0])[2:]}; absence (n = {n_abs}): šikmost "
        f"{nf(stats.skew(df['absences'].dropna()))}, z = {nf(st_abs.statistic)}, p<sub>Holm</sub> {fp(sk_adj[1])[2:]}",
        f"Absence: {'H0 zamítáme' if sk_adj[1] < ALPHA else 'H0 nezamítáme'} (silné pravostranné zešikmení). "
        f"Věk: {'H0 zamítáme' if sk_adj[0] < ALPHA else 'H0 nezamítáme'}, šikmost je ale malá.",
        "2 testy, Holm", f"{int((sk_adj < ALPHA).sum())}/2 zamítnuto")

# --- Obr: boxploty G1, G2, G3 (párová data) – Friedman
long = d[GR].melt(var_name="známka", value_name="hodnota")
fig, ax = plt.subplots(figsize=(6.5, 4.3))
sns.boxplot(data=long, x="známka", y="hodnota", hue="známka", palette=PAL[:3], legend=False,
            width=0.55, fliersize=3, ax=ax)
ax.set_xlabel("")
ax.set_ylabel("známka (0–20)")
ax.set_title("Známky během roku (n = %d)" % N)
fr = stats.friedmanchisquare(d["G1"], d["G2"], d["G3"])
pw = []
for a, b in [("G1", "G2"), ("G2", "G3"), ("G1", "G3")]:
    pw.append((f"{a}–{b}", stats.wilcoxon(d[a], d[b]).pvalue, (d[b] - d[a]).mean()))
pw_adj = holm([x[1] for x in pw])
add_fig(body, fig, "boxplot_g1_g2_g3", "Boxploty známek G1, G2 a G3",
        f"""Krabicové grafy ukazují medián, kvartily a odlehlé hodnoty. Mediány jsou
        {nf(d['G1'].median(), 0)} → {nf(d['G2'].median(), 0)} → {nf(d['G3'].median(), 0)} a průměry
        {nf(gm['G1'])} → {nf(gm['G2'])} → {nf(gm['G3'])}. Známky se během roku mírně zlepšují a rozptyl
        se příliš nemění. Odlehlé hodnoty dole jsou jednotlivci s velmi nízkými známkami.""",
        "rozdělení G1, G2 a G3 jsou stejná (známky se během roku nemění).",
        "alespoň jedna známka se systematicky liší od ostatních.",
        "Friedmanův test, neparametrická obdoba ANOVA pro opakovaná měření (stejní studenti "
        "třikrát, známky nejsou normální). Post-hoc párové Wilcoxonovy testy s <b>Holmovou korekcí</b>.",
        f"χ² = {nf(fr.statistic)}, {fp(fr.pvalue)}; post-hoc: " +
        "; ".join(f"{n_}: průměrný rozdíl {nf(md)}, p<sub>Holm</sub> {fp(pa)[2:]}" for (n_, _, md), pa in zip(pw, pw_adj)),
        concl(fr.pvalue, "Známky se během roku statisticky významně mění (mírný růst), rozdíly jsou "
                         "ale v řádu desetin bodu.", "Známky se během roku nemění."),
        fp(fr.pvalue), verdict_of(fr.pvalue))

# --- Obr: chí-kvadrát diagram (Mahalanobis) pro (G1, G2, G3)
Xg = d[GR].values.astype(float)
Xc = Xg - Xg.mean(0)
D2 = np.einsum("ij,jk,ik->i", Xc, np.linalg.inv(np.cov(Xg, rowvar=False)), Xc)
D2s = np.sort(D2)
q = stats.chi2.ppf((np.arange(1, N + 1) - 0.5) / N, df=3)
crit = stats.chi2.ppf(0.975, 3)
n_out = int((D2 > crit).sum())
m_sk, m_df, m_psk, m_kz, m_pk = mardia(Xg)
top_d2 = ", ".join(f"G1 = {int(a)}, G2 = {int(b)}, G3 = {int(c)}" for a, b, c in Xg[np.argsort(-D2)[:3]])
fig, ax = plt.subplots(figsize=(5.6, 4.6))
ax.plot(q, D2s, "o", color=PAL[5], ms=4, alpha=0.6, label="studenti")
lim = max(q.max(), D2s.max())
ax.plot([0, q.max()], [0, q.max()], color=PAL[0], lw=2, label="y = x")
ax.set_xlabel("kvantily χ² (3 stupně volnosti)")
ax.set_ylabel("Mahalanobisova vzdálenost D²")
ax.set_title("χ² diagram známek G1, G2, G3")
ax.legend()
add_fig(body, fig, "chi2_diagram", "χ² diagram – vícerozměrná normalita trojice G1, G2, G3",
        f"""Graf z přednášky VMM-2 porovnává čtverce Mahalanobisových vzdáleností studentů od centroidu
        s kvantily rozdělení χ²(3). Při vícerozměrné normalitě by body ležely na přímce y = x.
        Většina bodů přímku sleduje a nad 97,5% kvantilem χ²(3) leží {n_out} studentů ({pct(n_out / N)},
        očekávaných 2,5 %). Několik bodů je ale extrémně daleko (D² až {nf(D2.max(), 0)}). Jsou to
        studenti s nezvyklou kombinací známek: {top_d2}. Jde o vícerozměrně odlehlé hodnoty,
        které by v jednorozměrných histogramech nebyly vidět.""",
        "(G1, G2, G3) má trojrozměrné normální rozdělení.",
        "trojice známek nemá vícerozměrné normální rozdělení.",
        "Mardiův test vícerozměrné šikmosti a špičatosti. Zobecňuje šikmost a špičatost na více "
        "rozměrů a navazuje na χ² diagram (oba vycházejí z Mahalanobisovy vzdálenosti).",
        f"šikmost: χ² = {nf(m_sk)} (df = {m_df:.0f}), {fp(m_psk)}; špičatost: z = {nf(m_kz)}, {fp(m_pk)}",
        concl(min(m_psk, m_pk), "Vícerozměrná normalita je porušená, hlavně kvůli těžkým koncům "
                                "(několika odlehlým kombinacím známek). Při regresi G3 ~ G1 + G2 proto kontrolujeme rezidua.",
              "Vícerozměrnou normalitu nelze zamítnout."),
        f"{fp(min(m_psk, m_pk))}", verdict_of(min(m_psk, m_pk)))

# --- Obr: binární proměnné
groups_bin = {"demografie": ["school", "sex", "address"],
              "rodina": ["famsize", "Pstatus", "famsup"],
              "škola": ["schoolsup", "paid", "activities", "nursery", "higher"],
              "osobní": ["internet", "romantic"]}
gcol = dict(zip(groups_bin, [SET2[0], SET2[1], SET2[2], SET2[3]]))
labs, vals, cols, pvals = [], [], [], []
for gname, vs in groups_bin.items():
    for c in vs:
        s = df[c].dropna()
        pos = list(BIN_MAP[c])[1]
        k_ = int((s == pos).sum())
        labs.append(f"{LAB[c].split(' (')[0]}: {LEVELS[c][pos]}")
        vals.append(100 * k_ / len(s))
        cols.append(gcol[gname])
        pvals.append(stats.chisquare([k_, len(s) - k_]).pvalue)
p_bin = holm(pvals)
fig, ax = plt.subplots(figsize=(8, 5.4))
yy = np.arange(len(labs))[::-1]
ax.barh(yy, vals, color=cols, height=0.65)
ax.axvline(50, color="#555", ls="--", lw=1, label="50 %")
ax.set_yticks(yy, labs)
ax.set_xlim(0, 100)
ax.set_xlabel("podíl studentů (%)")
ax.set_title("Binární proměnné")
ax.grid(axis="y", visible=False)
from matplotlib.patches import Patch  # noqa: E402
ax.legend(handles=[Patch(color=v, label=k) for k, v in gcol.items()] +
          [plt.Line2D([], [], color="#555", ls="--", label="50 %")], loc="lower right", fontsize=9)
bal = [labs[i] for i in range(len(labs)) if p_bin[i] >= ALPHA]
add_fig(body, fig, "binarni_promenne", "Podíly kategorií binárních proměnných",
        f"""Některé binární proměnné jsou velmi nevyrovnané: placené doučování má jen
        {nf(vals[labs.index([l for l in labs if l.startswith('placené')][0])], 0)} % studentů,
        školní podporu {nf(vals[[i for i, l in enumerate(labs) if l.startswith('podpora školy')][0]], 0)} %,
        naopak na VŠ chce {nf(vals[[i for i, l in enumerate(labs) if l.startswith('chce')][0]], 0)} %.
        U takových proměnných je malá skupina „vzácných“ studentů, a proto budou mít testy
        a modely nízkou sílu. Vyrovnané (blízko 50 %) jsou jen: {', '.join(bal) if bal else 'žádné'}.""",
        "obě kategorie proměnné jsou zastoupeny stejně (50 : 50).",
        "jedna kategorie převažuje.",
        "χ² test dobré shody (kategoriální data, očekávané četnosti &gt; 5). 13 testů → <b>Holmova korekce</b>.",
        f"H0 zamítnuta u {int((p_bin < ALPHA).sum())} z 13 proměnných (p<sub>Holm</sub> &lt; 0,05).",
        f"Kromě proměnných {', '.join(bal) if bal else '–'} je zastoupení kategorií významně nevyrovnané.",
        "13 testů, Holm", f"{int((p_bin < ALPHA).sum())}/13 zamítnuto")

# --- Obr: ordinální proměnné
fig, axes = plt.subplots(3, 4, figsize=(12.5, 8))
p_ord = []
for ax, c in zip(axes.flat, ORD):
    vc = df[c].value_counts().sort_index()
    lv = list(range(int(RANGES[c][0]), int(RANGES[c][1]) + 1))
    vc = vc.reindex(lv, fill_value=0)
    ax.bar([str(v) for v in lv], vc.values, color=seq_colors(len(lv)), edgecolor="white")
    ax.set_title(LAB[c], fontsize=11)
    p_ord.append(stats.chisquare(vc.values).pvalue)
for ax in axes[:, 0]:
    ax.set_ylabel("počet")
axes.flat[-1].axis("off")
fig.suptitle("Ordinální proměnné (hodnota na škále)", fontweight="bold")
fig.tight_layout()
p_ord = holm(p_ord)
add_fig(body, fig, "ordinalni_promenne", "Četnosti ordinálních proměnných",
        f"""Sloupce jsou obarvené od nejnižší (fialová) po nejvyšší úroveň škály (žlutá).
        Většina studentů má nulový počet neúspěchů ({pct((df['failures'] == 0).mean(), 0)}), studuje
        do 5 hodin týdně a alkohol ve všední dny pije jen minimálně (úroveň 1:
        {pct((df['Dalc'] == 1).mean(), 0)}). O víkendu je spotřeba alkoholu rozprostřenější.
        Vztahy v rodině jsou většinou dobré (4–5). Vzdělání matky je rozložené rovnoměrněji
        než vzdělání otce.""",
        "všechny úrovně škály jsou zastoupeny stejně často (rovnoměrné rozdělení).",
        "některé úrovně jsou častější než jiné.",
        "χ² test dobré shody s rovnoměrným rozdělením. 11 testů → <b>Holmova korekce</b>.",
        f"H0 zamítnuta u {int((p_ord < ALPHA).sum())} z 11 proměnných.",
        "Žádná ordinální proměnná není rozložená rovnoměrně, odpovědi se soustředí na typické hodnoty. "
        "Proto na škálách 1–5 nepoužíváme IQR pravidlo pro odlehlé hodnoty: odstranilo by reálné, jen méně časté odpovědi."
        if (p_ord < ALPHA).all() else "Část proměnných je rozložená rovnoměrně.",
        "11 testů, Holm", f"{int((p_ord < ALPHA).sum())}/11 zamítnuto")

# --- Obr: nominální proměnné
fig, axes = plt.subplots(2, 2, figsize=(11, 6.5))
for ax, c in zip(axes.flat, NOM):
    vc = df[c].value_counts()
    ax.bar([LEVELS[c][k] for k in vc.index], vc.values, color=SET2[:len(vc)], edgecolor="white")
    ax.set_title(LAB[c], fontsize=11)
    ax.tick_params(axis="x", labelrotation=20)
for ax in axes[:, 0]:
    ax.set_ylabel("počet studentů")
fig.tight_layout()
ct = pd.crosstab(df["Mjob"], df["Fjob"])
chi = stats.chi2_contingency(ct)
cv_mf = cramers_v(ct)
low_exp = int((chi.expected_freq < 5).sum())
same_job = (df["Mjob"] == df["Fjob"]).mean()
diag_ratio = pd.Series({k: ct.loc[k, k] / chi.expected_freq[list(ct.index).index(k), list(ct.columns).index(k)]
                        for k in ct.index if k in ct.columns}).sort_values(ascending=False)
add_fig(body, fig, "nominalni_promenne", "Četnosti nominálních proměnných",
        f"""Nejčastější kategorie povolání matky i otce je „jiné“. Matky jsou častěji v domácnosti
        nebo ve školství, otcové častěji ve službách. Školu studenti nejčastěji vybírali kvůli nabídce
        kurzů a zákonným zástupcem je nejčastěji matka. Zajímá nás, zda povolání matky a otce spolu
        souvisejí: stejné povolání má {pct(same_job, 0)} párů rodičů.""",
        "povolání matky a povolání otce jsou nezávislá.",
        "povolání matky a otce spolu souvisejí.",
        "χ² test nezávislosti v kontingenční tabulce 5 × 5 (obě proměnné nominální); síla vztahu "
        f"Cramérovo V. Očekávaná četnost &lt; 5 je v {low_exp} z 25 buněk, test je tedy orientační.",
        f"χ² = {nf(chi.statistic)}, df = {chi.dof}, {fp(chi.pvalue)}, Cramérovo V = {nf(cv_mf)}",
        concl(chi.pvalue, f"Povolání rodičů spolu souvisejí, vztah je slabý až středně silný (V = {nf(cv_mf)}). "
                          f"Rodiče často pracují ve stejném oboru, nejvíce v oborech {LEVELS['Mjob'][diag_ratio.index[0]]} "
                          f"({nf(diag_ratio.iloc[0], 1)}× častěji, než by odpovídalo nezávislosti) a "
                          f"{LEVELS['Mjob'][diag_ratio.index[1]]} ({nf(diag_ratio.iloc[1], 1)}×).",
              "Povolání rodičů jsou nezávislá."),
        fp(chi.pvalue), verdict_of(chi.pvalue))

# ════════════════════════════════════════════════════════════════════════════
# 4. Vztahy mezi proměnnými
# ════════════════════════════════════════════════════════════════════════════
print("Kapitola 4 – vztahy")
body = section("vztahy", "4. Vztahy mezi proměnnými (korelace, srovnání skupin)")
para(body, """Podle přednášky VMM-4 zkoumáme vztahy dvojic proměnných korelační maticí
a srovnáním G3 mezi skupinami (podle pohlaví, školy, vzdělání rodičů apod.). Kvůli
nenormalitě a ordinálním škálám preferujeme Spearmanovu korelaci a neparametrické testy.
Kde jsou splněné předpoklady, nebo kde to přímo odpovídá přednášce (ANOVA + Tukey HSD),
používáme i parametrické testy.""")

# --- Obr: korelační matice
CV = DESC + GR
EG = EA.copy()
EG.loc[~POS, "G3"] = np.nan          # G3 = 0 není známka → v dvojicích s G3 se tito studenti nepoužijí
C = EG[CV].corr(method="spearman")
pmat = []
pairs = []
for i in range(len(CV)):
    for j in range(i + 1, len(CV)):
        sub = EG[[CV[i], CV[j]]].dropna()
        r = stats.spearmanr(sub.iloc[:, 0], sub.iloc[:, 1])
        pmat.append(r.pvalue)
        pairs.append((CV[i], CV[j], r.statistic))
padj_c = holm(pmat)
n_sig = int((padj_c < ALPHA).sum())
nong = [(a, b, r, p) for (a, b, r), p in zip(pairs, padj_c) if not (a in GR and b in GR)]
top = sorted(nong, key=lambda x: -abs(x[2]))[:7]
Cp = EG[CV].corr(method="pearson")
fig, ax = plt.subplots(figsize=(11, 9.3))
sns.heatmap(C.rename(index=LAB, columns=LAB), cmap=DIV, vmin=-1, vmax=1, center=0, square=True,
            linewidths=0.4, linecolor="white", cbar_kws={"label": "Spearmanův ρ", "shrink": 0.75}, ax=ax)
ax.set_title("Spearmanova korelační matice")
add_fig(body, fig, "korelacni_matice", "Korelační matice (Spearman) všech popisných proměnných a známek",
        f"""Zelená znamená kladný vztah, růžová záporný, bílá žádný. Dvojice bez G3 počítáme na všech
        {NA_} studentech, dvojice s G3 na {N} studentech s G3 &gt; 0. Nejvýraznější je blok G1–G2–G3
        (ρ = {nf(C.loc['G1', 'G2'])} až {nf(C.loc['G2', 'G3'])}). Mimo známky jsou korelace převážně slabé.
        Nejsilnější páry: """ + "; ".join(f"{LAB[a]} – {LAB[b]} (ρ = {nf(r)})" for a, b, r, _ in top) +
        f""". Proměnné tedy nejsou silně redundantní, ale tvoří menší skupiny (alkohol + chození ven,
        vzdělání rodičů, škola + bydliště). Pearsonova a Spearmanova matice se liší nejvýše o
        {nf(np.nanmax(np.abs(Cp.values - C.values)))}, závěry tedy na volbě koeficientu nezávisí.""",
        "mezi dvojicí proměnných není monotónní vztah (ρ = 0), pro každou ze všech dvojic.",
        "ρ ≠ 0.",
        f"Test významnosti Spearmanova korelačního koeficientu (ordinální a nenormální proměnné, "
        f"přednáška VMM-4). {len(pmat)} testů najednou → <b>Holmova korekce</b>.",
        f"Po korekci je významných {n_sig} z {len(pmat)} dvojic ({pct(n_sig / len(pmat), 0)}).",
        f"H0 zamítáme u {n_sig} dvojic. Ostatní korelace jsou tak slabé, že je od nuly nelze odlišit.",
        f"{len(pmat)} testů, Holm", f"{n_sig}/{len(pmat)} zamítnuto")

# --- Obr: korelace s G3
rho = []
for c in DESC:
    sub = E[[c, "G3"]].dropna()
    r = stats.spearmanr(sub[c], sub["G3"])
    rho.append((c, r.statistic, r.pvalue))
rho = pd.DataFrame(rho, columns=["var", "rho", "p"])
rho["p_holm"] = holm(rho["p"])
rho = rho.sort_values("rho")
fig, ax = plt.subplots(figsize=(8, 7.5))
ax.barh([LAB[c] for c in rho["var"]], rho["rho"], color=[TYPE_COLOR[var_type(c)] for c in rho["var"]],
        height=0.7)
ax.axvline(0, color="#333", lw=0.8)
ax.set_xlabel("Spearmanův ρ s G3")
ax.set_title("Korelace popisných proměnných s G3")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Patch(color=TYPE_COLOR[t], label=t) for t in ["binární", "ordinální", "numerická"]],
          loc="lower right")
sig = rho[rho["p_holm"] < ALPHA].sort_values("rho", key=abs, ascending=False)
neg = sig[sig.rho < 0]
posv = sig[sig.rho > 0]
add_fig(body, fig, "korelace_s_g3", "Spearmanova korelace každé popisné proměnné s G3",
        f"""Nejsilněji s G3 souvisí <b>{LAB[sig.iloc[0]['var']]}</b> (ρ = {nf(sig.iloc[0]['rho'])}),
        dále {', '.join(f'{LAB[v]} ({nf(r)})' for v, r in zip(sig['var'][1:5], sig['rho'][1:5]))}.
        Kladně s G3 souvisí: {', '.join(LAB[v] for v in posv['var'])}.
        Záporně: {', '.join(LAB[v] for v in neg['var'])}. Všechny korelace jsou ale nejvýše
        středně silné (|ρ| ≤ {nf(sig['rho'].abs().max())}). Žádný jednotlivý faktor tedy G3
        sám nevysvětluje.""",
        "mezi proměnnou a G3 není monotónní vztah (ρ = 0).", "ρ ≠ 0.",
        "Test Spearmanova ρ (ordinální/binární proměnné, G3 není normální). 26 testů → <b>Holmova korekce</b>.",
        f"Významných po korekci: {len(sig)} z 26. Nevýznamné: "
        f"{', '.join(LAB[v] for v in rho[rho.p_holm >= ALPHA]['var'])}.",
        f"H0 zamítáme u {len(sig)} proměnných. Ty jsou kandidáty na prediktory v modelu (kap. 7).",
        "26 testů, Holm", f"{len(sig)}/26 zamítnuto")

# --- Obr: absence vs G3 (2D histogram)
sub = d[["absences", "G3"]].dropna()
fig, ax = plt.subplots(figsize=(7, 4.6))
h = ax.hist2d(sub["absences"], sub["G3"], bins=[np.arange(-0.5, 33.5, 1), np.arange(0.5, 20.5, 1)],
              cmap=SEQ, cmin=1)
fig.colorbar(h[3], ax=ax, label="počet studentů")
ax.set_xlabel("počet absencí")
ax.set_ylabel("G3")
ax.set_title("Absence a finální známka")
ax.grid(False)
rs = stats.spearmanr(sub["absences"], sub["G3"])
rp = stats.pearsonr(sub["absences"], sub["G3"])
add_fig(body, fig, "absence_g3", "Hustotní mapa: počet absencí vs. G3",
        f"""Každá buňka je jedna kombinace (absence, G3), barva udává počet studentů (žlutá = nejvíc).
        Nejhustší oblast je u 0–4 absencí a známek 10–14. S rostoucími absencemi známky mírně
        klesají a hlavně ubývá vysokých známek, vztah je ale slabý a rozptyl velký.
        n = {len(sub)} (bez chybějících absencí).""",
        "mezi počtem absencí a G3 není monotónní vztah (ρ = 0).", "ρ ≠ 0.",
        "Spearmanova korelace (absence jsou silně zešikmené, viz obr. 4). Pearson uveden pro srovnání.",
        f"Spearman ρ = {nf(rs.statistic)}, {fp(rs.pvalue)}; Pearson r = {nf(rp.statistic)}, {fp(rp.pvalue)}",
        concl(rs.pvalue, "Více absencí souvisí s nižší známkou, vztah je ale slabý: absence vysvětlují "
                         f"jen asi {nf(100 * rs.statistic ** 2, 0)} % variability pořadí G3.",
              "Vztah absencí a G3 se neprokázal."),
        fp(rs.pvalue), verdict_of(rs.pvalue))


def box_groups(var, order, labels, colors, title, xlabel, kind="box", figsize=(6.5, 4.3)):
    sub = d[[var, "G3"]].dropna().copy()
    sub["g"] = sub[var].map(dict(zip(order, labels)))
    fig, ax = plt.subplots(figsize=figsize)
    if kind == "box":
        sns.boxplot(data=sub, x="g", y="G3", hue="g", order=labels, hue_order=labels, palette=colors,
                    legend=False, width=0.6, fliersize=3, ax=ax)
    else:
        sns.violinplot(data=sub, x="g", y="G3", hue="g", order=labels, hue_order=labels, palette=colors,
                       legend=False, inner="quartile", cut=0, ax=ax)
    ax.set_xlabel(xlabel)
    ax.set_ylabel("G3")
    ax.set_title(title)
    groups = [sub.loc[sub["g"] == lab_, "G3"] for lab_ in labels]
    return fig, groups


def grp_desc(groups, labels):
    return ", ".join(f"{esc(l_)}: n = {len(g)}, medián {nf(g.median(), 0)}, průměr {nf(g.mean())}"
                     for l_, g in zip(labels, groups))


# --- Obr: failures
lv = ["0", "1", "2", "3"]
fig, grp = box_groups("failures", [0, 1, 2, 3], lv, seq_colors(4), "G3 podle počtu dřívějších neúspěchů",
                      "počet dřívějších neúspěchů")
t = k_group(grp)
post = pairwise_mw(grp, lv)
add_fig(body, fig, "g3_failures", "Boxploty G3 podle počtu dřívějších neúspěchů",
        f"""Studenti bez předchozího neúspěchu mají medián G3 {nf(grp[0].median(), 0)}, už jeden neúspěch
        znamená pokles mediánu na {nf(grp[1].median(), 0)}. Mezi 1, 2 a 3 neúspěchy jsou rozdíly menší
        (skupiny jsou ale malé). Je to nejsilnější jednotlivý negativní faktor v datech.
        ({grp_desc(grp, lv)})""",
        "G3 má ve všech skupinách stejné rozdělení (počet neúspěchů s G3 nesouvisí).",
        "alespoň jedna skupina se v G3 liší.",
        f"{t['name']}: {t['why']}. Post-hoc párové Mann–Whitneyho testy s <b>Holmovou korekcí</b>.",
        f"{t['stat']}, {fp(t['p'])}, {t['eff']}; post-hoc: " +
        "; ".join(f"{a}: p<sub>Holm</sub> {fp(p_)[2:]}" for a, p_ in post),
        concl(t["p"], "Počet neúspěchů s G3 významně souvisí. Post-hoc testy: významně se liší "
                      + ", ".join(a for a, p_ in post if p_ < ALPHA) + "; ostatní páry ne. "
                      + ("Rozhodující je tedy, zda student už někdy neuspěl, ne kolikrát."
                         if all(a.startswith("0 vs") for a, p_ in post if p_ < ALPHA) else ""),
              "Rozdíl se neprokázal."),
        fp(t["p"]), verdict_of(t["p"]))

# --- Obr: studytime (violin)
lv = ["< 2 h", "2–5 h", "5–10 h", "> 10 h"]
fig, grp = box_groups("studytime", [1, 2, 3, 4], lv, seq_colors(4, SEQ2), "G3 podle času na studium",
                      "čas na studium týdně", kind="violin")
t = k_group(grp)
post = pairwise_mw(grp, lv)
add_fig(body, fig, "g3_studytime", "Violin ploty G3 podle týdenního času na studium",
        f"""Violin plot ukazuje celý tvar rozdělení, čárkované čáry jsou kvartily. S delší dobou studia
        se rozdělení posouvá k vyšším známkám, mezi 5–10 h a &gt; 10 h už ale rozdíl není
        (skupina &gt; 10 h je malá). ({grp_desc(grp, lv)})""",
        "G3 má ve všech skupinách stejné rozdělení.", "alespoň jedna skupina se liší.",
        f"{t['name']}: {t['why']}. Post-hoc Mann–Whitney s <b>Holmovou korekcí</b>.",
        f"{t['stat']}, {fp(t['p'])}, {t['eff']}; post-hoc: " +
        "; ".join(f"{a}: p<sub>Holm</sub> {fp(p_)[2:]}" for a, p_ in post),
        concl(t["p"], "Čas na studium s G3 souvisí. Významně se liší páry: "
                      + ", ".join(a for a, p_ in post if p_ < ALPHA) + ". Nejhorší výsledky mají "
                      "studenti s méně než 2 h studia týdně.",
              "Rozdíl se neprokázal."),
        fp(t["p"]), verdict_of(t["p"]))

# --- Obr: Medu – ANOVA + Tukey
d["Medu_g"] = d["Medu"].map({0: 1, 1: 1, 2: 2, 3: 3, 4: 4})
lv = ["0–1 (nejvýše základní)", "2 (2. stupeň ZŠ)", "3 (střední)", "4 (vysokoškolské)"]
sub = d[["Medu_g", "G3"]].copy()
sub["g"] = sub["Medu_g"].map(dict(zip([1, 2, 3, 4], lv)))
fig, ax = plt.subplots(figsize=(7.5, 4.3))
sns.boxplot(data=sub, x="g", y="G3", hue="g", order=lv, hue_order=lv, palette=seq_colors(4),
            legend=False, width=0.6, fliersize=3, ax=ax)
ax.set_xlabel("vzdělání matky")
ax.set_ylabel("G3")
ax.set_title("G3 podle vzdělání matky")
ax.tick_params(axis="x", labelsize=9)
grp = [sub.loc[sub.g == l_, "G3"].values for l_ in lv]
an = stats.f_oneway(*grp)
lev = stats.levene(*grp)
kw = stats.kruskal(*grp)
tk = stats.tukey_hsd(*grp)
allv = np.concatenate(grp)
eta2 = sum(len(g) * (g.mean() - allv.mean()) ** 2 for g in grp) / ((allv - allv.mean()) ** 2).sum()
short = ["0–1", "2", "3", "4"]
tk_txt = "; ".join(f"{short[i]} vs {short[j]}: {fp(tk.pvalue[i, j])}"
                   for i in range(4) for j in range(i + 1, 4) if tk.pvalue[i, j] < ALPHA)
add_fig(body, fig, "g3_medu", "Boxploty G3 podle vzdělání matky",
        f"""Studenti, jejichž matka má vysokoškolské vzdělání, mají výrazně vyšší G3 (průměr
        {nf(grp[3].mean())}) než ostatní skupiny ({nf(grp[0].mean())}, {nf(grp[1].mean())},
        {nf(grp[2].mean())}). Mezi nižšími stupni vzdělání jsou rozdíly malé. Kategorie 0 (žádné
        vzdělání, n = {int((d['Medu'] == 0).sum())}) je sloučená s kategorií 1, protože je příliš malá.""",
        "průměrná G3 je stejná ve všech skupinách podle vzdělání matky.",
        "alespoň jedna skupina má jinou průměrnou G3.",
        f"Jednofaktorová ANOVA s post-hoc Tukey HSD (mnohonásobné porovnání, přednáška VMM-4). "
        f"Levene {fp(lev.pvalue)} (rozptyly {'srovnatelné' if lev.pvalue >= ALPHA else 'se liší'}). "
        f"Normalita ve skupinách není dokonalá, ANOVA je ale při velkých skupinách robustní. Pro jistotu "
        f"výsledek ověřujeme i neparametrickým Kruskal–Wallisovým testem.",
        f"ANOVA F = {nf(an.statistic)}, {fp(an.pvalue)}, η² = {nf(eta2, 3)}; Kruskal–Wallis "
        f"H = {nf(kw.statistic)}, {fp(kw.pvalue)}; Tukey HSD významné páry: {tk_txt or 'žádné'}",
        concl(an.pvalue, f"Vzdělání matky s G3 souvisí. Podle Tukey HSD se od ostatních odlišuje hlavně "
                         f"skupina s VŠ vzděláním. Efekt je malý (η² = {nf(eta2, 3)}, tj. "
                         f"{nf(100 * eta2, 1)} % rozptylu G3).", "Rozdíl se neprokázal."),
        fp(an.pvalue), verdict_of(an.pvalue))

# --- Obr: higher (violin)
fig, grp = box_groups("higher", ["no", "yes"], ["nechce na VŠ", "chce na VŠ"], [PAL[1], PAL[0]],
                      "G3 podle zájmu o vysokou školu", "", kind="violin", figsize=(5.8, 4.3))
t = two_group(grp[0], grp[1])
add_fig(body, fig, "g3_higher", "Violin ploty G3 podle zájmu o studium na VŠ",
        f"""Studenti, kteří chtějí na VŠ, mají G3 výrazně vyšší (medián {nf(grp[1].median(), 0)}
        vs. {nf(grp[0].median(), 0)}). Celé jejich rozdělení je posunuté nahoru. Skupina „nechce“
        je ale malá (n = {len(grp[0])}). Motivace (nebo dlouhodobě lepší výsledky, které k ní vedou)
        patří k nejsilnějším faktorům.""",
        "rozdělení G3 je v obou skupinách stejné.", "rozdělení G3 se liší.",
        f"{t['name']}: {t['why']}.",
        f"{t['stat']}, {fp(t['p'])}, {t['eff']}",
        concl(t["p"], "Zájem o VŠ souvisí s výrazně vyšší G3 (velký efekt). Kauzalitu ale z dat "
                      "určit nelze.", "Rozdíl se neprokázal."),
        fp(t["p"]), verdict_of(t["p"]))

# --- Obr: 6 binárních proměnných
bvars = ["school", "sex", "address", "internet", "schoolsup", "romantic"]
fig, axes = plt.subplots(2, 3, figsize=(11, 6.8), sharey=True)
res_b = []
for ax, c in zip(axes.flat, bvars):
    o = list(BIN_MAP[c])
    labs_ = [LEVELS[c][k] for k in o]
    sub = d[[c, "G3"]].dropna().copy()
    sub["g"] = sub[c].map(LEVELS[c])
    sns.boxplot(data=sub, x="g", y="G3", hue="g", order=labs_, hue_order=labs_,
                palette=[PAL[1], PAL[0]], legend=False, width=0.55, fliersize=2.5, ax=ax)
    ax.set_title(LAB[c].split(" (")[0], fontsize=11)
    ax.set_xlabel("")
    a, b = sub.loc[sub.g == labs_[0], "G3"], sub.loc[sub.g == labs_[1], "G3"]
    res_b.append((c, labs_, a, b, stats.mannwhitneyu(a, b).pvalue))
for ax in axes[:, 0]:
    ax.set_ylabel("G3")
fig.suptitle("G3 podle binárních proměnných", fontweight="bold")
fig.tight_layout()
pb = holm([r[4] for r in res_b])
rb_txt = "; ".join(f"{LAB[c].split(' (')[0]}: průměr {nf(a.mean())} ({l_[0]}) vs {nf(b.mean())} ({l_[1]}), "
                   f"p<sub>Holm</sub> {fp(p_)[2:]}" for (c, l_, a, b, _), p_ in zip(res_b, pb))
sig_b = [LAB[r[0]].split(" (")[0] for r, p_ in zip(res_b, pb) if p_ < ALPHA]
add_fig(body, fig, "g3_binarni", "Boxploty G3 podle školy, pohlaví, bydliště, internetu, podpory školy a vztahu",
        f"""Šest binárních proměnných, které jsou zajímavé pro výzkumnou otázku 1. Nejvýraznější
        rozdíl je mezi školami: studenti GP mají vyšší G3 než MS. Ženy mají o něco vyšší známky
        než muži, studenti z města a s internetem doma také. Studenti se školní podporou mají
        známky nižší. Podporu zřejmě dostávají právě slabší studenti, nejde tedy o negativní
        účinek podpory. Rozdíly jsou v řádu 1 bodu.""",
        "rozdělení G3 je v obou skupinách stejné (pro každou ze 6 proměnných).",
        "rozdělení G3 se mezi skupinami liší.",
        "Mann–Whitneyův U test (G3 není normální, skupiny jsou nestejně velké). "
        "6 testů → <b>Holmova korekce</b>.",
        rb_txt,
        f"H0 zamítáme u: {', '.join(sig_b) if sig_b else 'žádné'}. "
        f"U ostatních se rozdíl neprokázal.",
        "6 testů, Holm", f"{len(sig_b)}/6 zamítnuto")

# --- Obr: Walc
lv = ["1", "2", "3", "4", "5"]
fig, grp = box_groups("Walc", [1, 2, 3, 4, 5], lv, seq_colors(5, SEQ2), "G3 podle konzumace alkoholu o víkendu",
                      "alkohol o víkendu (1 = velmi málo, 5 = velmi hodně)")
t = k_group(grp)
rw = stats.spearmanr(d["Walc"], d["G3"])
add_fig(body, fig, "g3_walc", "Boxploty G3 podle konzumace alkoholu o víkendu",
        f"""Do úrovně 3 jsou mediány G3 prakticky stejné, u úrovní 4 a 5 (častá konzumace) jsou známky
        nižší. Vztah tedy není lineární: výrazněji se projevuje až vysoká spotřeba.
        ({grp_desc(grp, lv)})""",
        "G3 má ve všech skupinách stejné rozdělení.", "alespoň jedna skupina se liší.",
        f"{t['name']}: {t['why']}. Doplňkově Spearmanova korelace pro monotónní trend.",
        f"{t['stat']}, {fp(t['p'])}, {t['eff']}; Spearman ρ = {nf(rw.statistic)}, {fp(rw.pvalue)}",
        concl(t["p"], "Konzumace alkoholu o víkendu s G3 souvisí, efekt je ale malý a projevuje se "
                      "hlavně u nejvyšších úrovní.", "Rozdíl se neprokázal."),
        fp(t["p"]), verdict_of(t["p"]))

# --- Obr: Walc × pohlaví
sub = d[["sex", "Walc"]].dropna()
ct = pd.crosstab(sub["sex"], sub["Walc"])
prop = ct.div(ct.sum(1), axis=0) * 100
fig, ax = plt.subplots(figsize=(7, 4.2))
x = np.arange(5)
w = 0.38
ax.bar(x - w / 2, prop.loc["F"], width=w, color=PAL[5], label=f"ženy (n = {ct.loc['F'].sum()})")
ax.bar(x + w / 2, prop.loc["M"], width=w, color=PAL[3], label=f"muži (n = {ct.loc['M'].sum()})")
ax.set_xticks(x, ["1", "2", "3", "4", "5"])
ax.set_xlabel("alkohol o víkendu (1 = velmi málo, 5 = velmi hodně)")
ax.set_ylabel("podíl v rámci pohlaví (%)")
ax.set_title("Konzumace alkoholu o víkendu podle pohlaví")
ax.legend()
chi = stats.chi2_contingency(ct)
v_ = cramers_v(ct)
add_fig(body, fig, "walc_sex", "Sloupcový graf: konzumace alkoholu o víkendu podle pohlaví",
        f"""Ženy nejčastěji uvádějí nejnižší úroveň 1 ({nf(prop.loc['F', 1], 0)} %), u mužů je rozdělení
        posunuté k vyšším úrovním (úroveň 4–5: muži {nf(prop.loc['M', [4, 5]].sum(), 0)} %, ženy
        {nf(prop.loc['F', [4, 5]].sum(), 0)} %). Alkohol tak může částečně zprostředkovávat rozdíl
        ve známkách mezi pohlavími (obr. {_FIGNO[0] - 1}–{_FIGNO[0]}).""",
        "konzumace alkoholu o víkendu nezávisí na pohlaví.", "konzumace alkoholu souvisí s pohlavím.",
        "χ² test nezávislosti v kontingenční tabulce 2 × 5 (kategoriální proměnné, všechny očekávané "
        "četnosti ≥ 5); síla vztahu Cramérovo V.",
        f"χ² = {nf(chi.statistic)}, df = {chi.dof}, {fp(chi.pvalue)}, Cramérovo V = {nf(v_)}",
        concl(chi.pvalue, f"Muži pijí o víkendu významně více než ženy (V = {nf(v_)}, středně slabý vztah).",
              "Souvislost se neprokázala."),
        fp(chi.pvalue), verdict_of(chi.pvalue))

# --- Obr: Hotelling T² – škola × (G1, G2, G3)
X1 = d.loc[d.school == "GP", GR].values.astype(float)
X2 = d.loc[d.school == "MS", GR].values.astype(float)
n1, n2 = len(X1), len(X2)
p_ = 3
nn = n1 + n2
dm = X1.mean(0) - X2.mean(0)
S = ((n1 - 1) * np.cov(X1, rowvar=False) + (n2 - 1) * np.cov(X2, rowvar=False)) / (nn - 2)
T2 = n1 * n2 / nn * dm @ np.linalg.solve(S, dm)
F_h = (nn - p_ - 1) / (p_ * (nn - 2)) * T2
p_h = stats.f.sf(F_h, p_, nn - p_ - 1)
fcrit = stats.f.ppf(0.95, p_, nn - p_ - 1)
Fj = (nn - p_ - 1) / (p_ * (nn - 2)) * n1 * n2 / nn * dm ** 2 / np.diag(S)
long = d[["school"] + GR].melt(id_vars="school", var_name="známka", value_name="hodnota")
fig, ax = plt.subplots(figsize=(7, 4.3))
sns.boxplot(data=long, x="známka", y="hodnota", hue="school", palette=[PAL[0], PAL[2]], width=0.6,
            fliersize=2.5, ax=ax)
ax.set_xlabel("")
ax.set_ylabel("známka")
ax.set_title("Známky G1, G2, G3 podle školy")
ax.legend(title="škola")
add_fig(body, fig, "hotelling_skola", "Boxploty G1, G2, G3 podle školy (vícerozměrné srovnání)",
        f"""Studenti školy GP (n = {n1}) mají ve všech třech obdobích vyšší známky než studenti MS
        (n = {n2}). Rozdíl průměrů je {nf(dm[0])}, {nf(dm[1])} a {nf(dm[2])} bodu. Místo tří
        samostatných t-testů testujeme celý vektor známek najednou (přednáška VMM-2).""",
        "vektory středních hodnot (G1, G2, G3) jsou v obou školách stejné.",
        "vektory středních hodnot se liší.",
        "Hotellingův T² test pro dva nezávislé výběry (vícerozměrné zobecnění t-testu; bere v úvahu "
        "korelace mezi G1, G2, G3). Po zamítnutí následují simultánní testy jednotlivých složek "
        "F<sub>j</sub> podle přednášky. Předpoklad vícerozměrné normality je narušen (obr. 6), test je ale "
        "při velkých skupinách robustní.",
        f"T² = {nf(T2)}, F = {nf(F_h)} (df = {p_}, {nn - p_ - 1}), {fp(p_h)}; kritická hodnota "
        f"F<sub>0,95</sub> = {nf(fcrit)}; simultánní testy: F<sub>G1</sub> = {nf(Fj[0])}, F<sub>G2</sub> = {nf(Fj[1])}, "
        f"F<sub>G3</sub> = {nf(Fj[2])}",
        concl(p_h, "Školy se v profilu známek liší. Podle simultánních testů je rozdíl prokázán u "
                   + ", ".join(g for g, f_ in zip(GR, Fj) if f_ > fcrit) + ".",
              "Rozdíl se neprokázal."),
        fp(p_h), verdict_of(p_h))

# --- Obr: VIF
Xv = IMP[DESC].copy()
for c in NOM:
    ref = {"Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother"}[c]
    dm_ = pd.get_dummies(IMP_NOM[c]).astype(float).drop(columns=ref)
    dm_.columns = [f"{LAB[c]}: {LEVELS[c][k]}" for k in dm_.columns]
    Xv = pd.concat([Xv, dm_], axis=1)
XvG = pd.concat([Xv, d[["G1", "G2"]].astype(float)], axis=1)
Rv = np.corrcoef(XvG.values, rowvar=False)
vif = pd.Series(np.diag(np.linalg.inv(Rv)), index=[LAB.get(c, c) for c in XvG.columns]).sort_values()
vif_col = [PAL[0] if v < 5 else (PAL[6] if v < 10 else PAL[2]) for v in vif]
fig, ax = plt.subplots(figsize=(7.5, 9))
ax.barh(vif.index, vif.values, color=vif_col, height=0.7)
ax.set_xlabel("VIF")
ax.set_title("Multikolinearita prediktorů (VIF)")
ax.grid(axis="y", visible=False)
ax.tick_params(axis="y", labelsize=8.5)
ax.legend(handles=[Patch(color=PAL[0], label="< 5 v pořádku"), Patch(color=PAL[6], label="5–10 pozor"),
                   Patch(color=PAL[2], label="> 10 problém")], loc="lower right")
rg = stats.pearsonr(d["G1"], d["G2"])
add_fig(body, fig, "vif", "Faktor zvětšení rozptylu (VIF) všech prediktorů modelu včetně G1 a G2",
        f"""VIF<sub>j</sub> = 1 / (1 − R<sub>j</sub>²), kde R<sub>j</sub>² je podíl vysvětlené variability
        j-tého prediktoru ostatními prediktory (přednáška VMM-4). Nejvyšší VIF mají
        {vif.index[-1]} ({nf(vif.iloc[-1])}) a {vif.index[-2]} ({nf(vif.iloc[-2])}), tj. na hranici pásma
        „vyžaduje pozornost“ (5–10). Žádná proměnná nepřesahuje 10. Všechny popisné proměnné mají
        VIF nejvýše {nf(vif.drop(['G1', 'G2']).max(), 1)}, multikolinearita mezi nimi tedy není problém.
        Zvýšené VIF u G1 a G2 vzniká tím, že spolu silně korelují: v modelu s oběma známkami
        nejde spolehlivě oddělit jejich individuální vliv.""",
        "G1 a G2 spolu lineárně nekorelují (ρ = 0), tj. nejsou zdrojem multikolinearity.",
        "G1 a G2 jsou lineárně korelované.",
        "Test Pearsonova korelačního koeficientu (dvojice s nejvyšším VIF; obě proměnné numerické). "
        "Samotné VIF je popisná míra bez testu.",
        f"r = {nf(rg.statistic, 3)}, {fp(rg.pvalue)}; VIF max = {nf(vif.max())}",
        concl(rg.pvalue, "G1 a G2 jsou silně korelované. Koeficienty u nich v regresi proto mají větší "
                         "nejistotu (viz kap. 6), ostatní prediktory multikolinearitou zatížené nejsou.",
              "Korelace se neprokázala."),
        fp(rg.pvalue), verdict_of(rg.pvalue))

# ════════════════════════════════════════════════════════════════════════════
# 5. Vícerozměrné metody
# ════════════════════════════════════════════════════════════════════════════
print("Kapitola 5 – vícerozměrné metody")
body = section("vicerozmerne", "5. Vícerozměrné metody: PCA, faktorová a shluková analýza, t-SNE")
para(body, f"""Vícerozměrné metody počítáme na 26 popisných proměnných (13 binárních, 11 ordinálních,
věk, absence) po KNN imputaci a standardizaci, <b>n = {NA_} (všichni studenti včetně
{len(ZERO)} s G3 = 0)</b>. <b>Známky G1–G3 do PCA, FA ani shlukování nevstupují</b>, takže není
důvod studenty s nulou vynechávat. G3 slouží jen jako vnější proměnná pro interpretaci, např.
barva bodů nebo srovnání shluků. U studentů s G3 = 0 známku nemáme, proto jsou v grafech
vyznačeni zvlášť (černý křížek) a do testů souvislosti s G3 nevstupují. Nominální proměnné do PCA nezařazujeme, protože PCA předpokládá
numerické proměnné (přednáška VMM-6).""")
pca = PCA().fit(ZSA)
eig = pca.explained_variance_
var_r = pca.explained_variance_ratio_
p_dim = ZSA.shape[1]
pa = np.array([np.linalg.eigvalsh(np.corrcoef(RNG.standard_normal((NA_, p_dim)), rowvar=False))[::-1]
               for _ in range(200)])
pa95 = np.percentile(pa, 95, axis=0)
n_pa = int(np.argmax(eig <= pa95)) if (eig <= pa95).any() else p_dim
n_kaiser = int((eig > 1).sum())
chi_b, df_b, p_b = bartlett_sphericity(ZSA)
kmo_v = kmo(ZSA)

fig, ax = plt.subplots(figsize=(8.5, 4.4))
xs = np.arange(1, p_dim + 1)
ax.bar(xs, eig, color=[PAL[1] if i < n_pa else "#c9c9c9" for i in range(p_dim)], label="vlastní číslo")
ax.plot(xs, pa95, color=PAL[2], marker="o", ms=3.5, lw=1.8, label="paralelní analýza (95. percentil)")
ax.axhline(1, color=PAL[0], ls="--", lw=1.5, label="Kaiserovo kritérium (λ = 1)")
ax.set_xlabel("hlavní komponenta")
ax.set_ylabel("vlastní číslo λ")
ax.set_title("Scree plot PCA")
ax.set_xticks(xs[::2])
ax.legend()
add_fig(body, fig, "scree_plot", "Scree plot – vlastní čísla korelační matice",
        f"""Vlastní čísla klesají pozvolna, bez výrazného „lokte“. První komponenta vysvětluje jen
        {pct(var_r[0])} a první dvě {pct(var_r[:2].sum())} rozptylu. Kaiserovo kritérium ponechává
        {n_kaiser} komponent, přísnější paralelní analýza (porovnání s náhodnými daty) {n_pa} komponent
        (fialově), které dohromady vysvětlují {pct(var_r[:n_pa].sum())}. Informace v datech je tedy
        rozprostřená do mnoha slabých dimenzí: popisné proměnné nemají jednu dominantní společnou
        osu. Vhodnost dat pro PCA/FA měří KMO = {nf(kmo_v, 3)}, což je slabé až průměrné
        (&gt; 0,6 je přijatelné).""",
        "korelační matice je jednotková (proměnné jsou nekorelované a PCA nemá smysl).",
        "mezi proměnnými existují korelace, které lze PCA shrnout.",
        "Bartlettův test sféricity (předpoklad pro PCA i faktorovou analýzu).",
        f"χ² = {nf(chi_b, 1)}, df = {df_b:.0f}, {fp(p_b)}; KMO = {nf(kmo_v, 3)}",
        concl(p_b, "Proměnné jsou korelované a PCA i FA mají smysl. Struktura je ale slabá "
                   "(nízké vlastní hodnoty, KMO jen kolem 0,6).", "PCA nemá smysl."),
        fp(p_b), verdict_of(p_b))

load = pd.DataFrame(pca.components_[:n_pa].T * np.sqrt(eig[:n_pa]), index=DESC,
                    columns=[f"PC{i + 1}" for i in range(n_pa)])
pc_tab = pd.DataFrame({"vlastní číslo": eig[:10], "% rozptylu": 100 * var_r[:10],
                       "kumulativně %": 100 * np.cumsum(var_r[:10])},
                      index=[f"PC{i + 1}" for i in range(10)])
body.append(table_html(pc_tab, dec=2, caption="Tabulka 5: Vlastní čísla a vysvětlený rozptyl prvních 10 komponent."))


def top_load(col, k=5):
    s = load[col].sort_values(key=abs, ascending=False)[:k]
    return ", ".join(f"{LAB[v]} ({nf(x)})" for v, x in s.items())


para(body, f"""<b>Interpretace komponent podle zátěží</b> (korelace proměnné s komponentou):
<br>PC1: {top_load('PC1')}
<br>PC2: {top_load('PC2')}
<br>PC3: {top_load('PC3')}""")

# --- Obr: biplot
scores = pca.transform(ZSA)
fig, ax = plt.subplots(figsize=(8.5, 6.5))
sc = ax.scatter(scores[POS, 0], scores[POS, 1], c=G3A[POS], cmap="turbo", s=20, alpha=0.9, edgecolors="#333333", linewidths=0.25)
ax.scatter(scores[~POS, 0], scores[~POS, 1], marker="x", color="black", s=40, linewidths=1.6,
           label="G3 = 0 (nedokončený kurz)", zorder=5)
ax.legend(loc="lower left", fontsize=9)
fig.colorbar(sc, ax=ax, label="G3")
L2 = load[["PC1", "PC2"]]
topv = (L2 ** 2).sum(1).sort_values(ascending=False).index[:9]
scale = np.abs(scores[:, :2]).max() / np.abs(L2.loc[topv].values).max() * 0.75
# šipky se skoro stejným směrem (rozdíl úhlů < 10°) dostanou společný popisek
ang = {v: np.degrees(np.arctan2(L2.loc[v, "PC2"], L2.loc[v, "PC1"])) for v in topv}
groups_lbl = []
for v in sorted(topv, key=lambda v: ang[v]):
    if groups_lbl and abs(ang[v] - ang[groups_lbl[-1][-1]]) < 10:
        groups_lbl[-1].append(v)
    else:
        groups_lbl.append([v])
for v in topv:
    x_, y_ = L2.loc[v] * scale
    ax.annotate("", xy=(x_, y_), xytext=(0, 0), arrowprops=dict(arrowstyle="->", color="#222", lw=1.4))
for grp_l in groups_lbl:
    v0 = max(grp_l, key=lambda v: (L2.loc[v] ** 2).sum())
    x_, y_ = L2.loc[v0] * scale
    ax.text(x_ * 1.06, y_ * 1.06, "\n".join(LAB[v] for v in grp_l), fontsize=9,
            ha="left" if x_ >= 0 else "right", va="bottom" if y_ >= 0 else "top", color="#111",
            bbox=dict(boxstyle="round,pad=0.2", fc="white", ec="#bbbbbb", alpha=0.9))
xl = ax.get_xlim()
ax.set_xlim(xl[0] - 1.2, xl[1] + 2.2)
yl = ax.get_ylim()
ax.set_ylim(yl[0] - 0.8, yl[1] + 1.8)
ax.axhline(0, color="#999", lw=0.6)
ax.axvline(0, color="#999", lw=0.6)
ax.set_xlabel(f"PC1 ({pct(var_r[0])})")
ax.set_ylabel(f"PC2 ({pct(var_r[1])})")
ax.set_title("PCA biplot (body obarvené podle G3)")
r1 = stats.spearmanr(scores[POS, 0], G3A[POS])
r2 = stats.spearmanr(scores[POS, 1], G3A[POS])
pp = holm([r1.pvalue, r2.pvalue])
add_fig(body, fig, "pca_biplot", "PCA biplot – studenti v rovině PC1 × PC2, šipky = zátěže proměnných",
        f"""Body jsou studenti obarvení podle G3 (tmavě modrá = nízká, zelená/žlutá = střední, červená = vysoká),
        černé křížky jsou studenti s G3 = 0 (korelace s G3 počítáme bez nich, n = {N}). Šipky ukazují
        proměnné s největšími zátěžemi. Proměnné, jejichž šipky míří stejným směrem, spolu kladně
        korelují. PC1 tvoří hlavně: {top_load('PC1', 3)}. PC2 tvoří hlavně: {top_load('PC2', 3)}.
        Body tvoří jeden souvislý mrak bez oddělených skupin. Barvy se ale mění podél PC1: studenti
        na straně {'kladných' if r1.statistic > 0 else 'záporných'} hodnot PC1 mají v průměru vyšší G3.""",
        "skóre komponenty (PC1, resp. PC2) nesouvisí s G3 (ρ = 0).", "ρ ≠ 0.",
        "Spearmanova korelace skóre komponenty s G3 (G3 nenormální). Dva testy → <b>Holmova korekce</b>.",
        f"PC1: ρ = {nf(r1.statistic)}, p<sub>Holm</sub> {fp(pp[0])[2:]}; PC2: ρ = {nf(r2.statistic)}, "
        f"p<sub>Holm</sub> {fp(pp[1])[2:]}",
        f"PC1: {'H0 zamítáme' if pp[0] < ALPHA else 'H0 nezamítáme'}; PC2: "
        f"{'H0 zamítáme' if pp[1] < ALPHA else 'H0 nezamítáme'}. Hlavní osa variability popisných "
        f"proměnných s G3 středně souvisí, i když G3 do PCA nevstupovala. Zázemí a studijní profil "
        f"studenta tedy nese o známce část informace.",
        "2 testy, Holm", f"{int((pp < ALPHA).sum())}/2 zamítnuto")

# --- Faktorová analýza
K_FA = 4
fa = FactorAnalysis(n_components=K_FA, rotation="varimax", random_state=RS).fit(ZSA)
Lf = fa.components_.T
ssl = (Lf ** 2).sum(0)
order_f = np.argsort(-ssl)
Lf = Lf[:, order_f]
ssl = ssl[order_f]
for j in range(K_FA):                       # znaménko: největší zátěž kladná
    if Lf[np.argmax(np.abs(Lf[:, j])), j] < 0:
        Lf[:, j] *= -1
Sig = Lf @ Lf.T + np.diag(fa.noise_variance_)
Rz = np.corrcoef(ZSA, rowvar=False)
Fml = np.log(np.linalg.det(Sig)) - np.log(np.linalg.det(Rz)) + np.trace(Rz @ np.linalg.inv(Sig)) - p_dim
lr = (NA_ - 1 - (2 * p_dim + 5) / 6 - 2 * K_FA / 3) * Fml
df_lr = ((p_dim - K_FA) ** 2 - (p_dim + K_FA)) / 2
p_lr = stats.chi2.sf(lr, df_lr)
comm = (Lf ** 2).sum(1)
fnames = []
for j in range(K_FA):
    tv = pd.Series(Lf[:, j], index=DESC).sort_values(key=abs, ascending=False)[:3]
    fnames.append(f"F{j + 1}: " + ", ".join(LAB[v] for v in tv.index[:2]))
Lfd = pd.DataFrame(Lf, index=DESC, columns=[f"F{j + 1}" for j in range(K_FA)])
keep = Lfd.abs().max(1) >= 0.3
Lshow = Lfd[keep].copy()
Lshow["dom"] = Lshow.abs().values.argmax(1)
Lshow["mx"] = Lshow[[f"F{j + 1}" for j in range(K_FA)]].abs().max(1)
Lshow = Lshow.sort_values(["dom", "mx"], ascending=[True, False]).drop(columns=["dom", "mx"])
fig, ax = plt.subplots(figsize=(6.5, 0.42 * len(Lshow) + 1.6))
sns.heatmap(Lshow.rename(index=LAB), cmap=DIV, vmin=-1, vmax=1, center=0, linewidths=0.5,
            linecolor="white", cbar_kws={"label": "faktorová zátěž"}, ax=ax)
ax.set_title("Faktorové zátěže (varimax)")
ax.set_xlabel("faktor")
fa_desc = []
for j in range(K_FA):
    tv = Lfd.iloc[:, j].sort_values(key=abs, ascending=False)
    tv = tv[tv.abs() >= 0.3]
    fa_desc.append(f"<b>F{j + 1}</b>: " + ", ".join(f"{LAB[v]} ({nf(x)})" for v, x in tv.items()))
add_fig(body, fig, "fa_zateze", f"Faktorová analýza – zátěže {K_FA} faktorů po rotaci varimax",
        f"""Zobrazujeme jen proměnné s |zátěží| ≥ 0,3. Rotace varimax vede k jednoduché struktuře:
        každá proměnná sytí převážně jeden faktor (přednáška VMM-9). Interpretace faktorů:
        {'; '.join(fa_desc)}. Čtyři faktory jsme zvolili podle zalomení scree plotu
        a interpretovatelnosti. Dohromady vysvětlují {pct(ssl.sum() / p_dim)} celkového rozptylu.
        Komunality jsou většinou nízké (medián {nf(np.median(comm))}): velká část variability každé
        proměnné je specifická a faktory ji nevysvětlují.""",
        f"{K_FA} společné faktory stačí k vysvětlení korelací mezi 26 proměnnými.",
        f"k vysvětlení korelací je potřeba více než {K_FA} faktorů.",
        "Test věrohodnostním poměrem (Bartlettova korekce) pro počet faktorů v ML faktorové analýze. "
        "Odhad modelu: maximální věrohodnost, rotace varimax.",
        f"χ² = {nf(lr, 1)}, df = {df_lr:.0f}, {fp(p_lr)}",
        concl(p_lr, f"{K_FA} faktory formálně nestačí. Zbylé korelace jsou ale slabé a rozptýlené, "
                    f"takže další faktory by byly těžko interpretovatelné. Faktory proto používáme "
                    f"jako popisné souhrnné indexy, ne jako přesný model.",
              f"{K_FA} faktory postačují k popisu korelační struktury."),
        fp(p_lr), verdict_of(p_lr))

fsc = fa.transform(ZSA)[:, order_f]
for j in range(K_FA):
    if Lf[np.argmax(np.abs(Lf[:, j])), j] != fa.components_.T[:, order_f][np.argmax(np.abs(Lf[:, j])), j]:
        fsc[:, j] *= -1
fr_ = [stats.spearmanr(fsc[POS, j], G3A[POS]) for j in range(K_FA)]
pf = holm([r.pvalue for r in fr_])
fig, ax = plt.subplots(figsize=(7.5, 3.8))
ax.barh(fnames[::-1], [r.statistic for r in fr_][::-1], color=list(SET2[:K_FA])[::-1], height=0.6)
ax.axvline(0, color="#333", lw=0.8)
ax.set_xlabel("Spearmanův ρ s G3")
ax.set_title("Souvislost faktorového skóre s G3")
ax.grid(axis="y", visible=False)
add_fig(body, fig, "fa_skore_g3", "Korelace faktorových skóre s G3",
        f"""Pro každého studenta jsme spočítali faktorové skóre a korelovali ho s G3.
        Popisky faktorů jsou dvě proměnné s nejvyšší zátěží. Pořadí podle síly vztahu s G3:
        {'; '.join(f"{fnames[j]} (ρ = {nf(fr_[j].statistic)})" for j in np.argsort([-abs(r.statistic) for r in fr_]))}.
        Faktor životního stylu (alkohol, chození ven) souvisí s G3 záporně, faktory zázemí
        a motivace kladně.""",
        "faktorové skóre nesouvisí s G3 (ρ = 0).", "ρ ≠ 0.",
        "Spearmanova korelace (G3 nenormální). 4 testy → <b>Holmova korekce</b>.",
        "; ".join(f"F{j + 1}: ρ = {nf(r.statistic)}, p<sub>Holm</sub> {fp(pf[j])[2:]}" for j, r in enumerate(fr_)),
        f"H0 zamítáme u {int((pf < ALPHA).sum())} ze 4 faktorů.",
        "4 testy, Holm", f"{int((pf < ALPHA).sum())}/4 zamítnuto")
fa_tab = Lfd.copy()
fa_tab.columns = fnames
fa_tab["komunalita"] = comm
fa_tab.index = [LAB[v] for v in fa_tab.index]
body.append(table_html(fa_tab, dec=2, caption="Tabulka 6: Faktorové zátěže (varimax) a komunality všech proměnných."))

# --- Shluková analýza
ks = list(range(2, 9))
inert, sil = [], []
km_models = {}
for k in ks:
    km = KMeans(n_clusters=k, n_init=20, random_state=RS).fit(ZSA)
    km_models[k] = km
    inert.append(km.inertia_)
    sil.append(silhouette_score(ZSA, km.labels_))
K = 3
lab_km = km_models[K].labels_
sil_k = silhouette_score(ZSA, lab_km)
perm_sil = []
for b in range(30):
    Zp = np.column_stack([RNG.permutation(ZSA[:, j]) for j in range(p_dim)])
    perm_sil.append(silhouette_score(Zp, KMeans(n_clusters=K, n_init=5, random_state=RS).fit_predict(Zp)))
perm_sil = np.array(perm_sil)
p_sil = (1 + (perm_sil >= sil_k).sum()) / (1 + len(perm_sil))
fig, axes = plt.subplots(1, 2, figsize=(10.5, 3.8))
axes[0].plot(ks, inert, marker="o", color=PAL[1])
axes[0].set_xlabel("počet shluků k")
axes[0].set_ylabel("vnitroshluková suma čtverců")
axes[0].set_title("Metoda lokte")
axes[1].plot(ks, sil, marker="o", color=PAL[0], label="data")
axes[1].axhline(perm_sil.mean(), color=PAL[2], ls="--", label="náhodně permutovaná data (k = 3)")
axes[1].set_xlabel("počet shluků k")
axes[1].set_ylabel("průměrná silueta")
axes[1].set_title("Siluetový koeficient")
axes[1].legend(fontsize=9)
fig.tight_layout()
add_fig(body, fig, "volba_k", "Volba počtu shluků k-means: metoda lokte a silueta",
        f"""Křivka lokte klesá plynule bez jasného zlomu. Siluetový koeficient je pro všechna k nízký
        (max. {nf(max(sil), 3)} při k = {ks[int(np.argmax(sil))]}; pro k = 3 {nf(sil_k, 3)}). Hodnoty pod
        0,25 znamenají, že shluky nejsou oddělené. Pro popis volíme <b>k = 3</b>, protože tři skupiny
        se dobře interpretují (viz profily níže) a silueta se proti k = 2 liší jen málo.""",
        "data nemají shlukovou strukturu, tj. silueta k-means (k = 3) není vyšší než u dat se stejnými "
        "marginálními rozděleními, ale bez korelací (náhodná permutace každého sloupce).",
        "silueta skutečných dat je vyšší než u permutovaných dat.",
        "Permutační test (30 permutací). Pro silueta neexistuje parametrický test, permutace "
        "zachová rozdělení každé proměnné a zničí vztahy mezi nimi.",
        f"silueta data = {nf(sil_k, 3)}, permutace: průměr {nf(perm_sil.mean(), 3)}, max {nf(perm_sil.max(), 3)}; "
        f"p = {nf(p_sil, 3)}",
        concl(p_sil, "Shluková struktura je slabá, ale skutečná: vzniká z korelací mezi proměnnými, "
                     "ne náhodou. Shluky je ale potřeba chápat jako „měkké“ profily, ne ostře "
                     "oddělené skupiny.",
              "Data netvoří přirozeně oddělené skupiny: studenti vyplňují jeden souvislý mrak. "
              "Výsledek k-means proto bereme jako <b>segmentaci</b> (rozdělení mraku na části s "
              "odlišným průměrným profilem), ne jako objev skutečných typů studentů. I taková "
              "segmentace je užitečná pro popis, viz další obrázky."),
        f"p = {nf(p_sil, 3)}", verdict_of(p_sil))

# pořadí shluků podle průměrné G3 (jen kvůli stabilnímu číslování)
g3m = pd.Series(G3A[POS]).groupby(lab_km[POS]).mean().sort_values()
remap = {old: new for new, old in enumerate(g3m.index)}
lab_km = np.array([remap[v] for v in lab_km])
Zdf = pd.DataFrame(ZSA, columns=DESC)
prof = Zdf.groupby(lab_km).mean()
cl_names = []
for k_ in range(K):
    tv = prof.loc[k_].sort_values(key=abs, ascending=False)[:3]
    cl_names.append(f"S{k_ + 1}: " + ", ".join(f"{LAB[v]} {'↑' if x > 0 else '↓'}" for v, x in tv.items()))
cl_lab = [f"S{k_ + 1}" for k_ in range(K)]

# --- Obr: dendrogram (Ward)
Zl = linkage(ZSA, method="ward")
lab_w = fcluster(Zl, K, criterion="maxclust")
ct_w = pd.crosstab(lab_w, lab_km)
chi_w = stats.chi2_contingency(ct_w)
ari = adjusted_rand_score(lab_w, lab_km)
thr = (Zl[-K, 2] + Zl[-(K - 1), 2]) / 2
set_link_color_palette([matplotlib.colors.to_hex(c) for c in [PAL[3], PAL[4], PAL[5], PAL[6]]])
fig, ax = plt.subplots(figsize=(11, 4.6))
dendrogram(Zl, truncate_mode="lastp", p=40, color_threshold=thr, above_threshold_color="#888888",
           show_leaf_counts=True, leaf_font_size=8, ax=ax)
ax.axhline(thr, color="#444", ls="--", lw=1, label=f"řez na {K} shluky")
ax.set_xlabel("shluky studentů (v závorce počet studentů)")
ax.set_ylabel("vzdálenost (Ward)")
ax.set_title("Hierarchické shlukování – dendrogram (Wardova metoda)")
ax.grid(False)
ax.legend()
add_fig(body, fig, "dendrogram", "Dendrogram hierarchického shlukování (Ward, euklidovská vzdálenost)",
        f"""Dendrogram ukazuje postupné spojování studentů do shluků (zobrazeno posledních 40 spojení).
        Výška spojení odpovídá nárůstu vnitroshlukové variability. Řez (čárkovaná čára) dělí
        studenty na {K} shluky o velikosti {', '.join(str(v) for v in np.bincount(lab_w)[1:])}.
        Wardovy shluky jsou jinak velké než shluky k-means (barvy dendrogramu proto s barvami
        S1–S3 nesouvisejí). Hierarchické shlukování používáme jako nezávislou kontrolu k-means:
        kdyby obě metody našly stejné skupiny, byla by struktura věrohodnější.""",
        "rozdělení do shluků podle Wardovy metody a podle k-means jsou nezávislá (metody se neshodují).",
        "rozdělení spolu souvisejí.",
        "χ² test nezávislosti kontingenční tabulky shluků Ward × k-means; míra shody: upravený Randův "
        "index (ARI, 0 = shoda náhodná, 1 = úplná shoda).",
        f"χ² = {nf(chi_w.statistic, 1)}, df = {chi_w.dof}, {fp(chi_w.pvalue)}; ARI = {nf(ari, 3)}",
        concl(chi_w.pvalue, f"Rozdělení obou metod spolu souvisejí, shoda je ale jen částečná "
                            f"(ARI = {nf(ari, 3)}, daleko od 1). Výsledek shlukování tedy závisí na zvolené "
                            "metodě, což potvrzuje, že data nemají výrazné přirozené shluky.",
              "Metody se neshodují."),
        fp(chi_w.pvalue), verdict_of(chi_w.pvalue))

# --- Obr: profily shluků
kw_p = [stats.kruskal(*[Zdf.loc[lab_km == k_, v] for k_ in range(K)]).pvalue for v in DESC]
kw_adj = holm(kw_p)
topvars = prof.abs().max().sort_values(ascending=False).index[:16]
fig, ax = plt.subplots(figsize=(6.2, 7.2))
sns.heatmap(prof[topvars].T.rename(index=LAB, columns=dict(enumerate(cl_lab))), cmap=DIV, center=0,
            vmin=-1.5, vmax=1.5, linewidths=0.5, linecolor="white",
            cbar_kws={"label": "průměrné z-skóre ve shluku"}, ax=ax)
ax.set_xlabel("shluk (k-means)")
ax.set_title("Profily shluků")
sizes = np.bincount(lab_km)
add_fig(body, fig, "profily_shluku", "Profily shluků – průměrná standardizovaná hodnota proměnných",
        f"""Heatmapa ukazuje 16 proměnných, ve kterých se shluky nejvíc liší (0 = celkový průměr;
        zelená = nad průměrem, růžová = pod průměrem). Velikosti: {', '.join(f'S{i + 1} n = {s_}' for i, s_ in enumerate(sizes))}.
        Popis shluků podle tří nejvýraznějších odchylek: {'; '.join(cl_names)}.
        Shluky se tedy liší hlavně životním stylem (alkohol, chození ven, pohlaví) a rodinným
        zázemím (vzdělání rodičů, škola, bydliště).""",
        "rozdělení proměnné je ve všech shlucích stejné (pro každou z 26 proměnných).",
        "alespoň jeden shluk se v proměnné liší.",
        "Kruskal–Wallisův test (3 skupiny, ordinální/binární proměnné). 26 testů → <b>Holmova korekce</b>. "
        "Pozn.: shluky byly vytvořeny z týchž proměnných, test proto jen popisuje, které proměnné "
        "shluky definují.",
        f"Významné rozdíly po korekci u {int((kw_adj < ALPHA).sum())} z 26 proměnných.",
        f"H0 zamítáme u {int((kw_adj < ALPHA).sum())} proměnných. Shluky jsou definovány kombinací "
        f"mnoha proměnných, nejvíce těmi v grafu.",
        "26 testů, Holm", f"{int((kw_adj < ALPHA).sum())}/26 zamítnuto")

# --- Obr: G3 podle shluků
sub = pd.DataFrame({"g": [cl_lab[v] for v in lab_km[POS]], "G3": G3A[POS]})
z_cl = np.bincount(lab_km[~POS], minlength=K)          # studenti s G3 = 0 ve shlucích
fig, ax = plt.subplots(figsize=(6.2, 4.3))
sns.boxplot(data=sub, x="g", y="G3", hue="g", order=cl_lab, hue_order=cl_lab, palette=PAL[:K], legend=False,
            width=0.55, fliersize=3, ax=ax)
ax.set_xlabel("shluk (vytvořený bez známek)")
ax.set_ylabel("G3")
ax.set_title("G3 ve shlucích")
grp = [sub.loc[sub.g == c_, "G3"] for c_ in cl_lab]
t = k_group(grp)
post = pairwise_mw(grp, cl_lab)
add_fig(body, fig, "g3_shluky", "Boxploty G3 ve shlucích nalezených metodou k-means",
        f"""Shluky vznikly <b>bez znalosti známek</b>, přesto se v G3 liší ({grp_desc(grp, cl_lab)}).
        Studenti s G3 = 0 v grafu nejsou (nemají známku). Do shluků patří takto:
        {', '.join(f'S{i + 1}: {z_}' for i, z_ in enumerate(z_cl))}.
        I když jde spíš o segmentaci než o přirozené skupiny, ukazuje to nezávisle na kap. 4, že
        profil studenta (zázemí a životní styl) se známkou souvisí. Překryv krabic je ale velký:
        příslušnost ke shluku sama o sobě G3 přesně neurčuje.""",
        "G3 má ve všech shlucích stejné rozdělení.", "alespoň jeden shluk se v G3 liší.",
        f"{t['name']}: {t['why']}. Post-hoc Mann–Whitney s <b>Holmovou korekcí</b>.",
        f"{t['stat']}, {fp(t['p'])}, {t['eff']}; post-hoc: " +
        "; ".join(f"{a}: p<sub>Holm</sub> {fp(p_)[2:]}" for a, p_ in post),
        concl(t["p"], "Shluky se v G3 významně liší, i když známky do shlukování nevstupovaly.",
              "Rozdíl se neprokázal."),
        fp(t["p"]), verdict_of(t["p"]))
cl_tab = pd.DataFrame({"n": sizes, "z toho G3 = 0": z_cl, "průměr G3 (bez nul)": [g.mean() for g in grp],
                       "medián G3 (bez nul)": [g.median() for g in grp],
                       "popis (největší odchylky z-skóre)": [n_.split(": ", 1)[1] for n_ in cl_names]},
                      index=cl_lab)
body.append(table_html(cl_tab, dec=2, caption="Tabulka 7: Přehled shluků k-means."))

# --- Obr: t-SNE
emb = TSNE(n_components=2, perplexity=30, init="pca", random_state=RS).fit_transform(ZSA)
embP = emb[POS]                                          # test jen na studentech se známkou
nnb = NearestNeighbors(n_neighbors=11).fit(embP)
idx = nnb.kneighbors(embP, return_distance=False)[:, 1:]
g3v = G3A[POS]
obs_r = stats.spearmanr(g3v, g3v[idx].mean(1)).statistic
perm_r = np.array([stats.spearmanr(gp, gp[idx].mean(1)).statistic
                   for gp in (RNG.permutation(g3v) for _ in range(999))])
p_tsne = (1 + (perm_r >= obs_r).sum()) / 1000
fig, axes = plt.subplots(1, 2, figsize=(12, 5))
for k_ in range(K):
    m = lab_km == k_
    axes[0].scatter(emb[m, 0], emb[m, 1], s=12, color=PAL[k_], label=cl_lab[k_], alpha=0.85, linewidths=0)
axes[0].legend(title="shluk k-means", markerscale=1.8)
axes[0].set_title("t-SNE – barva = shluk")
sc = axes[1].scatter(embP[:, 0], embP[:, 1], c=g3v, cmap="turbo", s=16, alpha=0.9, edgecolors="#333333", linewidths=0.25)
axes[1].scatter(emb[~POS, 0], emb[~POS, 1], marker="x", color="black", s=34, linewidths=1.5,
                label="G3 = 0", zorder=5)
axes[1].legend(loc="lower right", fontsize=9)
fig.colorbar(sc, ax=axes[1], label="G3")
axes[1].set_title("t-SNE – barva = G3")
for ax in axes:
    ax.set_xlabel("t-SNE 1")
    ax.set_ylabel("t-SNE 2")
fig.tight_layout()
add_fig(body, fig, "tsne", "t-SNE projekce studentů (perplexita 30)",
        f"""t-SNE (přednáška VMM-10) zachovává hlavně lokální sousedství: blízcí studenti mají podobný
        profil. Vlevo jsou body obarvené podle shluku k-means. Shluky zabírají různé oblasti mapy, hranice
        mezi nimi jsou ale plynulé, což potvrzuje nízkou siluetu. Vpravo jsou body obarvené podle G3 (modrá = nízká, červená = vysoká),
        černé křížky jsou studenti s G3 = 0 (test počítáme bez nich).
        Vysoké a nízké známky nejsou na mapě úplně promíchané, tvoří mírné „ostrůvky“.
        (Pozn.: vzdálenosti mezi vzdálenými skupinami a velikosti shluků v t-SNE nejsou interpretovatelné.)""",
        "studenti, kteří jsou si v t-SNE mapě blízcí (10 nejbližších sousedů), nemají podobnější G3, "
        "než by odpovídalo náhodě.",
        "blízcí studenti mají podobnější G3 (prostorová autokorelace G3 v mapě).",
        "Permutační test (999 permutací G3): statistika = Spearmanova korelace G3 studenta s průměrnou G3 jeho "
        "10 nejbližších sousedů v mapě. Pro t-SNE neexistuje parametrický test.",
        f"pozorovaná ρ = {nf(obs_r, 3)}, permutace: průměr {nf(perm_r.mean(), 3)}, max {nf(perm_r.max(), 3)}; p = {nf(p_tsne, 3)}",
        concl(p_tsne, "Podobnost v popisných proměnných se promítá i do podobnosti známek (středně silný "
                      "vztah). To odpovídá výsledkům PCA a shlukování.",
              "Lokální podobnost profilů se v G3 neprojevuje."),
        f"p = {nf(p_tsne, 3)}", verdict_of(p_tsne))

# ════════════════════════════════════════════════════════════════════════════
# 6. Kontrola G1, G2, G3
# ════════════════════════════════════════════════════════════════════════════
print("Kapitola 6 – kontrola G1/G2/G3")
body = section("kontrola_g", "6. Kontrola vztahu G1, G2 a G3")


def match_table(frame):
    g1, g2, g3 = frame["G1"], frame["G2"], frame["G3"]
    m = (g1 + g2) / 2
    rows = {
        "G3 = round((G1 + G2)/2), zaokrouhlení .5 nahoru": (g3 == np.floor(m + 0.5)),
        "G3 = round((G1 + G2)/2), zaokrouhlení .5 dolů": (g3 == np.ceil(m - 0.5)),
        "G3 = průměr zaokrouhlený libovolně (nahoru i dolů)": (g3 == np.floor(m)) | (g3 == np.ceil(m)),
        "|G3 − (G1 + G2)/2| ≤ 1": ((g3 - m).abs() <= 1),
        "G3 = G2": (g3 == g2),
        "G3 = G1": (g3 == g1),
        "G3 = max(G1, G2)": (g3 == np.maximum(g1, g2)),
    }
    return {k: (int(v.sum()), v.mean()) for k, v in rows.items()}


mt_all = match_table(df)
mt_d = match_table(d)
mt = pd.DataFrame({
    "počet (všech 649)": [v[0] for v in mt_all.values()],
    "podíl (649)": [pct(v[1]) for v in mt_all.values()],
    f"počet (G3 > 0, n = {N})": [v[0] for v in mt_d.values()],
    f"podíl (n = {N})": [pct(v[1]) for v in mt_d.values()],
}, index=list(mt_all.keys()))
k_mean = mt_d["G3 = round((G1 + G2)/2), zaokrouhlení .5 nahoru"]
para(body, f"""Ověřujeme, zda finální známka G3 není jen mechanicky spočítaná z G1 a G2
(např. jako jejich průměr). Pokud by tomu tak bylo, predikce G3 z G1 a G2 by byla triviální
a model by jen „opisoval“. Nejdřív jednoduše spočítáme, u kolika studentů různé jednoduché
pravidlo platí přesně.""")
body.append(table_html(mt, caption="Tabulka 8: Shoda G3 s jednoduchými funkcemi G1 a G2."))
para(body, f"""Pravidlo G3 = round((G1 + G2)/2) platí jen u <b>{k_mean[0]} z {N} studentů
({pct(k_mean[1])})</b>. U všech 649 studentů je to {mt_all['G3 = round((G1 + G2)/2), zaokrouhlení .5 nahoru'][0]}.
Kdyby G3 byla průměrem, platilo by pravidlo u 100 % studentů. G3 tedy <b>není</b> průměrem G1 a G2.
Nejčastější shoda je G3 = G2 ({pct(mt_d['G3 = G2'][1])}), ale ani to zdaleka neplatí vždy.
Většina studentů má G3 do 1 bodu od průměru G1 a G2, takže G3 na předchozích známkách silně
závisí, jen ne deterministicky.""")

# --- Obr: G1/G2 vs G3
fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
gb = np.arange(-0.5, 21, 1)
for ax, g in zip(axes, ["G1", "G2"]):
    h = ax.hist2d(df[g], df["G3"], bins=[gb, gb], cmap=SEQ2, cmin=1)
    fig.colorbar(h[3], ax=ax, label="počet studentů")
    ax.plot([0, 20], [0, 20], color="#333", ls="--", lw=1, label="y = x")
    ax.set_xlabel(g)
    ax.set_ylabel("G3")
    ax.set_title(f"{g} vs. G3")
    ax.legend(loc="upper left")
    ax.grid(False)
fig.tight_layout()
r13, r23 = stats.pearsonr(d["G1"], d["G3"]), stats.pearsonr(d["G2"], d["G3"])
r13a, r23a = stats.pearsonr(df["G1"], df["G3"]), stats.pearsonr(df["G2"], df["G3"])
pr = holm([r13.pvalue, r23.pvalue])
add_fig(body, fig, "g1_g2_vs_g3", "Hustotní mapy: G1 vs. G3 a G2 vs. G3 (všech 649 studentů)",
        f"""Každá buňka je kombinace dvou známek, barva udává počet studentů (žlutá = nejvíc).
        Body leží těsně podél diagonály y = x, s G2 ještě těsněji než s G1. Pod diagonálou na ose
        G3 = 0 je vidět řada studentů s nenulovými G1/G2, ale nulovou G3. To jsou případy, kdy
        G3 nijak nenavazuje na předchozí výkon (viz níže).""",
        "G1 (resp. G2) a G3 jsou lineárně nekorelované (ρ = 0).", "ρ ≠ 0.",
        "Pearsonův korelační koeficient: proměnné jsou numerické a vztah je lineární. Počítáno na "
        f"n = {N} (bez G3 = 0), pro srovnání i se všemi 649 studenty. Dva testy → <b>Holmova korekce</b>.",
        f"G1–G3: r = {nf(r13.statistic, 3)} (s nulami {nf(r13a.statistic, 3)}); G2–G3: r = {nf(r23.statistic, 3)} "
        f"(s nulami {nf(r23a.statistic, 3)}); obě p<sub>Holm</sub> {fp(max(pr))[2:]}",
        "H0 zamítáme u obou dvojic. Vztah je velmi silný, s G2 silnější (G2 je časově blíž). Nuly vztah "
        "zeslabují, protože nenavazují na předchozí známky.",
        fp(max(pr)), verdict_of(max(pr)))

# --- OLS G3 ~ G1 + G2
reg = ols(d[["G1", "G2"]], d["G3"])
reg_all = ols(df[["G1", "G2"]], df["G3"])
# F-test omezení: β0 = 0, β1 = β2 = 0,5  (G3 = průměr G1 a G2)
rss_r = ((d["G3"] - (d["G1"] + d["G2"]) / 2) ** 2).sum()
F_r = ((rss_r - reg["rss"]) / 3) / (reg["rss"] / reg["df"])
p_r = stats.f.sf(F_r, 3, reg["df"])
coef_tab = pd.DataFrame({"koeficient": reg["beta"], "SE": reg["se"], "t": reg["t"],
                         "p": [fp(p) for p in reg["p"]], "95% IS dolní": reg["ci_lo"], "95% IS horní": reg["ci_hi"]},
                        index=["intercept", "G1", "G2"])
para(body, f"""<b>Lineární regrese G3 ~ G1 + G2</b> (n = {N}): R² = {nf(reg['r2'], 3)},
upravené R² = {nf(reg['adj'], 3)}, směrodatná chyba reziduí = {nf(np.sqrt(reg['s2']))} bodu,
F = {nf(reg['F'], 1)}, {fp(reg['pF'])}. Pro srovnání se všemi 649 studenty (včetně nul) je
R² = {nf(reg_all['r2'], 3)}, nuly tedy přidávají variabilitu, kterou G1 a G2 nevysvětlí.""")
body.append(table_html(coef_tab, dec=3, caption="Tabulka 9: Koeficienty modelu G3 = β0 + β1·G1 + β2·G2 (OLS, n = %d)." % N))
para(body, f"""Kdyby G3 byla přesně průměrem, platilo by β0 = 0 a β1 = β2 = 0,5. Odhad je ale
β1 = {nf(reg['beta'][1], 3)} a β2 = {nf(reg['beta'][2], 3)}: G2 má zhruba
{nf(reg['beta'][2] / reg['beta'][1], 1)}× větší váhu než G1. Tuto hypotézu formálně testujeme
F-testem lineárního omezení: H0: β0 = 0, β1 = β2 = 0,5 (G3 = průměr), H1: alespoň jedna rovnost neplatí.
Výsledek: F = {nf(F_r, 1)} (df = 3, {reg['df']}), {fp(p_r)} → {'<b>H0 zamítáme</b>, G3 není (ani přibližně) prostým průměrem G1 a G2' if p_r < ALPHA else 'H0 nezamítáme'}.""")

# --- Obr: rozdíl G3 − průměr
diff = d["G3"] - (d["G1"] + d["G2"]) / 2
wt = stats.wilcoxon(diff)
fig, ax = plt.subplots(figsize=(7, 4))
ax.hist(diff, bins=np.arange(-6.25, 6.5, 0.5), color=PAL[3], edgecolor="white")
ax.axvline(0, color="#333", ls="--", lw=1, label="G3 = průměr")
ax.set_xlabel("G3 − (G1 + G2)/2")
ax.set_ylabel("počet studentů")
ax.set_title("Odchylka G3 od průměru G1 a G2")
ax.legend()
add_fig(body, fig, "rozdil_g3_prumer", "Histogram rozdílu G3 − (G1 + G2)/2",
        f"""Rozdíl je soustředěný kolem nuly, většina studentů má G3 do ±1 bodu od průměru
        G1 a G2. Rozdělení je ale posunuté mírně doprava: G3 je v průměru o {nf(diff.mean())} bodu
        vyšší než průměr předchozích známek ({pct((diff > 0).mean(), 0)} studentů má G3 vyšší,
        {pct((diff < 0).mean(), 0)} nižší). Kdyby G3 byla průměrem, byly by všechny hodnoty
        0 nebo ±0,5 (zaokrouhlení).""",
        "medián rozdílu G3 − (G1 + G2)/2 je nulový (G3 se systematicky neliší od průměru).",
        "medián rozdílu je nenulový.",
        "Wilcoxonův párový test (rozdíl párových měření, rozdělení rozdílů není normální; nulové "
        "rozdíly test vynechává).",
        f"W = {nf(wt.statistic, 0)}, {fp(wt.pvalue)}; průměrný rozdíl {nf(diff.mean())}, medián {nf(diff.median())}",
        concl(wt.pvalue, "G3 je systematicky mírně vyšší než průměr G1 a G2: studenti se ke konci roku "
                         "v průměru zlepšují.", "Systematický posun se neprokázal."),
        fp(wt.pvalue), verdict_of(wt.pvalue))

# --- Obr: rezidua
aux = ols(d[["G1", "G2"]], reg["resid"] ** 2)
bp = N * aux["r2"]
p_bp = stats.chi2.sf(bp, 2)
sw_res = stats.shapiro(reg["resid"])
fig, ax = plt.subplots(figsize=(7, 4.4))
hb = ax.hexbin(reg["fitted"], reg["resid"], gridsize=22, cmap=SEQ, mincnt=1)
fig.colorbar(hb, ax=ax, label="počet studentů")
ax.axhline(0, color="#333", ls="--", lw=1)
ax.set_xlabel("predikovaná G3 (z G1 a G2)")
ax.set_ylabel("reziduum (skutečná − predikovaná)")
ax.set_title("Rezidua modelu G3 ~ G1 + G2")
ax.grid(False)
add_fig(body, fig, "rezidua_g1g2", "Hustotní mapa reziduí modelu G3 ~ G1 + G2",
        f"""{pct((np.abs(reg['resid']) <= 1.5).mean(), 0)} reziduí leží v pásmu ±1,5 bodu kolem nuly a nemají
        zjevný trend, lineární model je tedy vhodný. {int((reg['resid'] < -3).sum())} reziduí je pod −3:
        studenti s výrazným propadem na konci roku. Normalitu reziduí Shapiro–Wilk zamítá (W = {nf(sw_res.statistic, 3)},
        {fp(sw_res.pvalue)}), hlavně kvůli těžkým koncům. Odhady koeficientů jsou při n = {N} přesto
        spolehlivé, p-hodnoty je ale třeba brát orientačně.""",
        "rozptyl reziduí je konstantní (homoskedasticita).",
        "rozptyl reziduí závisí na G1/G2 (heteroskedasticita).",
        "Breusch–Paganův test (regrese čtverců reziduí na G1 a G2, LM = n·R²). Ověřuje předpoklad lineární "
        "regrese, který graf reziduí vizuálně ukazuje.",
        f"LM = {nf(bp)}, df = 2, {fp(p_bp)}",
        concl(p_bp, "Rozptyl reziduí není konstantní: u slabších studentů je G3 méně předvídatelná.",
              "Homoskedasticitu nelze zamítnout. Rozptyl chyb je pro slabé i silné studenty podobný, "
              "předpoklad lineární regrese je splněn."),
        fp(p_bp), verdict_of(p_bp))

# --- Nuly v G3
fisher = stats.fisher_exact(pd.crosstab(df["school"] == "MS", df["G3"] == 0).values)
zt = ZERO[["school", "G1", "G2", "G3", "failures", "absences"]].copy()
zt.columns = ["škola", "G1", "G2", "G3", "neúspěchy", "absence"]
zt["absence"] = zt["absence"].map(lambda v: "chybí" if pd.isna(v) else str(int(v)))
para(body, f"""<b>Nuly v G3.</b> G3 = 0 má {len(ZERO)} studentů ({pct(len(ZERO) / N_RAW)}). Všichni mají
nenulovou G1 ({int(ZERO['G1'].min())}–{int(ZERO['G1'].max())} bodů), {int((ZERO['G2'] == 0).sum())} z nich má
nulovou už G2. Nula tedy neodpovídá skutečně naměřenému výkonu: student s G1 = 11 nemohl
reálně „umět nula“. Jde nejspíš o studenty, kteří kurz nedokončili nebo nešli k závěrečné
zkoušce. {int((ZERO['school'] == 'MS').sum())} z {len(ZERO)} nul je ze školy MS (Fisherův exaktní test
škola × nulová G3: {fp(fisher.pvalue)}), jde tedy spíš o administrativní záležitost školy
než o náhodu.""")
body.append(table_html(zt.reset_index(drop=True), index=False, caption="Tabulka 10: Studenti s G3 = 0."))
z_sd = d["G3"].mean() / d["G3"].std()
para(body, f"""<b>Rozhodnutí:</b> G3 = 0 nebereme jako známku, ale jako informaci, že student kurz
nedokončil. (1) V analýzách, kde je G3 cílovou nebo srovnávanou proměnnou (korelace s G3,
srovnání skupin, regrese G3 ~ G1 + G2, prediktivní model), tyto studenty <b>nepoužíváme</b>
(n = {N}). Na spojité škále by nula ležela {nf(z_sd, 1)} směrodatné odchylky pod průměrem
ostatních a těchto {len(ZERO)} bodů by táhlo průměry, korelace i regresní koeficienty k sobě.
Nedokončení kurzu je navíc jiný jev než výše známky. (2) Všude jinde (popis proměnných, PCA,
FA, shlukování, t-SNE) je <b>ponecháváme</b> (n = {NA_}). (3) Studenty s G3 = 0 popisujeme
zvlášť (obrázek níže) a v kap. 7 ukazujeme, jak by se výsledky změnily, kdyby zůstali ve všech
analýzách (analýza citlivosti). U studenta s G1 = 0 a G2 = G3 = 11 jde zřejmě o chybějící
první známku. Ponecháváme ho, protože jeden případ výsledky neovlivní.""")

# --- Obr: profil studentů s G3 = 0
Z0 = ~POS
PROF_ITEMS = [
    ("škola MS", "school", lambda s_: s_ == "MS"),
    ("aspoň 1 dřívější neúspěch", "failures", lambda s_: s_ >= 1),
    ("nechce na VŠ", "higher", lambda s_: s_ == "no"),
    ("věk 18 a více let", "age", lambda s_: s_ >= 18),
    ("studium méně než 2 h týdně", "studytime", lambda s_: s_ == 1),
    ("muž", "sex", lambda s_: s_ == "M"),
]
zp_rows = []
for lab_, col_, f_ in PROF_ITEMS:
    v_ = A[col_].notna().values
    hit = f_(A[col_]).fillna(False).values.astype(bool)
    k0, n0 = int((hit & v_ & Z0).sum()), int((v_ & Z0).sum())
    k1, n1 = int((hit & v_ & POS).sum()), int((v_ & POS).sum())
    zp_rows.append(dict(lab=lab_, k0=k0, n0=n0, k1=k1, n1=n1, s0=k0 / n0, s1=k1 / n1,
                        p=stats.fisher_exact([[k0, n0 - k0], [k1, n1 - k1]]).pvalue))
zp = pd.DataFrame(zp_rows)
zp["p_holm"] = holm(zp["p"])
fig, ax = plt.subplots(figsize=(8, 4.4))
yy = np.arange(len(zp))[::-1]
ax.barh(yy + 0.2, 100 * zp["s0"], height=0.38, color=PAL[2], label=f"G3 = 0 (n = {len(ZERO)})")
ax.barh(yy - 0.2, 100 * zp["s1"], height=0.38, color=PAL[3], label=f"ostatní (n = {N})")
ax.set_yticks(yy, zp["lab"])
ax.set_xlim(0, 100)
ax.set_xlabel("podíl studentů (%)")
ax.set_title("Kdo jsou studenti s G3 = 0")
ax.grid(axis="y", visible=False)
ax.legend(loc="lower right")
zp_sig = zp[zp.p_holm < ALPHA]
n_abs_z = int(ZERO["absences"].isna().sum())
add_fig(body, fig, "profil_nul", "Profil studentů s G3 = 0 ve srovnání s ostatními",
        f"""Graf porovnává studenty, kteří kurz nedokončili (G3 = 0), s ostatními. Nejde o dělení podle
        výše známky, ale o jiný jev: nedokončení kurzu. Studenti s nulou jsou skoro všichni ze školy MS
        a častěji už dříve neuspěli, nechtějí na VŠ a jsou starší. Všichni mají absence 0 nebo
        chybějící ({n_abs_z}× chybí), u studentů, kteří přestali chodit, je to zjevně nezaznamenaný
        údaj, ne skutečná nulová docházka. Skupina má jen {len(ZERO)} studentů, takže testy mají
        malou sílu a nevýznamný rozdíl neznamená, že rozdíl neexistuje.""",
        "podíl studentů s danou vlastností je mezi studenty s G3 = 0 a ostatními stejný "
        "(pro každou ze 6 vlastností).",
        "podíl se liší.",
        "Fisherův exaktní test pro tabulku 2 × 2: skupina s nulou je malá a očekávané četnosti jsou "
        "pod 5, takže χ² test nelze použít. 6 testů → <b>Holmova korekce</b>.",
        "; ".join(f"{r_['lab']}: {r_['k0']}/{r_['n0']} vs. {pct(r_['s1'], 0)}, p<sub>Holm</sub> {fp(r_['p_holm'])[2:]}"
                  for _, r_ in zp.iterrows()),
        (f"H0 zamítáme u {len(zp_sig)} vlastností: {', '.join(zp_sig['lab'])}. " if len(zp_sig) else
         "H0 nezamítáme u žádné vlastnosti. ")
        + "Nedokončení kurzu tedy souvisí hlavně se školou a se studijní historií studenta. Pro včasné "
          "odhalení ohrožených studentů je to důležitá informace, kterou model G3 (kap. 7) nezachytí.",
        "6 testů, Holm", f"{len(zp_sig)}/6 zamítnuto")
para(body, f"""<b>Závěr kontroly G1/G2/G3:</b> G3 <b>není</b> průměrem ani jinou jednoduchou funkcí
G1 a G2 (průměr sedí jen u {pct(k_mean[1], 0)} studentů a F-test omezení H0 zamítá). G3 ale na
předchozích známkách velmi silně závisí: lineární model G3 ~ G1 + G2 vysvětluje
{pct(reg['r2'], 0)} rozptylu a průměrná chyba je zhruba 1 bod. G2 má zhruba
{nf(reg['beta'][2] / reg['beta'][1], 0)}× větší váhu než G1. Model, který G1 a G2 použije,
tedy z velké části předpovídá „známku ze známky“. Proto v kap. 7 porovnáváme i model bez nich.""")

# ════════════════════════════════════════════════════════════════════════════
# 7. Prediktivní model
# ════════════════════════════════════════════════════════════════════════════
print("Kapitola 7 – prediktivní model")
body = section("model", "7. Prediktivní model finální známky G3 (regrese)")
FEAT_NO_G = BIN + ORD + NUM + NOM
FEAT_G = FEAT_NO_G + ["G1", "G2"]
Xall = E[FEAT_G].copy()
yall = d["G3"].astype(float).values
X_tr, X_te, y_tr, y_te = train_test_split(Xall, yall, test_size=0.2, random_state=RS)


def make_pre(feats):
    numc = [c for c in feats if c not in NOM]
    return ColumnTransformer([
        ("num", Pipeline([("sc", StandardScaler()), ("imp", KNNImputer(n_neighbors=5))]), numc),
        ("nom", Pipeline([("imp", SimpleImputer(strategy="most_frequent")),
                          ("oh", OneHotEncoder(handle_unknown="ignore"))]), NOM),
    ])


MODELS = {
    "Průměr (baseline)": lambda: DummyRegressor(strategy="mean"),
    "Lineární regrese": lambda: LinearRegression(),
    "Ridge": lambda: RidgeCV(alphas=np.logspace(-3, 3, 40)),
    "Lasso": lambda: LassoCV(cv=5, random_state=RS, max_iter=50000),
    "Random Forest": lambda: RandomForestRegressor(n_estimators=300, min_samples_leaf=3, random_state=RS, n_jobs=-1),
}
VARIANTS = {"s G1 a G2": FEAT_G, "bez G1 a G2": FEAT_NO_G}
cv = RepeatedKFold(n_splits=5, n_repeats=5, random_state=RS)
results, fold_rmse, fitted = [], {}, {}
for vname, feats in VARIANTS.items():
    for mname, mk in MODELS.items():
        pipe = Pipeline([("pre", make_pre(feats)), ("model", mk())])
        cvr = cross_validate(pipe, X_tr[feats], y_tr, cv=cv,
                             scoring=("neg_root_mean_squared_error", "neg_mean_absolute_error", "r2"))
        pipe.fit(X_tr[feats], y_tr)
        pred = pipe.predict(X_te[feats])
        fitted[(vname, mname)] = (pipe, pred)
        fold_rmse[(vname, mname)] = -cvr["test_neg_root_mean_squared_error"]
        results.append(dict(varianta=vname, model=mname,
                            cv_rmse=-cvr["test_neg_root_mean_squared_error"].mean(),
                            cv_rmse_sd=cvr["test_neg_root_mean_squared_error"].std(),
                            cv_r2=cvr["test_r2"].mean(), cv_r2_sd=cvr["test_r2"].std(),
                            test_rmse=np.sqrt(mean_squared_error(y_te, pred)),
                            test_mae=mean_absolute_error(y_te, pred), test_r2=r2_score(y_te, pred)))
        print(f"    {vname:12s} {mname:20s} CV RMSE {results[-1]['cv_rmse']:.3f}  test R2 {results[-1]['test_r2']:.3f}")
res = pd.DataFrame(results)
best = {v: res[(res.varianta == v) & (res.model != "Průměr (baseline)")].sort_values("cv_rmse").iloc[0]["model"]
        for v in VARIANTS}
rt = res.copy()
rt["CV RMSE (± sd)"] = [f"{nf(a)} ± {nf(b)}" for a, b in zip(rt.cv_rmse, rt.cv_rmse_sd)]
rt["CV R² (± sd)"] = [f"{nf(a, 3)} ± {nf(b, 3)}" for a, b in zip(rt.cv_r2, rt.cv_r2_sd)]
rt = rt[["varianta", "model", "CV RMSE (± sd)", "CV R² (± sd)", "test_rmse", "test_mae", "test_r2"]]
rt.columns = ["varianta", "model", "CV RMSE (± sd)", "CV R² (± sd)", "test RMSE", "test MAE", "test R²"]
para(body, f"""<b>Postup:</b> data (n = {N}, bez G3 = 0) jsme rozdělili na trénovací (80 %, n = {len(y_tr)})
a testovací (20 %, n = {len(y_te)}) množinu. Výběr modelu probíhá na trénovacích datech
pomocí opakované 5násobné křížové validace (5 × 5 = 25 rozdělení). Testovací množina se
použije jen jednou na konečné vyhodnocení. Předzpracování (standardizace, KNN imputace,
one-hot kódování) je součástí pipeline a učí se jen na trénovacích datech (přednáška VMM-3:
standardizační koeficienty se počítají z trénovací množiny). Porovnáváme lineární regresi,
Ridge a Lasso (regularizované lineární modely, síla regularizace volená vnitřní CV) a Random
Forest (nelineární model, standardizaci nepotřebuje). Jako referenci používáme „model“, který
vždy predikuje průměr. Metriky: RMSE (odmocnina střední kvadratické chyby), MAE (střední
absolutní chyba) v bodech známky a R² (podíl vysvětleného rozptylu).""")
body.append(table_html(rt, dec=3, index=False, caption="Tabulka 11: Výsledky modelů (CV = křížová validace na trénovacích datech, test = nezávislá testovací množina)."))

# --- Obr: srovnání R²
mnames = [m for m in MODELS]
fig, ax = plt.subplots(figsize=(8.5, 4.3))
x = np.arange(len(mnames))
w = 0.38
for i, (v, col) in enumerate(zip(VARIANTS, [PAL[0], PAL[1]])):
    rr = res[res.varianta == v].set_index("model").loc[mnames]
    ax.bar(x + (i - 0.5) * w, rr["cv_r2"], width=w, yerr=rr["cv_r2_sd"], capsize=3, color=col, label=v)
ax.axhline(0, color="#333", lw=0.8)
ax.set_xticks(x, [m.replace(" ", "\n", 1) for m in mnames])
ax.set_ylabel("R² (křížová validace)")
ax.set_title("Vysvětlený rozptyl G3 podle modelu")
ax.legend(title="prediktory")
bw, bn = best["s G1 a G2"], best["bez G1 a G2"]
dif = fold_rmse[("bez G1 a G2", bn)] - fold_rmse[("s G1 a G2", bw)]
t_c, p_c = corrected_ttest(dif, len(y_tr) * 0.8, len(y_tr) * 0.2)
rw_ = res.set_index(["varianta", "model"])
add_fig(body, fig, "srovnani_modelu", "Sloupcový graf: R² modelů s G1/G2 a bez nich (průměr ± sd z 25 CV běhů)",
        f"""S předchozími známkami dosahují všechny modely R² kolem {nf(rw_.loc[('s G1 a G2', bw), 'cv_r2'], 2)}
        (nejlepší {bw}). Bez G1 a G2 klesne R² na {nf(rw_.loc[('bez G1 a G2', bn), 'cv_r2'], 2)}
        (nejlepší {bn}). Ostatní proměnné tedy vysvětlují zhruba {pct(rw_.loc[('bez G1 a G2', bn), 'cv_r2'], 0)}
        rozptylu G3, G1 a G2 přidají dalších zhruba
        {pct(rw_.loc[('s G1 a G2', bw), 'cv_r2'] - rw_.loc[('bez G1 a G2', bn), 'cv_r2'], 0)}. Rozdíly mezi typy
        modelů jsou v rámci jedné varianty malé. Nelineární Random Forest nepřináší proti lineárním
        modelům velké zlepšení, vztahy v datech jsou tedy převážně jednoduché (aditivní).""",
        f"nejlepší model bez G1/G2 ({bn}) a nejlepší model s G1/G2 ({bw}) mají stejnou očekávanou chybu RMSE.",
        "očekávané RMSE se liší.",
        "Korigovaný párový t-test podle Nadeaua a Bengia na 25 párových CV bězích. Běžný párový t-test "
        "by kvůli překryvu trénovacích dat podceňoval rozptyl, korekce to napravuje.",
        f"průměrný rozdíl RMSE (bez − s) = {nf(dif.mean(), 3)} bodu, t = {nf(t_c)}, df = 24, {fp(p_c)}",
        concl(p_c, "Předchozí známky zlepšují predikci velmi výrazně. Model s G1/G2 je ale z velké části "
                   "„známka ze známky“, takže pro pochopení faktorů je důležitější model bez nich.",
              "Rozdíl se neprokázal."),
        fp(p_c), verdict_of(p_c))

# --- Obr: skutečná vs predikovaná
dif0 = fold_rmse[("bez G1 a G2", "Průměr (baseline)")] - fold_rmse[("bez G1 a G2", bn)]
t0, p0 = corrected_ttest(dif0, len(y_tr) * 0.8, len(y_tr) * 0.2)
fig, axes = plt.subplots(1, 2, figsize=(12, 4.9))
pcor = []
for ax, (v, m_) in zip(axes, [("s G1 a G2", bw), ("bez G1 a G2", bn)]):
    pred = fitted[(v, m_)][1]
    hb = ax.hexbin(y_te, pred, gridsize=16, cmap=SEQ2, mincnt=1, extent=(0, 20, 0, 20))
    fig.colorbar(hb, ax=ax, label="počet studentů")
    ax.plot([0, 20], [0, 20], color="#333", ls="--", lw=1, label="y = x")
    ax.set_xlim(0, 20)
    ax.set_ylim(0, 20)
    ax.set_xlabel("skutečná G3")
    ax.set_ylabel("predikovaná G3")
    ax.set_title(f"{m_} – {v}")
    ax.legend(loc="upper left")
    ax.grid(False)
    pcor.append(stats.pearsonr(y_te, pred))
fig.tight_layout()
add_fig(body, fig, "skutecna_vs_predikovana", "Hustotní mapy: skutečná vs. predikovaná G3 na testovací množině",
        f"""Vlevo model s G1 a G2: body leží těsně kolem diagonály (test RMSE
        {nf(rw_.loc[('s G1 a G2', bw), 'test_rmse'])}, R² {nf(rw_.loc[('s G1 a G2', bw), 'test_r2'], 3)}).
        Vpravo model bez G1 a G2: predikce jsou „stažené“ ke středu (zhruba 9–15 bodů). Model
        nedokáže rozpoznat velmi slabé ani velmi silné studenty, nadhodnocuje nízké a podhodnocuje
        vysoké známky (test RMSE {nf(rw_.loc[('bez G1 a G2', bn), 'test_rmse'])},
        R² {nf(rw_.loc[('bez G1 a G2', bn), 'test_r2'], 3)}). Je to typické pro model se slabými prediktory.""",
        f"model bez G1/G2 ({bn}) nepredikuje lépe než prostý průměr (baseline).",
        "model bez G1/G2 má nižší chybu než průměr.",
        "Korigovaný párový t-test (Nadeau–Bengio) na RMSE z 25 CV běhů. Doplňkově Pearsonova korelace "
        "skutečné a predikované G3 na nezávislé testovací množině.",
        f"snížení RMSE proti baseline = {nf(dif0.mean(), 3)} bodu, t = {nf(t0)}, {fp(p0)}; test: "
        f"r(s G1/G2) = {nf(pcor[0].statistic, 3)}, r(bez G1/G2) = {nf(pcor[1].statistic, 3)}, {fp(pcor[1].pvalue)}",
        concl(p0, "Popisné proměnné (zázemí, návyky, životní styl) mají reálnou prediktivní hodnotu. "
                  "Vysvětlují ale jen menší část rozptylu G3: individuální predikce bez předchozích "
                  "známek je nepřesná.", "Model bez G1/G2 není lepší než průměr."),
        fp(p0), verdict_of(p0))

# --- Obr: permutační důležitost (RF) obě varianty
imp_res = {}
for v in VARIANTS:
    pipe = fitted[(v, "Random Forest")][0]
    feats = VARIANTS[v]
    pi = permutation_importance(pipe, X_te[feats], y_te, n_repeats=30, random_state=RS,
                                scoring="neg_root_mean_squared_error", n_jobs=-1)
    imp_res[v] = pd.DataFrame({"mean": pi.importances_mean, "sd": pi.importances_std}, index=feats)
fig, axes = plt.subplots(1, 2, figsize=(12.5, 5.6))
for ax, v in zip(axes, VARIANTS):
    ir = imp_res[v].sort_values("mean", ascending=False)[:12][::-1]
    ax.barh([LAB[c] for c in ir.index], ir["mean"], xerr=ir["sd"], capsize=2,
            color=[TYPE_COLOR[var_type(c)] if c not in GR else PAL[1] for c in ir.index], height=0.7)
    ax.axvline(0, color="#333", lw=0.8)
    ax.set_xlabel("nárůst RMSE po promíchání proměnné")
    ax.set_title(f"Random Forest – {v}")
    ax.grid(axis="y", visible=False)
axes[1].legend(handles=[Patch(color=TYPE_COLOR[t], label=t) for t in TYPE_COLOR] +
               [Patch(color=PAL[1], label="předchozí známka")], loc="lower right", fontsize=9)
fig.tight_layout()
# OLS bez G1/G2 – standardizované koeficienty
ols_names, ols_cols, ols_parent = [], [], []
for c in DESC:
    ols_names.append(LAB[c]); ols_cols.append(IMP[c].values); ols_parent.append(c)
for c in NOM:
    ref = {"Mjob": "other", "Fjob": "other", "reason": "course", "guardian": "mother"}[c]
    for lev_ in sorted(IMP_NOM[c].unique()):
        if lev_ == ref:
            continue
        ols_names.append(f"{LAB[c]}: {LEVELS[c][lev_]}")
        ols_cols.append((IMP_NOM[c] == lev_).astype(float).values)
        ols_parent.append(c)
Xo = np.column_stack(ols_cols)
Xo = (Xo - Xo.mean(0)) / Xo.std(0, ddof=1)
reg_o = ols(Xo, d["G3"].values)
co = pd.DataFrame({"name": ols_names, "parent": ols_parent, "b": reg_o["beta"][1:], "p": reg_o["p"][1:]})
co["p_holm"] = holm(co["p"])
abs_by_parent = co.assign(a=co.b.abs()).groupby("parent")["a"].max()
ir = imp_res["bez G1 a G2"]["mean"]
common = [c for c in ir.index if c in abs_by_parent.index]
rs_imp = stats.spearmanr(ir[common], abs_by_parent[common])
top_rf = imp_res["bez G1 a G2"].sort_values("mean", ascending=False).index[:5]
share_g = imp_res["s G1 a G2"].loc[["G1", "G2"], "mean"].sum() / imp_res["s G1 a G2"]["mean"].clip(lower=0).sum()
add_fig(body, fig, "dulezitost_promennych", "Permutační důležitost proměnných (Random Forest, testovací množina)",
        f"""Důležitost = o kolik se zhorší RMSE na testovacích datech, když hodnoty proměnné náhodně
        promícháme (30 opakování, chybové úsečky = sd). Vlevo (s G1, G2) jednoznačně dominuje G2,
        předchozí známky tvoří {pct(share_g, 0)} celkové důležitosti. Ostatní proměnné jsou vedle nich
        téměř nevýznamné, model tedy hlavně „opisuje“ G2. Vpravo (bez G1, G2) jsou nejdůležitější:
        {', '.join(LAB[c] for c in top_rf)}.""",
        "pořadí důležitosti proměnných podle Random Forestu nesouvisí s pořadím velikosti jejich "
        "koeficientů v lineární regresi (obr. níže), tj. žebříček faktorů závisí na zvoleném modelu.",
        "oba modely řadí proměnné podobně.",
        "Spearmanova korelace mezi permutační důležitostí (RF, bez G1/G2) a |standardizovaným koeficientem| "
        "OLS přes všech 30 proměnných (u nominálních proměnných max. |koeficient| dummy proměnných).",
        f"ρ = {nf(rs_imp.statistic, 3)}, {fp(rs_imp.pvalue)}, n = {len(common)} proměnných",
        concl(rs_imp.pvalue, "Žebříček důležitosti je mezi lineárním a nelineárním modelem konzistentní, "
                             "takže hlavní faktory nejsou artefaktem jednoho modelu.",
              "Pořadí důležitosti se mezi modely liší. Žebříček proto interpretujeme opatrně a "
              "spoléháme hlavně na proměnné, které vycházejí v obou modelech."),
        fp(rs_imp.pvalue), verdict_of(rs_imp.pvalue))

# --- Obr: koeficienty OLS bez G
cs = co.reindex(co.b.abs().sort_values(ascending=False).index)[:20].iloc[::-1]
fig, ax = plt.subplots(figsize=(8, 7))
ax.barh(cs["name"], cs["b"], color=[PAL[0] if b > 0 else PAL[1] for b in cs["b"]], height=0.7)
ax.axvline(0, color="#333", lw=0.8)
ax.set_xlabel("změna G3 (body) při zvýšení proměnné o 1 sd")
ax.set_title("Lineární regrese bez G1/G2 – koeficienty")
ax.grid(axis="y", visible=False)
ax.legend(handles=[Patch(color=PAL[0], label="kladný vliv"), Patch(color=PAL[1], label="záporný vliv")],
          loc="lower right")
sig_o = co[co.p_holm < ALPHA].sort_values("b", key=abs, ascending=False)
add_fig(body, fig, "ols_koeficienty", "Standardizované koeficienty lineární regrese G3 bez G1 a G2 (20 největších)",
        f"""Koeficient udává, o kolik bodů se změní očekávaná G3, když proměnná vzroste o jednu směrodatnou
        odchylku a ostatní proměnné zůstanou stejné. Výsledek je tak očištěný od vzájemných souvislostí
        prediktorů, na rozdíl od jednoduchých korelací v kap. 4. Model na všech {N} studentech má
        R² = {nf(reg_o['r2'], 3)} (upravené {nf(reg_o['adj'], 3)}), F = {nf(reg_o['F'])}, {fp(reg_o['pF'])}.
        Nejsilnější vliv: {', '.join(f"{r['name']} ({'+' if r['b'] > 0 else '−'}{nf(abs(r['b']))})" for _, r in co.reindex(co.b.abs().sort_values(ascending=False).index)[:6].iterrows())}.""",
        "koeficient proměnné je nulový (proměnná po zohlednění ostatních G3 neovlivňuje), pro každý "
        "z koeficientů.",
        "koeficient je nenulový.",
        f"t-test regresních koeficientů OLS (n = {N}, {len(co)} prediktorů). {len(co)} testů → "
        "<b>Holmova korekce</b>. Celkový F-test modelu.",
        f"Po korekci významné: " + (", ".join(f"{r['name']} (β = {nf(r['b'])}, p<sub>Holm</sub> {fp(r['p_holm'])[2:]})"
                                         for _, r in sig_o.iterrows()) or "žádný koeficient"),
        f"H0 zamítáme u {len(sig_o)} prediktorů. Ostatní proměnné po zohlednění těchto faktorů "
        f"samostatně G3 neovlivňují (jejich vliv se překrývá s jinými proměnnými, nebo je příliš slabý).",
        f"{len(co)} testů, Holm", f"{len(sig_o)}/{len(co)} zamítnuto")

rf_top = list(imp_res["bez G1 a G2"].sort_values("mean", ascending=False).index[:8])
ols_top = list(abs_by_parent.sort_values(ascending=False).index[:8])
both = [c for c in rf_top if c in ols_top]
age_row = co[co.parent == "age"].iloc[0]
age_note = (f"Zajímavý je věk: v jednoduché korelaci s G3 téměř nesouvisí "
            f"(ρ = {nf(rho.set_index('var').loc['age', 'rho'])}), v modelu má ale kladný koeficient "
            f"(β = {nf(age_row['b'])}). Při stejném počtu neúspěchů tedy mají starší studenti spíš lepší známky. "
            f"Starší studenti častěji opakovali ročník, a když to model zohlední, věk sám nevadí. "
            if age_row["p_holm"] < ALPHA and age_row["b"] > 0 else "")
ols_sig_names = ", ".join(f"{r['name']} ({'+' if r['b'] > 0 else '−'})" for _, r in sig_o.iterrows())
para(body, f"""<b>Co model říká o datech:</b> (1) Nejlepší prediktor G3 jsou předchozí známky, hlavně
G2. S nimi dosahuje i jednoduchá lineární regrese R² ≈ {nf(rw_.loc[('s G1 a G2', 'Lineární regrese'), 'test_r2'], 2)}
a průměrné chyby kolem {nf(rw_.loc[('s G1 a G2', 'Lineární regrese'), 'test_mae'], 1)} bodu.
(2) Bez předchozích známek vysvětlí popisné proměnné jen asi {pct(rw_.loc[('bez G1 a G2', bn), 'cv_r2'], 0)}
rozptylu (chyba asi {nf(rw_.loc[('bez G1 a G2', bn), 'test_mae'], 1)} bodu). Ze zázemí a návyků
studenta tedy lze odhadnout spíš trend než konkrétní známku. (3) Mezi 8 nejdůležitějšími
proměnnými se Random Forest a lineární regrese shodují na: <b>{', '.join(LAB[c] for c in both)}</b>.
Po zohlednění všech ostatních proměnných zůstávají v lineární regresi významné (Holm): {ols_sig_names}.
Nejsilnějším a nejstabilnějším faktorem jsou ve všech analýzách <b>dřívější neúspěchy</b>.
Následují <b>zájem o VŠ</b>, <b>čas na studium</b> a <b>škola</b>. Vzdělání rodičů a alkohol mají
v jednoduchých korelacích (kap. 4) významný vztah, v modelu se ale jejich vliv částečně
překrývá s ostatními proměnnými (např. vzdělání rodičů souvisí se školou a zájmem o VŠ).
{age_note}Jde o souvislosti, ne nutně příčiny: neúspěchy i nízká motivace mohou mít společnou příčinu.""")

# --- Analýza citlivosti: výsledky s nulami
from sklearn.model_selection import KFold, cross_val_predict  # noqa: E402
body.append("<h3>Analýza citlivosti: co kdyby studenti s G3 = 0 zůstali ve všech analýzách</h3>")
rho_all = []
for c in DESC:
    sub_ = EA[[c, "G3"]].dropna()
    r_ = stats.spearmanr(sub_[c], sub_["G3"])
    rho_all.append((c, r_.statistic, r_.pvalue))
rho_all = pd.DataFrame(rho_all, columns=["var", "rho", "p"]).set_index("var")
rho_all["p_holm"] = holm(rho_all["p"])
n_sig_all = int((rho_all["p_holm"] < ALPHA).sum())
rho_i = rho.set_index("var")
top_v = rho_i["rho"].abs().sort_values(ascending=False).index[:6]
EA_m = EA[FEAT_G].copy()
yA = G3A
sens_cv = {}
for v_, feats_, mname_ in [("bez G1 a G2", FEAT_NO_G, best["bez G1 a G2"]), ("s G1 a G2", FEAT_G, best["s G1 a G2"])]:
    pipe_ = Pipeline([("pre", make_pre(feats_)), ("model", MODELS[mname_]())])
    cvr_ = cross_validate(pipe_, EA_m[feats_], yA, cv=cv, scoring=("neg_root_mean_squared_error", "r2"))
    oof = cross_val_predict(pipe_, EA_m[feats_], yA, cv=KFold(5, shuffle=True, random_state=RS))
    sens_cv[v_] = dict(model=mname_, r2=cvr_["test_r2"].mean(), rmse=-cvr_["test_neg_root_mean_squared_error"].mean(),
                       pred0=oof[~POS].mean(), rmse_pos=np.sqrt(((oof[POS] - yA[POS]) ** 2).mean()),
                       rmse_zero=np.sqrt(((oof[~POS] - yA[~POS]) ** 2).mean()))
rb = res.set_index(["varianta", "model"])
sens_rows = [("počet popisných proměnných významně souvisejících s G3 (Spearman, Holm)",
              str(len(sig)), str(n_sig_all))]
for v_ in top_v:
    sens_rows.append((f"ρ s G3: {LAB[v_]}", nf(rho_i.loc[v_, "rho"]), nf(rho_all.loc[v_, "rho"])))
sens_rows += [
    ("G3 ~ G1 + G2: R²", nf(reg["r2"], 3), nf(reg_all["r2"], 3)),
    ("G3 ~ G1 + G2: koeficient G1", nf(reg["beta"][1], 3), nf(reg_all["beta"][1], 3)),
    ("G3 ~ G1 + G2: koeficient G2", nf(reg["beta"][2], 3), nf(reg_all["beta"][2], 3)),
]
for v_ in ["bez G1 a G2", "s G1 a G2"]:
    m_ = sens_cv[v_]["model"]
    sens_rows += [(f"model {v_} ({m_}): CV R²", nf(rb.loc[(v_, m_), "cv_r2"], 3), nf(sens_cv[v_]["r2"], 3)),
                  (f"model {v_} ({m_}): CV RMSE", nf(rb.loc[(v_, m_), "cv_rmse"]), nf(sens_cv[v_]["rmse"]))]
sens_rows.append(("model bez G1 a G2: průměrná predikce pro studenty s G3 = 0", "–",
                  nf(sens_cv["bez G1 a G2"]["pred0"], 1)))
sens = pd.DataFrame(sens_rows, columns=["výsledek", f"bez nul (n = {N})", f"s nulami (n = {NA_})"])
top5_a = set(rho_i["rho"].abs().sort_values(ascending=False).index[:5])
top5_b = set(rho_all["rho"].abs().sort_values(ascending=False).index[:5])
same_sign = bool((np.sign(rho_i.loc[top_v, "rho"]) == np.sign(rho_all.loc[top_v, "rho"])).all())
SENS_OK = same_sign and len(top5_a & top5_b) >= 4
para(body, f"""Abychom ukázali, že závěry nestojí na vyřazení {len(ZERO)} studentů s G3 = 0, zopakovali
jsme hlavní výpočty se všemi {NA_} studenty (nula jako známka 0). Modely jsme hodnotili stejnou
opakovanou křížovou validací (5 × 5) na všech datech.""")
body.append(table_html(sens, index=False, caption="Tabulka 12: Analýza citlivosti – hlavní výsledky bez studentů s G3 = 0 a s nimi."))
sb_ = sens_cv["bez G1 a G2"]
para(body, f"""<b>Co z toho plyne:</b> {'Korelace s G3 mají se zahrnutými nulami stejná znaménka a pořadí nejsilnějších proměnných se skoro nemění' if SENS_OK else 'Některé korelace se se zahrnutými nulami mění, závěry o jednotlivých proměnných proto bereme opatrně'}
({len(top5_a & top5_b)} z 5 nejsilnějších proměnných je stejných). Hlavní rozdíl je v přesnosti
modelu: s nulami roste chyba (CV RMSE {nf(rb.loc[('bez G1 a G2', sb_['model']), 'cv_rmse'])} → {nf(sb_['rmse'])}).
Model bez G1 a G2 totiž studentům s G3 = 0 předpovídá v průměru {nf(sb_['pred0'], 1)} bodu, tj. jejich
nulu z popisných proměnných vůbec nepozná (RMSE jen pro ně {nf(sb_['rmse_zero'], 1)} bodu, pro ostatní
{nf(sb_['rmse_pos'], 1)}). Nedokončení kurzu je tedy jiný jev než výše známky: kdybychom nuly
v regresi nechali, model by je stejně nepředpověděl a jen by zhoršil odhad pro ostatní. Proto je
správné nuly analyzovat zvlášť (obr. profilu studentů s G3 = 0 v kap. 6), ne jako nejnižší známku.""")

# ════════════════════════════════════════════════════════════════════════════
# 8. Shrnutí
# ════════════════════════════════════════════════════════════════════════════
print("Kapitola 8 – shrnutí")
body = section("shrnuti", "8. Shrnutí závěrů")
body.append(f"""<ol class="concl">
<li><b>Data a předzpracování.</b> V datech byly nevalidní hodnoty (věk 0, absence −1) a chybějící
hodnoty u pohlaví, internetu a nominálních proměnných. Převedli jsme je na chybějící a pro
vícerozměrné metody je doplnili metodou KNN. {len(ZERO)} studentů s G3 = 0 ({int((ZERO['school'] == 'MS').sum())}
z {len(ZERO)} na škole MS) jsme vyřadili jen z analýz, kde je G3 cílová proměnná: jejich nula neodpovídá
výkonu (G1 měli {int(ZERO['G1'].min())}–{int(ZERO['G1'].max())}), ale nedokončení kurzu. V popisu proměnných
a ve vícerozměrných metodách zůstali. {('Významně se od ostatních liší: ' + ', '.join(zp_sig['lab']) + '. ') if len(zp_sig) else ''}Analýza
citlivosti ukazuje, že {'hlavní závěry na tomto rozhodnutí nezávisí' if SENS_OK else 'část závěrů na tomto rozhodnutí závisí'}.</li>
<li><b>Rozdělení.</b> Známky nemají přesně normální rozdělení (Shapiro–Wilk, Mardia), bez nul je
ale G3 přibližně symetrická (šikmost {nf(sk)}). Absence jsou silně zešikmené. Proto jsme převážně
používali neparametrické testy a Spearmanovu korelaci.</li>
<li><b>Faktory související s G3</b> (výzkumná otázka 1). Významně s G3 souvisí {len(sig)} z 26 popisných
proměnných. Nejsilněji {', '.join(f"{LAB[v]} (ρ = {nf(r)})" for v, r in zip(sig['var'][:6], sig['rho'][:6]))}. Efekty jednotlivých proměnných jsou ale
malé až střední (|ρ| ≤ {nf(sig['rho'].abs().max())}). Mezi školami se liší celý profil známek
G1–G3 (Hotelling T², {fp(p_h)}).</li>
<li><b>Struktura dat</b> (výzkumná otázka 2). PCA ukazuje, že informace je rozprostřená do mnoha
dimenzí (PC1 + PC2 = {pct(var_r[:2].sum(), 0)} rozptylu). Faktorová analýza našla 4 interpretovatelné
faktory: životní styl (alkohol, chození ven), vzdělání rodičů, škola a bydliště, motivace a
studijní historie (zájem o VŠ, neúspěchy, věk).
Přirozeně oddělené skupiny studentů v datech nejsou (silueta {nf(sil_k, 2)}, permutační test
p = {nf(p_sil, 2)}, slabá shoda k-means a Wardovy metody). Segmentace na {K} profily (rizikový
životní styl / nižší zázemí / vyšší zázemí) je ale užitečná pro popis: segmenty se v G3 liší,
i když známky do shlukování nevstupovaly.</li>
<li><b>Vztah G1, G2, G3</b> (výzkumná otázka 3). G3 není průměrem G1 a G2 (shoda jen u
{pct(k_mean[1], 0)} studentů, F-test omezení {fp(p_r)}). Je na nich ale silně závislá
(R² = {nf(reg['r2'], 2)}), G2 má větší váhu než G1 a G3 je v průměru o {nf(diff.mean())} bodu vyšší
než průměr G1 a G2.</li>
<li><b>Predikce</b> (výzkumná otázka 4). S G1 a G2 predikuje nejlepší model G3 s chybou
RMSE ≈ {nf(rw_.loc[('s G1 a G2', bw), 'test_rmse'], 2)} bodu (test R² ≈ {nf(rw_.loc[('s G1 a G2', bw), 'test_r2'], 2)}),
ale jde převážně o „opisování“ G2 ({pct(share_g, 0)} permutační důležitosti připadá na G1 a G2). Bez G1 a G2 je
RMSE ≈ {nf(rw_.loc[('bez G1 a G2', bn), 'cv_rmse'], 2)} bodu a R² ≈ {nf(rw_.loc[('bez G1 a G2', bn), 'cv_r2'], 2)}
(křížová validace; na testovací množině RMSE {nf(rw_.loc[('bez G1 a G2', bn), 'test_rmse'], 2)}, R² {nf(rw_.loc[('bez G1 a G2', bn), 'test_r2'], 2)}). Popisné proměnné mají statisticky
významnou, ale omezenou prediktivní sílu. Pro včasnou identifikaci ohrožených studentů jsou
užitečné hlavně dřívější neúspěchy, škola, motivace ke studiu na VŠ a studijní návyky.</li>
<li><b>Omezení.</b> Jde o observační data, zjištěné vztahy nejsou kauzální. Ordinální škály
jsou subjektivní odpovědi z dotazníku. Chybějících absencí je hodně (34 %). Mnoho binárních
proměnných je nevyrovnaných, takže testy pro malé skupiny mají nízkou sílu.</li>
</ol>""")
sm = pd.DataFrame(SUMMARY_ROWS)
sm["obr"] = sm["obr"].map(lambda v: f"<a href='#obr{v}'>{v}</a>")
sm = sm[["obr", "title", "h0", "p", "verdict"]]
sm.columns = ["obr.", "graf", "H0", "p-hodnota", "H0"]
body.append("<h3>Přehled všech testovaných hypotéz (α = 0,05)</h3>")
body.append(table_html(sm, index=False))

# ════════════════════════════════════════════════════════════════════════════
# Export čísel pro prezentaci (čte je generate_pptx.py)
# ════════════════════════════════════════════════════════════════════════════
import json
import re


def _plain(s):
    return re.sub(r"\s+", " ", html_lib.unescape(re.sub(r"<[^>]+>", "", str(s)))).strip()


_cl_g3 = [G3A[(lab_km == k_) & POS] for k_ in range(K)]
PPT_DATA = {
    "n_raw": len(raw), "n": N, "n_all": NA_, "n_zero": len(ZERO), "n_zero_ms": int((ZERO["school"] == "MS").sum()),
    "n_vars": raw.shape[1],
    "missing": [{"lab": l_, "chybi": m_, "nevalidni": i_}
                for l_, m_, i_ in zip(miss_lab, cnt_missing, cnt_invalid)],
    "grade_hist": {g: [int((df[g] == v).sum()) for v in range(21)] for g in GR},
    "grade_mean": {g: float(d[g].mean()) for g in GR},
    "rho": [{"lab": LAB[v], "typ": var_type(v), "rho": float(r), "p_holm": float(p)}
            for v, r, p in zip(rho["var"], rho["rho"], rho["p_holm"])],
    "n_sig_rho": int(len(sig)),
    "hotelling_p": float(p_h),
    "eig": [float(x) for x in eig], "pa95": [float(x) for x in pa95], "var_r": [float(x) for x in var_r],
    "n_pa": n_pa, "n_kaiser": n_kaiser, "kmo": float(kmo_v), "bartlett_p": float(p_b),
    "k_fa": K_FA, "fa_desc": [_plain(s) for s in fa_desc],
    "k": K, "sil": float(sil_k), "p_sil": float(p_sil),
    "cl_sizes": [int(s_) for s_ in np.bincount(lab_km)], "cl_names": cl_names,
    "cl_g3_mean": [float(g.mean()) for g in _cl_g3], "cl_zero": [int(v_) for v_ in z_cl],
    "p_tsne": float(p_tsne),
    "zero_profile": [{"lab": r_["lab"], "s0": float(r_["s0"]), "s1": float(r_["s1"]), "k0": int(r_["k0"]),
                      "n0": int(r_["n0"]), "p_holm": float(r_["p_holm"])} for _, r_ in zp.iterrows()],
    "zero_g1": [int(ZERO["G1"].min()), int(ZERO["G1"].max())], "zero_g2_zero": int((ZERO["G2"] == 0).sum()),
    "sens": {"n_sig": [int(len(sig)), n_sig_all], "ok": SENS_OK,
             "rho": [{"lab": LAB[v_], "a": float(rho_i.loc[v_, "rho"]), "b": float(rho_all.loc[v_, "rho"])} for v_ in top_v],
             "r2_g": [float(reg["r2"]), float(reg_all["r2"])],
             "nog": {"model": sb_["model"], "r2": [float(rb.loc[("bez G1 a G2", sb_["model"]), "cv_r2"]), float(sb_["r2"])],
                     "rmse": [float(rb.loc[("bez G1 a G2", sb_["model"]), "cv_rmse"]), float(sb_["rmse"])],
                     "pred0": float(sb_["pred0"]), "rmse_zero": float(sb_["rmse_zero"]), "rmse_pos": float(sb_["rmse_pos"])}},
    "g_match_n": int(k_mean[0]), "g_match_share": float(k_mean[1]),
    "g_ols": {"r2": float(reg["r2"]), "b0": float(reg["beta"][0]), "b1": float(reg["beta"][1]),
              "b2": float(reg["beta"][2]), "F_restr": float(F_r), "p_restr": float(p_r)},
    "g_diff_mean": float(diff.mean()),
    "models": [{k_: (float(v_) if isinstance(v_, (float, np.floating)) else v_) for k_, v_ in r_.items()}
               for r_ in results],
    "best": best, "share_g": float(share_g),
    "imp": {v: [{"lab": LAB[c], "g": c in GR, "mean": float(m_)}
                for c, m_ in imp_res[v]["mean"].sort_values(ascending=False)[:10].items()] for v in VARIANTS},
    "ols_coef": [{"lab": r_["name"], "b": float(r_["b"]), "p_holm": float(r_["p_holm"])}
                 for _, r_ in co.reindex(co.b.abs().sort_values(ascending=False).index)[:12].iterrows()],
    "figures": [{k_: (_plain(r_[k_]) if isinstance(r_[k_], str) else r_[k_]) for k_ in
                 ["obr", "name", "title", "popis", "h0", "h1", "test", "vysledek", "zaver", "p", "verdict"]}
                for r_ in SUMMARY_ROWS],
}
(HERE / "pptx_data.json").write_text(json.dumps(PPT_DATA, ensure_ascii=False, indent=1), encoding="utf-8")
print("Data pro prezentaci uložena: pptx_data.json")

# ════════════════════════════════════════════════════════════════════════════
# Sestavení HTML
# ════════════════════════════════════════════════════════════════════════════
CSS = """
*{box-sizing:border-box}
body{font-family:"Segoe UI",Calibri,Arial,sans-serif;color:#1d1d1f;background:#f4f4f6;margin:0;line-height:1.55;font-size:15px}
.wrap{max-width:1000px;margin:0 auto;background:#fff;padding:36px 54px 60px}
h1{font-size:30px;margin:0 0 4px;color:#3b1f6e}
.sub{color:#555;margin:0 0 24px}
h2{font-size:22px;color:#3b1f6e;border-bottom:3px solid #2ca02c;padding-bottom:4px;margin-top:46px}
h3{font-size:17px;color:#333;margin-top:26px}
nav.toc{background:#f6f3fb;border-left:4px solid #9467bd;padding:10px 20px;margin:18px 0}
nav.toc a{color:#3b1f6e;text-decoration:none}
nav.toc li{margin:2px 0}
p{margin:10px 0}
.fig{margin:26px 0;padding:14px 16px;border:1px solid #e2e2e6;border-radius:8px;background:#fff;page-break-inside:avoid;break-inside:avoid}
.fig img{display:block;max-width:100%;margin:0 auto}
.ftitle{font-weight:700;color:#3b1f6e;margin:12px 0 4px}
figcaption p{margin:6px 0}
table.hyp{border-collapse:collapse;width:100%;margin-top:8px;font-size:14px}
table.hyp th{text-align:left;vertical-align:top;width:92px;padding:5px 8px;background:#f1eef7;color:#3b1f6e;border-bottom:1px solid #fff}
table.hyp td{padding:5px 10px;border-bottom:1px solid #eee;vertical-align:top}
.twrap{overflow-x:auto;margin:14px 0}
.tcap{font-size:13px;color:#444;font-weight:600;margin-bottom:4px}
table.tbl{border-collapse:collapse;font-size:13px;width:100%}
table.tbl th{background:#eef6ee;color:#1f4d1f;padding:5px 8px;text-align:left;border-bottom:2px solid #2ca02c}
table.tbl td{padding:4px 8px;border-bottom:1px solid #eee;vertical-align:top}
table.tbl tr:nth-child(even) td{background:#fafafa}
ol li{margin:6px 0}
ol.concl li{margin:10px 0}
.note{font-size:13px;color:#555}
code{background:#f3f3f3;padding:1px 4px;border-radius:3px}
@media print{
  body{background:#fff;font-size:11.5pt}
  .wrap{max-width:none;padding:0}
  h2{page-break-before:always;break-before:page}
  h2.first{page-break-before:avoid;break-before:avoid}
  .fig{border:none;padding:0}
  nav.toc{page-break-after:always}
  a{color:inherit;text-decoration:none}
}
@page{size:A4;margin:16mm 14mm}
"""
toc = "".join(f"<li><a href='#{sid}'>{esc(title)}</a></li>" for sid, title, _ in SECTIONS)
content = ""
for i, (sid, title, parts) in enumerate(SECTIONS):
    cls = " class='first'" if i == 0 else ""
    content += f"<h2 id='{sid}'{cls}>{esc(title)}</h2>\n" + "\n".join(parts)
html_doc = f"""<!DOCTYPE html>
<html lang="cs"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Úspěšnost studentů – vícerozměrná analýza dat</title>
<style>{CSS}</style></head>
<body><div class="wrap">
<h1>Úspěšnost studentů – vícerozměrná analýza dat</h1>
<p class="sub">Projekt do předmětu Vícerozměrná analýza dat (VMM) · datový soubor student_performance_Final.csv ·
vygenerováno skriptem <code>report/generate_report.py</code> dne {date.today().strftime('%d. %m. %Y')}</p>
<p class="note">Struktura: každý obrázek má pod sebou krátké vysvětlení, testovanou hypotézu (H0/H1), použitý
test a důvod jeho volby, výsledek s p-hodnotou a závěr na hladině významnosti α = 0,05. Pokud se testuje víc
hypotéz najednou, uvádíme p-hodnoty po Holmově korekci (p<sub>Holm</sub>).</p>
<nav class="toc"><b>Obsah</b><ul style="list-style:none;padding-left:8px">{toc}</ul></nav>
{content}
</div></body></html>"""
out_html = HERE / "report.html"
out_html.write_text(html_doc, encoding="utf-8")
print(f"HTML uložen: {out_html}")

# ════════════════════════════════════════════════════════════════════════════
# Export do PDF (Edge / Chrome headless)
# ════════════════════════════════════════════════════════════════════════════
candidates = [
    shutil.which("msedge"), shutil.which("chrome"), shutil.which("google-chrome"), shutil.which("chromium"),
    r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
    r"C:\Program Files\Google\Chrome\Application\chrome.exe",
]
browser = next((c for c in candidates if c and Path(c).exists()), None)
out_pdf = HERE / "report.pdf"
if browser:
    with tempfile.TemporaryDirectory() as prof_dir:
        cmd = [browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
               f"--user-data-dir={prof_dir}", f"--print-to-pdf={out_pdf}", out_html.as_uri()]
        try:
            subprocess.run(cmd, check=True, timeout=180, capture_output=True)
            print(f"PDF uložen: {out_pdf}")
        except Exception as exc:  # noqa: BLE001
            print(f"PDF export selhal ({exc}); otevřete report.html v prohlížeči a použijte Tisk → Uložit jako PDF.")
else:
    print("Prohlížeč pro PDF export nenalezen; otevřete report.html a použijte Tisk → Uložit jako PDF.")
print("Hotovo.")
