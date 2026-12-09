"""Generuje prezentaci prezentace.pptx z výsledků reportu.

Spuštění (nejdřív musí proběhnout generate_report.py, který vytvoří pptx_data.json a figures/):
    python projekt/report/generate_pptx.py

Vše v prezentaci je upravitelné v PowerPointu:
- nadpisy a texty jsou běžná textová pole,
- jednoduché grafy (sloupcové, čárové) jsou nativní grafy PowerPointu – data se dají
  upravit přes pravé tlačítko → Upravit data, barvy přes Formát datové řady,
- tabulka výsledků modelů je nativní tabulka,
- složitější grafy (heatmapy, biplot, dendrogram, t-SNE, hustotní mapy) jsou obrázky z figures/,
- poznámky řečníka s komentářem k testům se přidají jen při SPEAKER_NOTES = True.
"""
from __future__ import annotations

import math
import json
from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LEGEND_POSITION, XL_MARKER_STYLE, XL_TICK_LABEL_POSITION
from pptx.enum.dml import MSO_LINE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Emu, Inches, Pt

HERE = Path(__file__).resolve().parent
FIG = HERE / "figures"
TEMPLATE = HERE.parent / "konzultace.pptx"      # stejný vzhled (motiv Office, 16:9) jako konzultace
OUT = HERE / "prezentace_vygenerovana.pptx"   # NE prezentace.pptx – ta je finální a ručně upravená
SPEAKER_NOTES = False                            # True = přidat poznámky řečníka (H0/H1, testy) z reportu
D = json.loads((HERE / "pptx_data.json").read_text(encoding="utf-8"))
FIGS = {f["name"]: f for f in D["figures"]}

# barvy shodné s reportem (tab10 bez modro-oranžové dvojice na prvních místech)
GREEN, PURPLE, RED, CYAN, BROWN, PINK = "2CA02C", "9467BD", "D62728", "17BECF", "8C564B", "E377C2"
GRAY, LIGHT, TEXT, MUTED = "B5B5B5", "E6E6E6", "1D1D1F", "666666"
G_COL = {"G1": GREEN, "G2": PURPLE, "G3": RED}
VAR_COL = {"s G1 a G2": GREEN, "bez G1 a G2": PURPLE}


def res(name):
    """Krátký výsledek testu k obrázku: p-hodnota, nebo počet zamítnutých H0 při více testech."""
    f = FIGS[name]
    if f["p"].startswith("p"):
        return f["p"]
    k, n = f["verdict"].split()[0].split("/")
    return f"H0 zamítnuta v {k} z {n} testů"


def rgb(h):
    return RGBColor.from_string(h)


def nf(x, d=2):
    s = f"{x:.{d}f}".replace(".", ",")
    return "0" + s[2:] if s.startswith("-0") and float(s.replace(",", ".")) == 0 else s.replace("-", "−")


def pct(x, d=1):
    return nf(100 * x, d) + " %"


def fp(p):
    return "p < 0,001" if p < 0.001 else f"p = {nf(p, 3)}"


# ─────────────────────────────── šablona ───────────────────────────────
prs = Presentation(str(TEMPLATE))
sld_ids = prs.slides._sldIdLst
for sid in list(sld_ids):                       # smazat staré snímky, ponechat motiv a rozvržení
    prs.part.drop_rel(sid.get(qn("r:id")))
    sld_ids.remove(sid)
LAYOUT = {l.name: l for l in prs.slide_layouts}
L_TITLE = LAYOUT.get("Úvodní snímek", prs.slide_layouts[0])
L_ONLY = LAYOUT.get("Jenom nadpis", prs.slide_layouts[5])
SW, SH = prs.slide_width, prs.slide_height


def notes(slide, *names, extra=""):
    """Poznámky řečníka: komentář a test z reportu pro dané obrázky."""
    parts = [extra] if extra else []
    for n in names:
        f = FIGS[n]
        parts.append(
            f"Obr. {f['obr']} v reportu – {f['title']}\n"
            f"Co graf ukazuje: {f['popis']}\n"
            f"H0: {f['h0']}\nH1: {f['h1']}\n"
            f"Test: {f['test']}\n"
            f"Výsledek: {f['vysledek']}\n"
            f"Závěr: {f['zaver']}")
    slide.notes_slide.notes_text_frame.text = "\n\n".join(parts)


def new_slide(title):
    s = prs.slides.add_slide(L_ONLY)
    t = s.shapes.title
    t.left, t.top, t.width, t.height = Inches(0.55), Inches(0.3), Inches(12.2), Inches(0.9)
    t.text = title
    tf = t.text_frame
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    for p in tf.paragraphs:
        for r in p.runs:
            r.font.size = Pt(34)
            r.font.bold = True
            r.font.color.rgb = rgb(TEXT)
    return s


def text(slide, x, y, w, h, paras, size=18, color=TEXT, bullet=False, align=None, anchor=MSO_ANCHOR.TOP,
         space=6):
    """paras: seznam odstavců; odstavec = str nebo seznam (text, {bold, color, size}) úseků."""
    tb = slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.space_after = Pt(space)
        if align:
            p.alignment = align
        if bullet:
            pPr = p._p.get_or_add_pPr()
            pPr.set("marL", str(Inches(0.3)))
            pPr.set("indent", str(-Inches(0.3)))
            bu = pPr.makeelement(qn("a:buChar"), {"char": "•"})
            pPr.append(bu)
        runs = [(para, {})] if isinstance(para, str) else para
        for t_, o in runs:
            r = p.add_run()
            r.text = t_
            r.font.size = Pt(o.get("size", size))
            r.font.bold = o.get("bold", False)
            r.font.color.rgb = rgb(o.get("color", color))
    return tb


def tile(slide, x, y, w, big, label, color, big_size=40, h=1.35):
    """Velké číslo + krátký popisek, vlevo barevný proužek."""
    bar = slide.shapes.add_shape(1, Inches(x), Inches(y + 0.08), Inches(0.09), Inches(h - 0.16))
    bar.fill.solid()
    bar.fill.fore_color.rgb = rgb(color)
    bar.line.fill.background()
    text(slide, x + 0.22, y, w - 0.22, h,
         [[(big, {"bold": True, "size": big_size, "color": color})], [(label, {"size": 15, "color": MUTED})]],
         space=0, anchor=MSO_ANCHOR.MIDDLE)


def footer(slide, s):
    text(slide, 0.55, 6.85, 12.2, 0.45, [s], size=12, color=MUTED)


def image(slide, name, x, y, w, h):
    path = next(FIG.glob(f"*_{name}.png"))
    iw, ih = Image.open(path).size
    sc = min(w / iw, h / ih)
    pw, ph = iw * sc, ih * sc
    return slide.shapes.add_picture(str(path), Inches(x + (w - pw) / 2), Inches(y + (h - ph) / 2),
                                    Inches(pw), Inches(ph))


def chart(slide, kind, x, y, w, h, cats, series, colors, legend=True, fmt="0", vtitle=None, ctitle=None,
          font=12, gap=60, overlap=0):
    cd = CategoryChartData()
    cd.categories = cats
    for name, vals in series:
        cd.add_series(name, vals, number_format=fmt)
    gf = slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
    ch = gf.chart
    ch.font.size = Pt(font)
    ch.font.color.rgb = rgb(TEXT)
    ch.has_title = False
    ch.has_legend = legend
    if legend:
        ch.legend.position = XL_LEGEND_POSITION.TOP
        ch.legend.include_in_layout = False
        ch.legend.font.size = Pt(font)
    plot = ch.plots[0]
    if kind in (XL_CHART_TYPE.COLUMN_CLUSTERED, XL_CHART_TYPE.BAR_CLUSTERED, XL_CHART_TYPE.COLUMN_STACKED,
                XL_CHART_TYPE.BAR_STACKED):
        plot.gap_width = gap
        plot.overlap = overlap
    for ser, col in zip(plot.series, colors):
        if kind == XL_CHART_TYPE.LINE_MARKERS:
            ser.format.line.color.rgb = rgb(col)
            ser.format.line.width = Pt(2.25)
            ser.smooth = False
            ser.marker.style = XL_MARKER_STYLE.CIRCLE
            ser.marker.size = 7
            ser.marker.format.fill.solid()
            ser.marker.format.fill.fore_color.rgb = rgb(col)
            ser.marker.format.line.color.rgb = rgb("FFFFFF")
        else:
            ser.format.fill.solid()
            ser.format.fill.fore_color.rgb = rgb(col)
            ser.invert_if_negative = False
    va, ca = ch.value_axis, ch.category_axis
    va.has_major_gridlines = True
    va.major_gridlines.format.line.color.rgb = rgb(LIGHT)
    va.format.line.fill.background()
    va.tick_labels.font.size = Pt(font)
    ca.format.line.color.rgb = rgb("888888")
    ca.tick_labels.font.size = Pt(font)
    ca.tick_label_position = XL_TICK_LABEL_POSITION.LOW
    cax = ca._element                              # zobrazit všechny popisky kategorií
    skip = cax.makeelement(qn("c:tickLblSkip"), {"val": "1"})
    nml = cax.find(qn("c:noMultiLvlLbl"))
    nml.addprevious(skip) if nml is not None else cax.append(skip)
    for ax_, t_ in ((va, vtitle), (ca, ctitle)):
        if t_:
            ax_.has_title = True
            ax_.axis_title.text_frame.text = t_
            for r in ax_.axis_title.text_frame.paragraphs[0].runs:
                r.font.size = Pt(font)
                r.font.bold = False
                r.font.color.rgb = rgb(MUTED)
    return ch


def color_points(ch, cols):
    ser = ch.plots[0].series[0]
    for i, c in enumerate(cols):
        pt = ser.points[i]
        pt.format.fill.solid()
        pt.format.fill.fore_color.rgb = rgb(c)
        dpt = ser._element.get_or_add_dPt_for_point(i)   # záporné sloupce nebarvit bíle
        if dpt.find(qn("c:invertIfNegative")) is None:
            dpt.find(qn("c:idx")).addnext(dpt.makeelement(qn("c:invertIfNegative"), {"val": "0"}))


def legend_text(slide, x, y, items, size=13):
    """Ruční legenda pro graf s jednou řadou obarvenou po bodech."""
    text(slide, x, y, 6, 0.4,
         [sum(([("■ ", {"color": c, "size": size + 3}), (l + "    ", {"size": size, "color": MUTED})]
               for l, c in items), [])], space=0)


# ─────────────────────────────── snímky ───────────────────────────────
models = {(m["varianta"], m["model"]): m for m in D["models"]}
MNAMES = list(dict.fromkeys(m["model"] for m in D["models"]))
bw, bn = D["best"]["s G1 a G2"], D["best"]["bez G1 a G2"]
mw, mn = models[("s G1 a G2", bw)], models[("bez G1 a G2", bn)]
rho = D["rho"]
sig = sorted([r for r in rho if r["p_holm"] < 0.05], key=lambda r: -abs(r["rho"]))
g = D["g_ols"]

# 1 Titulní snímek
s = prs.slides.add_slide(L_TITLE)
s.shapes.title.text = "ÚSPĚŠNOST STUDENTŮ"
s.placeholders[1].text = "Vícerozměrná analýza dat – co souvisí s finální známkou G3\nJméno Příjmení · VMM 2026"
for r in s.shapes.title.text_frame.paragraphs[0].runs:
    r.font.bold = True
for p in s.placeholders[1].text_frame.paragraphs:
    for r in p.runs:
        r.font.color.rgb = rgb(MUTED)
s.notes_slide.notes_text_frame.text = (
    "Projekt: data o studentech dvou portugalských škol, cílem je zjistit, co souvisí s finální známkou G3 "
    "(0–20 bodů), a G3 předpovědět. G3 bereme jako spojitou proměnnou (regrese), studenty nedělíme podle známek.")

# 2 Data a otázky
s = new_slide("Data a otázky")
tile(s, 0.7, 1.45, 3.8, str(D["n_raw"]), "studentů", GREEN, 48)
tile(s, 4.7, 1.45, 3.8, str(D["n_vars"]), "proměnných (zázemí, návyky, škola)", PURPLE, 48)
tile(s, 8.7, 1.45, 3.9, "G1 · G2 · G3", "známky 0–20, cíl = G3", RED, 40)
text(s, 0.7, 3.35, 11.8, 3.3, [
    [("1  ", {"bold": True, "color": GREEN}), ("Které faktory souvisí s G3?", {})],
    [("2  ", {"bold": True, "color": GREEN}), ("Jaká je struktura dat?  ", {}),
     ("PCA · faktorová analýza · shluky · t-SNE", {"color": MUTED, "size": 18})],
    [("3  ", {"bold": True, "color": GREEN}), ("Je G3 jen průměr G1 a G2?", {})],
    [("4  ", {"bold": True, "color": GREEN}), ("Jak přesně lze G3 předpovědět?", {})],
], size=24, space=14)
footer(s, "G3 = spojitá cílová proměnná → regrese (žádné dělení studentů podle známek)")
s.notes_slide.notes_text_frame.text = (
    "Datový soubor student_performance_Final.csv: 649 studentů, 33 proměnných – binární (škola, pohlaví, "
    "internet …), ordinální (vzdělání rodičů, čas na studium, alkohol …), numerické (věk, absence) a "
    "nominální (povolání rodičů, důvod výběru školy, zákonný zástupce). Známky G1, G2 (průběžné) a G3 "
    "(finální) na škále 0–20.")

# 3 Předzpracování
s = new_slide("Předzpracování dat")
miss = D["missing"][::-1]
ch = chart(s, XL_CHART_TYPE.BAR_STACKED, 0.5, 1.35, 7.4, 5.3, [m["lab"] for m in miss],
           [("chybějící hodnota", [m["chybi"] for m in miss]), ("nevalidní hodnota", [m["nevalidni"] for m in miss])],
           [PURPLE, RED], vtitle="počet studentů", gap=50, overlap=100, font=13)
text(s, 8.3, 1.7, 4.6, 4.8, [
    [("věk 0, absence −1", {"bold": True}), (" → chybějící", {})],
    [("KNN imputace", {"bold": True}), (" (k = 5) pro PCA, FA, shluky", {})],
    [("v modelu", {"bold": True}), (" imputace jen z trénovacích dat", {})],
    [(f"{D['n_zero']}× G3 = 0", {"bold": True}), (" = nedokončený kurz", {})],
    [(f"n = {D['n_all']}", {"bold": True, "color": GREEN}), (" popis, PCA, FA, shluky", {})],
    [(f"n = {D['n']}", {"bold": True, "color": GREEN}), (" analýzy G3 (bez nul)", {})],
], size=20, bullet=True, space=14)
footer(s, "Souvisí chybění s G3? (Mann–Whitney, Holm): " + res("chybejici_hodnoty"))
notes(s, "chybejici_hodnoty")

# 4 Rozdělení známek
s = new_slide("Rozdělení známek")
gh = D["grade_hist"]
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.5, 1.3, 8.6, 5.4, [str(v) for v in range(21)],
      [(k, gh[k]) for k in ("G1", "G2", "G3")], [G_COL[k] for k in ("G1", "G2", "G3")],
      vtitle="počet studentů", ctitle="známka", gap=40, font=13)
text(s, 9.5, 1.6, 3.5, 1, [[("průměr (bez nul)", {"color": MUTED, "size": 15})]])
for i, k in enumerate(("G1", "G2", "G3")):
    tile(s, 9.5, 2.05 + i * 1.25, 3.4, nf(D["grade_mean"][k], 1), k, G_COL[k], 36, h=1.1)
text(s, 9.5, 5.85, 3.5, 0.9, ["G3 = 0 → nedokončený kurz"], size=15, color=MUTED)
footer(s, "Normalita (Shapiro–Wilk, Holm): " + res("histogramy_znamek")
       + "  →  dále hlavně neparametrické testy a Spearmanova korelace")
notes(s, "histogramy_znamek", "qq_g3", "boxplot_g1_g2_g3")

# 5 Korelace s G3
s = new_slide("Co souvisí s G3?")
ch = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.4, 1.25, 7.6, 5.6, [r["lab"] for r in rho],
           [("Spearmanův ρ s G3", [r["rho"] for r in rho])], [GRAY], legend=False, fmt="0.00",
           vtitle="Spearmanův ρ s G3", gap=30, font=10)
color_points(ch, [(GREEN if r["rho"] > 0 else PURPLE) if r["p_holm"] < 0.05 else GRAY for r in rho])
legend_text(s, 0.9, 6.55, [("kladný", GREEN), ("záporný", PURPLE), ("nevýznamný", GRAY)], 12)
tile(s, 8.4, 1.4, 4.5, f"{D['n_sig_rho']} z {len(rho)}", "proměnných významně souvisí s G3", GREEN, 40)
text(s, 8.4, 3.05, 4.5, 3.6, [[("nejsilnější vztahy", {"color": MUTED, "size": 15})]] + [
    [(f"{'+' if r['rho'] > 0 else '−'}{nf(abs(r['rho']))}  ", {"bold": True, "color": GREEN if r["rho"] > 0 else PURPLE}),
     (r["lab"], {})] for r in sig[:6]], size=19, space=8)
footer(s, f"Test Spearmanova ρ, {len(rho)} testů → Holmova korekce (α = 0,05)")
notes(s, "korelace_s_g3")

# 6 Korelační matice
s = new_slide("Korelační matice")
image(s, "korelacni_matice", 0.5, 1.2, 8.3, 5.65)
text(s, 9.1, 1.8, 3.9, 4.5, [
    [("G1 – G2 – G3", {"bold": True}), (" spolu velmi silně", {})],
    [("alkohol", {"bold": True}), (" všední dny ↔ víkend", {})],
    [("vzdělání", {"bold": True}), (" matky ↔ otce", {})],
    [("ostatní vztahy jsou slabé", {"color": MUTED})],
], size=19, bullet=True, space=14)
footer(s, "Spearmanova korelace, test významnosti s Holmovou korekcí: " + res("korelacni_matice"))
notes(s, "korelacni_matice")

# 7 Skupiny
s = new_slide("G3 podle neúspěchů a zájmu o VŠ")
image(s, "g3_failures", 0.4, 1.25, 6.2, 5.5)
image(s, "g3_higher", 6.75, 1.25, 6.2, 5.5)
footer(s, "Kruskal–Wallis (neúspěchy): " + res("g3_failures") + "   ·   Mann–Whitney (VŠ): "
       + res("g3_higher"))
notes(s, "g3_failures", "g3_higher")

# 8 Škola – Hotelling
s = new_slide("Liší se školy ve všech třech známkách?")
image(s, "hotelling_skola", 0.5, 1.25, 8.4, 5.5)
tile(s, 9.3, 2.0, 3.7, "ano", "MS má nižší G1, G2 i G3", RED, 40)
footer(s, "Hotellingův T² test (vícerozměrné srovnání dvou skupin): " + fp(D["hotelling_p"]))
notes(s, "hotelling_skola")

# 9 PCA – scree
s = new_slide("PCA – kolik komponent?")
nshow = 15
ch = chart(s, XL_CHART_TYPE.LINE_MARKERS, 0.4, 1.25, 8.2, 5.5, [str(i + 1) for i in range(nshow)],
           [("vlastní číslo", D["eig"][:nshow]), ("náhodná data (paralelní analýza)", D["pa95"][:nshow])],
           [GREEN, RED], fmt="0.0", vtitle="vlastní číslo", ctitle="komponenta", font=13)
ch.plots[0].series[1].format.line.dash_style = MSO_LINE.DASH
tile(s, 9.0, 1.4, 4.0, pct(D["var_r"][0]), "rozptylu vysvětlí PC1", GREEN, 38)
tile(s, 9.0, 2.95, 4.0, str(D["n_pa"]), "komponent nad náhodou", PURPLE, 38)
tile(s, 9.0, 4.5, 4.0, nf(D["kmo"], 2), "KMO (průměrná vhodnost)", RED, 38)
footer(s, "Bartlettův test sféricity: " + fp(D["bartlett_p"]) + "  →  proměnné jsou korelované, PCA má smysl")
notes(s, "scree_plot")

# 10 PCA biplot
s = new_slide("PCA biplot")
image(s, "pca_biplot", 0.4, 1.2, 8.9, 5.6)
text(s, 9.5, 1.8, 3.5, 4.5, [
    [("barva = G3", {"bold": True}), (" (do PCA nevstupuje)", {"color": MUTED})],
    [("× = G3 = 0", {"bold": True}), (" (kurz nedokončen)", {"color": MUTED})],
    [("PC1", {"bold": True}), (": alkohol, chození ven", {})],
    [("PC2", {"bold": True}), (": vzdělání rodičů, škola", {})],
    [("informace je rozprostřená do mnoha dimenzí", {"color": MUTED})],
], size=18, bullet=True, space=14)
footer(s, "Korelace skóre PC1/PC2 s G3 (Spearman, Holm): " + res("pca_biplot"))
notes(s, "pca_biplot")

# 11 Faktorová analýza
s = new_slide("Faktorová analýza – 4 skryté faktory")
image(s, "fa_zateze", 0.4, 1.2, 6.4, 5.6)
FA_NAMES = ["Životní styl", "Vzdělání rodičů", "Škola a bydliště", "Motivace a studijní historie"]
FA_SUB = ["alkohol, chození ven", "matka, otec", "město/vesnice, škola MS, dojíždění", "chce na VŠ, neúspěchy, věk"]
for i, (n_, s_) in enumerate(zip(FA_NAMES, FA_SUB)):
    tile(s, 7.2, 1.35 + i * 1.3, 5.8, f"F{i + 1}  {n_}", s_, [GREEN, PURPLE, RED, CYAN][i], 24, h=1.15)
footer(s, "Maximální věrohodnost, rotace varimax · korelace faktorových skóre s G3: " + res("fa_skore_g3"))
notes(s, "fa_zateze", "fa_skore_g3")

# 12 Shlukování – dendrogram + profily
s = new_slide("Shluková analýza")
image(s, "dendrogram", 0.3, 1.25, 7.3, 5.4)
image(s, "profily_shluku", 7.7, 1.2, 5.3, 5.6)
footer(s, f"k-means (k = {D['k']}) a Ward · silueta {nf(D['sil'], 2)}, permutační test p = {nf(D['p_sil'], 2)}"
       "  →  přirozené skupiny v datech nejsou, shluky slouží jako segmentace")
notes(s, "volba_k", "dendrogram", "profily_shluku")

# 13 G3 ve shlucích
s = new_slide("Liší se shluky ve známkách?")
cl_lab = [f"S{i + 1}" for i in range(D["k"])]
ch = chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.6, 1.3, 6.4, 5.4, cl_lab,
           [("průměrná G3", D["cl_g3_mean"])], [GREEN], legend=False, fmt="0.0", vtitle="průměrná G3",
           gap=70, font=14)
color_points(ch, [GREEN, PURPLE, RED])
pl = ch.plots[0]
pl.has_data_labels = True
pl.data_labels.number_format = "0.0"
pl.data_labels.number_format_is_linked = False
pl.data_labels.font.size = Pt(14)
pl.data_labels.font.bold = True
CL_TXT = ["víc alkoholu, víc mužů", "nižší vzdělání rodičů, častěji MS", "vyšší vzdělání rodičů"]
for i, (c_, t_) in enumerate(zip([GREEN, PURPLE, RED], CL_TXT)):
    tile(s, 7.5, 1.45 + i * 1.45, 5.5, f"S{i + 1}  (n = {D['cl_sizes'][i]})", t_, c_, 26, h=1.2)
text(s, 7.5, 5.85, 5.5, 0.8, ["shluky vznikly bez známek"], size=16, color=MUTED)
footer(s, "Kruskal–Wallis + post-hoc Mann–Whitney (Holm): " + res("g3_shluky"))
notes(s, "g3_shluky")

# 14 t-SNE
s = new_slide("t-SNE")
image(s, "tsne", 0.4, 1.2, 12.5, 5.55)
footer(s, f"Podobní studenti mají podobnou G3 (permutační test kNN): {fp(D['p_tsne'])}")
notes(s, "tsne")

# 15 G kontrola
s = new_slide("Je G3 jen průměr G1 a G2?")
tile(s, 0.6, 1.4, 4.6, pct(D["g_match_share"]), "studentů má G3 = round((G1+G2)/2)", RED, 40)
tile(s, 0.6, 2.95, 4.6, f"R² = {nf(g['r2'], 2)}", "G3 ~ G1 + G2", GREEN, 40)
text(s, 0.6, 4.5, 4.6, 1.0, [[("G3 = ", {}), (nf(g["b0"]), {"bold": True}), (" + ", {}),
                              (nf(g["b1"]), {"bold": True, "color": GREEN}), (" · G1 + ", {}),
                              (nf(g["b2"]), {"bold": True, "color": PURPLE}), (" · G2", {})]], size=19)
text(s, 0.6, 5.3, 4.2, 1.4, [[("Ne", {"bold": True, "color": RED}),
                              (" – ale G3 na nich silně závisí, hlavně na G2", {})]], size=19)
image(s, "g1_g2_vs_g3", 5.0, 1.25, 8.1, 5.5)
footer(s, f"F-test omezení G3 = (G1 + G2)/2: F = {nf(g['F_restr'], 1)}, {fp(g['p_restr'])}"
       f"  ·  G3 je v průměru o {nf(D['g_diff_mean'])} bodu vyšší než průměr G1 a G2")
notes(s, "g1_g2_vs_g3", "rozdil_g3_prumer", "rezidua_g1g2",
      extra=f"Pravidlo G3 = round((G1+G2)/2) platí u {D['g_match_n']} z {D['n']} studentů. "
            f"OLS G3 ~ G1 + G2: R² = {nf(g['r2'], 3)}, b0 = {nf(g['b0'], 3)}, b1 = {nf(g['b1'], 3)}, "
            f"b2 = {nf(g['b2'], 3)}. Nuly v G3 ({D['n_zero']}, z toho {D['n_zero_ms']} na MS) jsou nedokončený "
            "kurz, z analýz, kde je G3 cílová proměnná, je vyřazujeme (jinde zůstávají).")

# 15b Studenti s G3 = 0
s = new_slide("Studenti s G3 = 0")
zpf = D["zero_profile"][::-1]
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.4, 1.3, 8.0, 5.4, [z["lab"] for z in zpf],
      [(f"ostatní (n = {D['n']})", [100 * z["s1"] for z in zpf]),
       (f"G3 = 0 (n = {D['n_zero']})", [100 * z["s0"] for z in zpf])],
      [CYAN, RED], fmt="0", vtitle="podíl studentů (%)", gap=50, font=13)
tile(s, 8.8, 1.4, 4.3, f"{D['n_zero']} studentů", "nedokončilo kurz (G3 = 0)", RED, 34, h=1.2)
tile(s, 8.8, 2.75, 4.3, f"G1 = {D['zero_g1'][0]}–{D['zero_g1'][1]}", "na začátku roku nebyli na nule", PURPLE, 34, h=1.2)
tile(s, 8.8, 4.1, 4.3, f"≈ {nf(D['sens']['nog']['pred0'], 1)} b.", "jim předpoví model bez G1/G2", GREEN, 34, h=1.2)
text(s, 8.8, 5.5, 4.3, 1.2, ["nula = jiný jev než výše známky → analyzujeme zvlášť"], size=15, color=MUTED)
footer(s, "Fisherův exaktní test (malá skupina), Holmova korekce: " + res("profil_nul"))
notes(s, "profil_nul")

# 15c Analýza citlivosti
s = new_slide("Mění nuly výsledky?")
se = D["sens"]
srows = [("proměnných významně souvisejících s G3", str(se["n_sig"][0]), str(se["n_sig"][1]))]
srows += [(f"ρ s G3: {r['lab']}", nf(r["a"]), nf(r["b"])) for r in se["rho"][:4]]
srows += [("R² modelu G3 ~ G1 + G2", nf(se["r2_g"][0]), nf(se["r2_g"][1])),
          (f"R² modelu bez G1/G2 ({se['nog']['model']})", nf(se["nog"]["r2"][0]), nf(se["nog"]["r2"][1])),
          ("RMSE modelu bez G1/G2 (body)", nf(se["nog"]["rmse"][0]), nf(se["nog"]["rmse"][1]))]
tbl = s.shapes.add_table(len(srows) + 1, 3, Inches(0.8), Inches(1.4), Inches(8.4), Inches(4.6)).table
for j, w_ in enumerate([4.5, 2.1, 2.1]):
    tbl.columns[j].width = Inches(w_)
hdr = ["", f"bez nul (n = {D['n']})", f"s nulami (n = {D['n_all']})"]
for i in range(len(srows) + 1):
    for j in range(3):
        c = tbl.cell(i, j)
        c.text = hdr[j] if i == 0 else srows[i - 1][j]
        par = c.text_frame.paragraphs[0]
        par.alignment = PP_ALIGN.LEFT if j == 0 else PP_ALIGN.RIGHT
        for r in par.runs:
            r.font.size = Pt(16)
            r.font.bold = i == 0
            r.font.color.rgb = rgb("FFFFFF" if i == 0 else TEXT)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb("3B1F6E" if i == 0 else ("F3EFF9" if i % 2 else "FFFFFF"))
tile(s, 9.6, 1.5, 3.5, "závěry stejné" if se["ok"] else "část se mění",
     "znaménka i pořadí faktorů", GREEN if se["ok"] else RED, 28, h=1.2)
tile(s, 9.6, 3.0, 3.5, f"RMSE {nf(se['nog']['rmse_zero'], 1)}", "chyba jen u studentů s nulou", RED, 28, h=1.2)
text(s, 9.6, 4.5, 3.5, 2, ["nuly by jen zhoršily model – z popisných proměnných je nepoznáme"],
     size=15, color=MUTED)
footer(s, "Stejné testy a stejná křížová validace (5 × 5), jednou bez studentů s G3 = 0 a jednou s nimi")
s.notes_slide.notes_text_frame.text = (
    "Analýza citlivosti: hlavní výpočty jsme zopakovali se všemi studenty včetně G3 = 0 (nula jako známka 0). "
    f"Korelace s G3 se mění jen málo. Model bez G1/G2 předpovídá studentům s G3 = 0 v průměru "
    f"{nf(se['nog']['pred0'], 1)} bodu, takže jejich nulu nepozná; chyba u nich je {nf(se['nog']['rmse_zero'], 1)} bodu, "
    f"u ostatních {nf(se['nog']['rmse_pos'], 1)}. Proto nuly analyzujeme zvlášť, ne jako nejnižší známku.")

# 16 Srovnání modelů
s = new_slide("Predikce G3 – srovnání modelů")
mn_show = MNAMES
chart(s, XL_CHART_TYPE.COLUMN_CLUSTERED, 0.4, 1.25, 8.4, 5.5, mn_show,
      [(v, [max(models[(v, m)]["cv_r2"], 0) for m in mn_show]) for v in VAR_COL], list(VAR_COL.values()),
      fmt="0.00", vtitle="R² (křížová validace 5 × 5)", gap=60, font=13)
tile(s, 9.2, 1.5, 3.9, f"R² ≈ {nf(mw['cv_r2'], 2)}", "s G1 a G2", GREEN, 40)
tile(s, 9.2, 3.05, 3.9, f"R² ≈ {nf(mn['cv_r2'], 2)}", "bez G1 a G2", PURPLE, 40)
text(s, 9.2, 4.7, 3.9, 1.8, [f"{pct(D['share_g'], 0)} důležitosti připadá na G1 a G2 → model hlavně „opisuje“ G2"],
     size=16, color=MUTED)
footer(s, "Lineární regrese, Ridge, Lasso, Random Forest · 80/20 train/test · porovnání: korigovaný t-test (Nadeau–Bengio): "
       + res("srovnani_modelu"))
notes(s, "srovnani_modelu")

# 17 Tabulka výsledků
s = new_slide("Chyba predikce na testovací množině")
rows = [(m, v) for v in VAR_COL for m in MNAMES]
tbl = s.shapes.add_table(len(rows) + 1, 5, Inches(0.8), Inches(1.4), Inches(11.7), Inches(5.0)).table
hdr = ["varianta", "model", "RMSE", "MAE", "R²"]
widths = [2.6, 3.7, 1.8, 1.8, 1.8]
for j, (h_, w_) in enumerate(zip(hdr, widths)):
    tbl.columns[j].width = Inches(w_)
for i in range(len(rows) + 1):
    for j in range(5):
        c = tbl.cell(i, j)
        if i == 0:
            val = hdr[j]
        else:
            m, v = rows[i - 1]
            r_ = models[(v, m)]
            val = [v, m, nf(r_["test_rmse"]), nf(r_["test_mae"]), nf(r_["test_r2"])][j]
        c.text = val
        par = c.text_frame.paragraphs[0]
        par.alignment = PP_ALIGN.LEFT if j < 2 else PP_ALIGN.RIGHT
        best_row = i > 0 and rows[i - 1][0] == D["best"][rows[i - 1][1]]
        for r in par.runs:
            r.font.size = Pt(16)
            r.font.bold = i == 0 or best_row
            r.font.color.rgb = rgb("FFFFFF" if i == 0 else TEXT)
        c.fill.solid()
        c.fill.fore_color.rgb = rgb("3B1F6E" if i == 0 else ("EEF6EE" if rows[i - 1][1] == "s G1 a G2" else "F3EFF9"))
        c.margin_top = c.margin_bottom = Inches(0.04)
footer(s, f"Tučně = nejlepší model podle křížové validace · RMSE a MAE v bodech (škála 0–20) · test n = {math.ceil(0.2 * D['n'])}")
notes(s, extra="RMSE = odmocnina střední kvadratické chyby, MAE = střední absolutní chyba, R² = podíl "
               "vysvětleného rozptylu. Předzpracování (standardizace, KNN imputace, one-hot) je v pipeline, "
               "učí se jen na trénovacích datech. Model vybíráme podle opakované křížové validace, testovací "
               "množinu použijeme jen jednou.")

# 18 Skutečná vs. predikovaná
s = new_slide("Skutečná vs. predikovaná G3")
image(s, "skutecna_vs_predikovana", 0.4, 1.2, 12.5, 5.55)
footer(s, "Testovací množina · barva = počet studentů v buňce · čára = dokonalá predikce")
notes(s, "skutecna_vs_predikovana")

# 19 Co ovlivňuje G3
s = new_slide("Co nejvíc ovlivňuje G3 (bez G1 a G2)?")
imp = D["imp"]["bez G1 a G2"][:8][::-1]
text(s, 0.5, 1.2, 6, 0.4, [[("Random Forest – permutační důležitost", {"bold": True})]], size=16)
chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 0.4, 1.6, 6.1, 5.1, [r["lab"] for r in imp],
      [("nárůst RMSE", [r["mean"] for r in imp])], [CYAN], legend=False, fmt="0.00",
      vtitle="nárůst RMSE po promíchání", gap=45, font=12)
co = D["ols_coef"][:10][::-1]
text(s, 6.9, 1.2, 6, 0.4, [[("Lineární regrese – standardizované koeficienty", {"bold": True})]], size=16)
ch = chart(s, XL_CHART_TYPE.BAR_CLUSTERED, 6.8, 1.6, 6.2, 4.85, [r["lab"] for r in co],
           [("koeficient", [r["b"] for r in co])], [GREEN], legend=False, fmt="0.00",
           vtitle="změna G3 při +1 sd", gap=45, font=12)
color_points(ch, [GREEN if r["b"] > 0 else PURPLE for r in co])
legend_text(s, 7.3, 6.42, [("zvyšuje G3", GREEN), ("snižuje G3", PURPLE)], 12)
sig_o = [r["lab"] for r in D["ols_coef"] if r["p_holm"] < 0.05]
footer(s, "Významné v regresi po Holmově korekci: " + ", ".join(sig_o))
notes(s, "dulezitost_promennych", "ols_koeficienty")

# 20 Závěry
s = new_slide("Závěry")
text(s, 0.8, 1.45, 11.8, 5.3, [
    [("Faktory: ", {"bold": True, "color": GREEN}),
     ("neúspěchy, zájem o VŠ, čas na studium, vzdělání rodičů, škola", {})],
    [("Struktura: ", {"bold": True, "color": PURPLE}),
     ("4 faktory (styl, rodiče, škola, motivace), žádné přirozené shluky", {})],
    [("G1/G2/G3: ", {"bold": True, "color": RED}),
     (f"G3 není průměr, ale silně závisí na G2 (R² = {nf(g['r2'], 2)})", {})],
    [("Predikce: ", {"bold": True, "color": CYAN}),
     (f"s G1/G2 chyba ≈ {nf(mw['test_mae'], 1)} bodu, bez nich ≈ {nf(mn['test_mae'], 1)} bodu "
      f"(R² ≈ {nf(mn['cv_r2'], 2)})", {})],
    [("G3 = 0: ", {"bold": True, "color": PINK}),
     (f"{D['n_zero']} nedokončených kurzů – hlavně MS, analyzováno zvlášť", {})],
    [("Pozor: ", {"bold": True, "color": BROWN}), ("souvislosti, ne příčiny (observační data)", {})],
], size=23, space=16)
s.notes_slide.notes_text_frame.text = (
    "Shrnutí: Bez předchozích známek lze z popisných proměnných odhadnout spíš trend než konkrétní známku. "
    "Pro včasné odhalení ohrožených studentů jsou užitečné hlavně dřívější neúspěchy, škola, motivace ke "
    "studiu na VŠ a studijní návyky. Omezení: observační data, subjektivní dotazníkové škály, 34 % "
    "chybějících absencí, nevyvážené binární proměnné.")

# 21 Poděkování
s = prs.slides.add_slide(L_TITLE)
s.shapes.title.text = "Děkuji za pozornost"
for r in s.shapes.title.text_frame.paragraphs[0].runs:
    r.font.bold = True
s.placeholders[1].text = "Otázky?"

if not SPEAKER_NOTES:                            # poznámky řečníka odstranit
    from pptx.opc.constants import RELATIONSHIP_TYPE as RT
    for sl in prs.slides:
        for rId, rel in list(sl.part.rels.items()):
            if rel.reltype == RT.NOTES_SLIDE:
                sl.part.drop_rel(rId)
prs.save(OUT)
print(f"Uloženo: {OUT}  ({len(prs.slides)} snímků)")
