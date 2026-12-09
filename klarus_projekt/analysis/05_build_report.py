# -*- coding: utf-8 -*-
"""
Build report.html from the figures in plots/ and the numeric summaries written
by the analysis scripts.  Images are referenced relative to the project root,
so open report.html from the project folder.
"""

from __future__ import annotations

import json
import sys
from datetime import date

from vmm import OUT_DIR, ROOT

sys.stdout.reconfigure(encoding="utf-8")

s1 = json.loads((OUT_DIR / "results_step1.json").read_text(encoding="utf-8"))
s2 = json.loads((OUT_DIR / "results_step2.json").read_text(encoding="utf-8"))
s3 = json.loads((OUT_DIR / "results_step3.json").read_text(encoding="utf-8"))

N = s1["n"]
PASS_PCT = s1["class_balance"]["pass_pct"]
MEAN_G3 = s1["grades"]["mean"]["G3"]
MED_G3 = int(s1["grades"]["median"]["G3"])
TOP = {r["feature"]: r["rho"] for r in s2["associations"]}
GAPS = {r["feature"]: r for r in s2["binary_gaps"]}
EPS_A = s2["eps_academic"]
EPS_L = s2["eps_lifestyle"]
CL = s3["clusters"]
EFA = s3["efa"]
PCA = s3["pca"]
FAMD = s3["famd"]


# ═══════════════════════════════════════════════════════════════════════════
# helpers
# ═══════════════════════════════════════════════════════════════════════════
def fig(num, filename, title, what, how, why, script, alt=None):
    alt = alt or title
    return f"""
    <figure class="fig-card" id="fig{num:02d}">
      <div class="fig-head">
        <span class="fig-num">Fig {num:02d}</span>
        <div class="fig-titles">
          <h3>{title}</h3>
          <span class="script">rendered by <code>{script}</code></span>
        </div>
      </div>
      <a class="fig-link" href="plots/{filename}" target="_blank" rel="noopener">
        <img src="plots/{filename}" alt="{alt}" loading="lazy">
      </a>
      <figcaption>
        <p class="what"><strong>What it shows.</strong> {what}</p>
        <div class="read-grid">
          <div><h4>How to read it</h4><p>{how}</p></div>
          <div><h4>Why it matters</h4><p>{why}</p></div>
        </div>
      </figcaption>
    </figure>
    """


def stat(value, label, note, color):
    return f"""
      <div class="stat" style="--accent:{color}">
        <div class="stat-value">{value}</div>
        <div class="stat-label">{label}</div>
        <div class="stat-note">{note}</div>
      </div>"""


CSS = """
:root{
  --ink:#0B0B0F; --ink2:#3F3F46; --muted:#71717A;
  --line:#E4E4E7; --bg:#F5F5F7; --card:#FFFFFF;
  --blue:#2563EB; --orange:#F97316; --green:#10B981;
  --pink:#DB2777; --violet:#7C3AED; --red:#D03B3B;
  --pass:#0CA30C; --amber:#CA8A04;
}
*{box-sizing:border-box}
html{scroll-behavior:smooth}
body{
  margin:0; background:var(--bg); color:var(--ink);
  font-family:system-ui,-apple-system,"Segoe UI",Roboto,sans-serif;
  font-size:16px; line-height:1.65;
}
a{color:var(--blue); text-decoration:none}
a:hover{text-decoration:underline}
code{font-family:ui-monospace,SFMono-Regular,Consolas,monospace; font-size:.88em;
     background:#F4F4F5; padding:.12em .35em; border-radius:4px; color:var(--ink2)}
.wrap{max-width:1180px; margin:0 auto; padding:0 26px 80px}
header.hero{
  background:#0B0B0F; color:#fff; padding:56px 0 44px; margin-bottom:34px;
  border-bottom:6px solid; border-image:linear-gradient(90deg,var(--blue),var(--violet),var(--pink),var(--orange)) 1;
}
header.hero .wrap{padding-bottom:0}
.eyebrow{font-size:12px; letter-spacing:.16em; text-transform:uppercase;
         color:#A1A1AA; font-weight:700; margin-bottom:12px}
h1{font-size:clamp(34px,4.5vw,54px); line-height:1.05; margin:0 0 16px;
   letter-spacing:-.025em; font-weight:800}
.hero p.lead{font-size:19px; color:#D4D4D8; max-width:850px; margin:0 0 20px}
.hero .meta{display:flex; flex-wrap:wrap; gap:10px; margin-top:22px}
.chip{background:rgba(255,255,255,.09); border:1px solid rgba(255,255,255,.16);
      padding:6px 12px; border-radius:999px; font-size:13px; color:#E4E4E7}
nav.toc{position:sticky; top:0; z-index:50; background:rgba(255,255,255,.92);
        backdrop-filter:blur(10px); border-bottom:1px solid var(--line);
        padding:10px 0; margin-bottom:30px}
nav.toc .wrap{display:flex; flex-wrap:wrap; gap:8px; padding-bottom:0}
nav.toc a{font-size:13px; font-weight:650; color:var(--ink2); padding:6px 11px;
          border-radius:999px; border:1px solid var(--line); background:#fff}
nav.toc a:hover{background:#EFF6FF; border-color:#BFDBFE; color:var(--blue); text-decoration:none}
section{margin:54px 0}
.sec-head{display:flex; align-items:baseline; gap:14px; margin-bottom:8px}
.sec-num{font-size:13px; font-weight:800; letter-spacing:.08em; color:var(--blue);
         background:#EFF6FF; border:1px solid #BFDBFE; padding:4px 10px; border-radius:999px}
h2{font-size:clamp(26px,3vw,36px); letter-spacing:-.02em; margin:0; font-weight:800}
.sec-intro{color:var(--ink2); max-width:920px; margin:10px 0 26px; font-size:17px}
h3{font-size:20px; letter-spacing:-.01em; margin:0; font-weight:750}
h4{font-size:12px; text-transform:uppercase; letter-spacing:.08em; color:var(--muted);
   margin:0 0 6px; font-weight:800}
.stats{display:grid; grid-template-columns:repeat(3,1fr); gap:16px; margin:28px 0}
.stat{background:var(--card); border:1px solid var(--line); border-radius:14px;
      padding:20px 20px 18px; border-top:4px solid var(--accent);
      box-shadow:0 1px 2px rgba(0,0,0,.04)}
.stat-value{font-size:38px; font-weight:850; letter-spacing:-.03em; line-height:1; color:var(--ink)}
.stat-label{font-size:14px; font-weight:750; margin-top:8px}
.stat-note{font-size:13px; color:var(--muted); margin-top:3px}
.callout{background:#fff; border:1px solid var(--line); border-left:5px solid var(--blue);
         border-radius:12px; padding:18px 22px; margin:24px 0}
.callout.warn{border-left-color:var(--orange)}
.callout.good{border-left-color:var(--pass)}
.callout h3{font-size:17px; margin-bottom:8px}
.callout p{margin:0; color:var(--ink2)}
ul.clean{margin:8px 0 0; padding-left:20px}
ul.clean li{margin:6px 0}
.fig-card{background:var(--card); border:1px solid var(--line); border-radius:16px;
          padding:22px 22px 20px; margin:30px 0; box-shadow:0 1px 3px rgba(0,0,0,.045)}
.fig-head{display:flex; gap:14px; align-items:flex-start; margin-bottom:14px}
.fig-num{flex:none; font-size:12px; font-weight:850; letter-spacing:.06em;
         color:#fff; background:var(--ink); padding:5px 9px; border-radius:7px; margin-top:2px}
.fig-titles{display:flex; flex-direction:column; gap:2px}
.script{font-size:12px; color:var(--muted)}
.fig-link{display:block; border-radius:10px; overflow:hidden; border:1px solid var(--line);
          background:#fff}
.fig-link img{display:block; width:100%; height:auto}
figcaption{margin-top:16px}
.what{font-size:16px; color:var(--ink2); margin:0 0 14px}
.read-grid{display:grid; grid-template-columns:1fr 1fr; gap:18px;
           border-top:1px solid var(--line); padding-top:14px}
.read-grid p{margin:0; font-size:14.5px; color:var(--ink2)}
table{width:100%; border-collapse:collapse; background:#fff; border:1px solid var(--line);
      border-radius:12px; overflow:hidden; font-size:14.5px; margin:18px 0}
th{background:#FAFAFA; text-align:left; font-size:12px; letter-spacing:.06em;
   text-transform:uppercase; color:var(--muted); padding:11px 13px; border-bottom:1px solid var(--line)}
td{padding:11px 13px; border-bottom:1px solid #F0F0F2; color:var(--ink2); vertical-align:top}
tr:last-child td{border-bottom:none}
td strong{color:var(--ink)}
.num{font-variant-numeric:tabular-nums; white-space:nowrap}
.pill{display:inline-block; font-size:12px; font-weight:750; padding:2px 8px;
      border-radius:999px; background:#F4F4F5; color:var(--ink2)}
.pill.good{background:#DCFCE7; color:#166534}
.pill.warn{background:#FFEDD5; color:#9A3412}
.pill.bad{background:#FEE2E2; color:#991B1B}
.two-col{display:grid; grid-template-columns:1fr 1fr; gap:20px}
.note{font-size:13.5px; color:var(--muted)}
footer{border-top:1px solid var(--line); margin-top:70px; padding-top:24px;
       color:var(--muted); font-size:13.5px}
@media(max-width:900px){
  .stats{grid-template-columns:1fr 1fr}
  .read-grid,.two-col{grid-template-columns:1fr}
}
@media(max-width:560px){
  .stats{grid-template-columns:1fr}
  .wrap{padding:0 16px 60px}
  .fig-card{padding:15px}
}
@media print{
  nav.toc{display:none}
  body{background:#fff; font-size:12px}
  .fig-card{break-inside:avoid; box-shadow:none}
  table{break-inside:avoid}
  header.hero{background:#0B0B0F !important; -webkit-print-color-adjust:exact}
}
"""


# ═══════════════════════════════════════════════════════════════════════════
# figure cards
# ═══════════════════════════════════════════════════════════════════════════
FIG = []

FIG.append(fig(
    1, "fig01_grades_distribution.png",
    "Grade distributions: G1, G2 and G3",
    f"Kernel-density curves and histograms for the three period grades. "
    f"G3 (the target) has mean {MEAN_G3}, median {MED_G3}, skew "
    f"{s1['grades']['skew']['G3']:+.2f}; the dashed red line is the assumed pass mark of 10.",
    "Each curve is a smoothed distribution of grades; the dotted vertical lines are means. "
    "A left-skewed curve (negative skew) has a long tail of low grades and most mass above the middle.",
    "The target is not symmetric. A model that predicts the mean will look good on most students but "
    "will miss the low tail — exactly the students an intervention would target. Accuracy is also "
    "misleading because 84.6% already pass.",
    "analysis/01_univariate.py",
    "Overlaid distributions of grades G1, G2 and G3 with the pass mark"))

FIG.append(fig(
    2, "fig02_class_balance.png",
    "Class balance and grade-band composition",
    f"Left: students in each grade band. Right: the pass/fail split "
    f"({s1['class_balance']['n_pass']} pass, {s1['class_balance']['n_fail']} fail).",
    "The bands are ordered from Fail to Excellent. The donut shows the binary target that a "
    "classifier would use; the centre number is the share passing.",
    "84.6% pass, so a trivial 'everyone passes' classifier scores 84.6% accuracy. Use balanced "
    "accuracy, F1 or recall for the fail class instead. Only 12.6% reach the top band, so the "
    "grade target is also top-heavy.",
    "analysis/01_univariate.py",
    "Grade-band bar chart and pass/fail donut"))

FIG.append(fig(
    3, "fig03_binary_balance.png",
    "Balance of all 13 binary features",
    "Each bar is split into the two levels of one flag; the labels show the share in each level.",
    "Long blue segments mean the flag is mostly 0; long orange segments mean mostly 1. "
    "The dashed line at 50% is the balanced case.",
    "Several flags are rare: paid support 6%, school support 10.5%; two are near-universal: "
    "higher-ed aspiration 89%, parents together 88%. Rare categories produce unstable pass rates "
    "and wide confidence intervals (see Fig 12), so any model needs class-imbalance care.",
    "analysis/01_univariate.py",
    "100% stacked bars for all binary features"))

FIG.append(fig(
    4, "fig04_ordinal_landscape.png",
    "Where the cohort's mass sits: 11 ordinal features + age",
    "A 12-panel overview of the ordinal scales and age. Bars show the share of students at each "
    "level; the number above each bar is the raw count.",
    "Read each panel on its own scale. Light-to-dark blue encodes the order of the scale, not "
    "good/bad. The median (or mean, for age) is printed in each panel.",
    "Most variables are concentrated at one end: 85% have no past failures, 56% travel under "
    "15 minutes, 47% study 2–5 hours, and alcohol use is overwhelmingly 'very low'. Low variance "
    "limits how much these variables can explain — and is why several effects later look small.",
    "analysis/01_univariate.py",
    "Grid of distributions for ordinal features and age"))

FIG.append(fig(
    5, "fig05_heavy_tails.png",
    "The two heavy-tailed count variables",
    "Left: absences. Right: past failures. Both are count variables with strong right skew.",
    "The orange bar is the zero-absence spike. The dashed and dotted lines mark the median and "
    "mean; when the mean is far to the right of the median, the tail is pulling it.",
    f"Absences: {s1['absences']['zero_pct']:.0f}% are zero, median {s1['absences']['median']:.0f}, "
    f"mean {s1['absences']['mean']:.1f}, max {s1['absences']['max']}. Failures: 84.6% are zero, "
    f"skew {s1['failures']['skew']:+.2f}. Pearson correlations and t-tests are sensitive to these "
    "tails; Spearman, Mann–Whitney and binned summaries are safer.",
    "analysis/01_univariate.py",
    "Absences histogram and failures bar chart"))

FIG.append(fig(
    6, "fig06_correlation_heatmap.png",
    "Pearson correlation matrix (clustered)",
    "All 29 numeric variables, ordered so related features sit next to each other. Blue is negative, "
    "red is positive; the G3 row and column are outlined.",
    "Colour and the printed number both give r. Blocks along the diagonal are groups of variables "
    "that move together. The highlighted bottom row is the target.",
    f"The grade block is extremely tight (G1–G2 r = {s2['pearson_g3']['G1']:.2f} with G3 for G1; "
    f"G2–G3 = {s2['pearson_g3']['G2']:.2f}), so G1/G2 cannot be used as predictors if the goal is "
    "early prediction. Parental education (Medu–Fedu = 0.65) and alcohol (Dalc–Walc = 0.62) form "
    "the other clear blocks — the seeds of the latent factors in Step 3.",
    "analysis/02_bivariate.py",
    "Clustered Pearson correlation heatmap"))

FIG.append(fig(
    7, "fig07_g3_association_ranking.png",
    "Ranked association with the final grade",
    f"Spearman ρ between G3 and every background variable, sorted. G1 and G2 are deliberately "
    f"excluded to avoid grade leakage.",
    "Bars to the right are positive associations, to the left negative. Stars mark p-values "
    "(*** p < .001, ** p < .01, * p < .05, ns = not significant). Dashed lines mark the |ρ| needed "
    "for p < .05 at this sample size.",
    f"Past failures ({TOP['failures']:+.2f}) is the strongest background signal, followed by "
    f"higher-ed aspiration ({TOP['higher']:+.2f}), school ({TOP['school']:+.2f}), mother's education "
    f"({TOP['Medu']:+.2f}) and study time ({TOP['studytime']:+.2f}). Absences are weak "
    f"({TOP['absences']:+.2f}) across the whole range. All effects are moderate: no single "
    "background variable determines the grade.",
    "analysis/02_bivariate.py",
    "Horizontal bar chart of rank correlations with G3"))

FIG.append(fig(
    8, "fig08_grade_progression.png",
    "Grade progression: G1 and G2 against G3",
    f"Hexbin scatter (darker = more students) with a linear fit. G1 → G3: r = "
    f"{s2['pearson_g3']['G1']:.3f}; G2 → G3: r = {s2['pearson_g3']['G2']:.3f}.",
    "The dashed diagonal is y = x (no change). Points above it improved in the final period. The "
    "orange line is the least-squares fit; r² is the share of G3 variance explained.",
    f"G2 alone explains {s2['pearson_g3']['G2'] ** 2 * 100:.0f}% of G3 variance and G1 explains "
    f"{s2['pearson_g3']['G1'] ** 2 * 100:.0f}%. The final grade is largely a continuation of earlier "
    "marks. Any honest model of G3 without G1/G2 has a much lower ceiling — and any early-warning "
    "system should focus on the first period.",
    "analysis/02_bivariate.py",
    "Hexbin plots of G1 and G2 versus G3"))

FIG.append(fig(
    9, "fig09_academic_drivers.png",
    "Three academic drivers: failures, study time, aspiration",
    "Violins of G3 for each level, with individual students as dots and medians printed inside. "
    f"Effect sizes: failures ε² = {EPS_A['failures']:.3f}, study time ε² = {EPS_A['studytime']:.3f}, "
    f"aspiration ε² = {EPS_A['higher']:.3f}.",
    "Violin width shows where students concentrate. The horizontal red dotted line is the pass mark. "
    "ε² is the share of grade-rank variance explained by the grouping: ~.01 small, ~.06 medium, "
    "≥.14 large.",
    "The median falls from 12 (no failures) to 8.5 (three failures). Study time helps but modestly. "
    "Higher-ed aspiration has a large grade gap, but it is likely partly a consequence of prior "
    "achievement rather than a pure cause — treat it as a marker, not a lever.",
    "analysis/02_bivariate.py",
    "Violin plots of G3 by failures, study time and aspiration"))

FIG.append(fig(
    10, "fig10_parental_education.png",
    "Parental education and the final grade",
    "G3 by mother's and father's education. Effect sizes: Medu ε² = .083, Fedu ε² = .051.",
    "Each violin is one education level; the printed median is the middle student. The pass mark "
    "is the dotted line.",
    f"Mother's education is the stronger of the two (ρ = {s2['parental_rho']['Medu']:.2f} vs "
    f"{s2['parental_rho']['Fedu']:.2f}). The medians rise from about 11 to 13 across the scale, but "
    "the distributions overlap heavily: parental education shifts the odds, it does not sort "
    "students into pass and fail. Medu and Fedu are also correlated (r = .65), so their separate "
    "effects should not be over-interpreted.",
    "analysis/02_bivariate.py",
    "Violin plots of G3 by parental education"))

FIG.append(fig(
    11, "fig11_lifestyle_risk.png",
    "Absence and lifestyle effects",
    f"G3 by absence band, going out, workday alcohol and weekend alcohol. Effect sizes: "
    f"absences ε² = {EPS_L['absences_band']:.3f}, going out ε² = {EPS_L['goout']:.3f}, "
    f"workday alcohol ε² = {EPS_L['Dalc']:.3f}, weekend alcohol ε² = {EPS_L['Walc']:.3f}.",
    "The first panel bins absences into interpretable bands; the other three use the 1–5 scale. "
    "Wider violins mean more students at that grade; printed numbers are medians.",
    f"Across the full range absences barely correlate with G3 (ρ = {TOP['absences']:+.2f}) and the "
    f"band test is borderline (p = .053), yet the 11+ band averages "
    f"{s2['absence_band_means']['11+']:.2f} vs {s2['absence_band_means']['0']:.2f} for zero absences. "
    "Heavy absence is a risk flag, not a linear predictor. Alcohol effects are statistically "
    "significant but small; weekend alcohol is the strongest of the lifestyle variables.",
    "analysis/02_bivariate.py",
    "Four violin panels for absences, going out and alcohol"))

FIG.append(fig(
    12, "fig12_binary_passrate_gaps.png",
    "Pass-rate gaps for every binary flag",
    f"Dumbbell chart: blue is category 0, orange is category 1, the grey bar is the gap, and "
    f"whiskers are Wilson 95% confidence intervals. Overall pass rate = {PASS_PCT:.1f}%.",
    "A long bar means the two groups pass at very different rates. If a confidence interval crosses "
    "the dashed overall line, that group is not clearly different from the cohort.",
    f"Higher-ed aspiration is the largest gap: {GAPS['higher']['p0']:.0f}% → "
    f"{GAPS['higher']['p1']:.0f}% (+{GAPS['higher']['gap']:.0f} pp). School is second: GP "
    f"{GAPS['school']['p0']:.0f}% vs MS {GAPS['school']['p1']:.0f}% "
    f"({GAPS['school']['gap']:+.0f} pp). Urban address and internet access add about +10 pp each. "
    "Everything else is within noise or based on a small group (paid classes: n = 39).",
    "analysis/02_bivariate.py",
    "Dumbbell chart of pass rates by binary feature"))

FIG.append(fig(
    13, "fig13_grade_trajectory.png",
    "Grade trajectories G1 → G2 → G3 by group",
    "Median grade at each period for groups defined by failures, study time, parental education and "
    "aspiration.",
    "Each line is one group; the slope shows whether the gap widens or narrows over the year. "
    "The dotted line is the pass mark. Note that the y-axis starts at 5, so vertical differences "
    "look larger than they are.",
    "Gaps are already present in G1 and mostly persist to G3. Students with three failures start "
    "around 8 and end around 8.5; students with none start and end around 12. The final period "
    "amplifies existing differences rather than creating them — supporting early intervention.",
    "analysis/02_bivariate.py",
    "Line chart of median grades across periods by group"))

FIG.append(fig(
    14, "fig14_scree_plot.png",
    "PCA scree and parallel analysis",
    f"Left: variance explained by each principal component (blue = retained). Right: cumulative "
    f"variance. Parallel analysis retains {PCA['n_parallel']} components, explaining "
    f"{PCA['variance_at_n']:.1f}%.",
    "The dashed line is the variance expected from random data of the same shape (95th percentile). "
    "Retain components whose bar clears that line. Kaiser's rule (eigenvalue > 1) would retain "
    f"{PCA['n_kaiser']} — parallel analysis is stricter.",
    "The first two components explain only 19.7%, and eight are needed to reach 50%. This is a "
    "broad, diffuse structure typical of survey data with many weakly related items. There is no "
    "single 'student quality' dimension; factor scores should be treated as summaries, not "
    "measurements.",
    "analysis/03_multivariate.py",
    "Scree plot with parallel analysis and cumulative variance"))

FIG.append(fig(
    15, "fig15_pca_biplot.png",
    "PCA biplot: the two latent axes",
    f"Left: students coloured by pass/fail with 95% covariance ellipses and four axis-defining "
    f"arrows. Right: the same scores coloured by G3. PC1 = {PCA['table'][0]['variance_pct']:.1f}% "
    f"of variance; PC2 = {PCA['table'][1]['variance_pct']:.1f}%.",
    "Points near an arrow's direction score high on that variable. PC1 runs from low parental "
    "education and MS school (left) to high education, higher-ed aspiration and GP school (right). "
    "PC2 runs from low alcohol (bottom) to high weekend/workday alcohol (top).",
    f"PC1 correlates with G3 at r = {PCA['r_pc1_g3']:+.2f}; PC2 barely correlates "
    f"({PCA['r_pc2_g3']:+.2f}). The SES/engagement axis carries the academic signal. The pass and "
    "fail ellipses overlap heavily: background characteristics shift the odds but do not separate "
    "the outcomes cleanly.",
    "analysis/03_multivariate.py",
    "PCA biplot coloured by outcome and by G3"))

FIG.append(fig(
    16, "fig16_factor_loadings.png",
    "EFA varimax loadings: four interpretable factors",
    f"Loadings of the 26 descriptive features on four rotated factors. KMO = {EFA['kmo']:.2f}; "
    f"the factors explain {EFA['total_variance_pct']:.1f}% of total variance.",
    "Rows are grouped by their dominant factor; the printed value is the loading. Loadings above "
    "about |.4| define the factor; values near zero mean the feature is unrelated to that factor.",
    "F1 = risk behaviour (weekend alcohol .87, workday alcohol .69); F2 = socioeconomic advantage "
    "(mother's education .84, father's education .76); F3 = rural/MS school context (address −.62, "
    "school .52, travel time .42); F4 = academic risk history (failures .51, age .48, aspiration "
    "−.47). These are the four themes the questionnaire was implicitly measuring.",
    "analysis/03_multivariate.py",
    "Heatmap of EFA varimax loadings"))

FIG.append(fig(
    17, "fig17_factor_scores_by_grade.png",
    "Factor scores across final-grade bands",
    "Mean factor score (±95% CI) for each grade band, with individual students faintly behind.",
    "A rising line means the factor is higher in better-performing bands. ε² summarises how much "
    "of the rank variance between bands the factor explains.",
    f"The strongest gradients are F4 academic risk history (ε² = {EFA['epsilon_by_band']['F4 · Academic risk history']:.3f}) "
    f"and F2 socioeconomic advantage (ε² = {EFA['epsilon_by_band']['F2 · Socioeconomic advantage']:.3f}). "
    f"F1 risk behaviour is weakest at band level (ε² = {EFA['epsilon_by_band']['F1 · Risk behaviour']:.3f}) "
    "even though it dominates one cluster — a reminder that a dimension can separate a subgroup "
    "without ordering the whole cohort.",
    "analysis/03_multivariate.py",
    "Four panels of factor scores across grade bands"))

FIG.append(fig(
    18, "fig18_cluster_profiles.png",
    "Student segments: profiles and final grade",
    f"Left: mean z-scores of the 15 most distinguishing features for the three KMeans segments "
    f"(k = 3). Right: G3 by segment. Kruskal–Wallis ε² = {CL['epsilon_g3']:.3f}.",
    "In the heatmap, red means above the cohort mean, blue below. In the violins, width is density "
    "and the printed number is the median. Clusters were built from background features only — G3 "
    "was not used.",
    f"C0 (n = {CL['summary'][0]['n']}, mean G3 = {CL['summary'][0]['mean_G3']}, pass "
    f"{CL['summary'][0]['pass_pct']:.0f}%): high alcohol, male-dominated, more failures, lower "
    f"study time and aspiration. C1 ({CL['summary'][1]['n']}, G3 = {CL['summary'][1]['mean_G3']}, "
    f"pass {CL['summary'][1]['pass_pct']:.0f}%): low risk but the lowest parental education, more "
    f"rural/MS. C2 ({CL['summary'][2]['n']}, G3 = {CL['summary'][2]['mean_G3']}, pass "
    f"{CL['summary'][2]['pass_pct']:.0f}%): low risk and higher SES. Low risk alone does not "
    "compensate for low SES — C1 sits between the other two.",
    "analysis/03_multivariate.py",
    "Cluster profile heatmap and G3 violins by cluster"))

FIG.append(fig(
    19, "fig19_tsne_clusters.png",
    "t-SNE: how separable are the clusters?",
    f"Two-dimensional t-SNE embedding of the {PCA['n_parallel']} retained PCA scores. Left: coloured "
    f"by KMeans cluster. Right: coloured by grade band. Silhouette at k = 3 is "
    f"{CL['silhouette']['3']:.2f} (best k = {CL['best_k']} at {CL['best_silhouette']:.2f}).",
    "t-SNE preserves local neighbourhoods, not distances. Nearby points are similar; the size of "
    "the gaps is not meaningful. Silhouette below ~.25 means weak, overlapping structure.",
    "The clusters overlap substantially, and the grade bands are thoroughly mixed. The segments are "
    "soft descriptions, not a taxonomy: use them to prioritise, not to label individual students. "
    "The sharp G3 differences in Fig 18 are real averages across overlapping groups.",
    "analysis/03_multivariate.py",
    "t-SNE scatter coloured by cluster and grade band"))

FIG.append(fig(
    20, "fig20_parallel_coordinates.png",
    "Parallel coordinates: 300 individual profiles",
    "Each thin line is one student across 11 standardized metrics; the thick lines are median "
    "profiles per final-grade band.",
    "Follow a line from left to right to see a student's relative position on each metric. "
    "All axes are z-scores, so 0 is the cohort average. For failures, absences and alcohol, higher "
    "is worse; for grades, higher is better.",
    "The grade-band lines separate strongly at G1–G3 and modestly at failures, alcohol and study "
    "time. Background characteristics overlap far more than final grades. The picture is the whole "
    "project in one chart: grades are stratified early, and the background differences that "
    "accompany them are real but smaller.",
    "analysis/04_storytelling.py",
    "Parallel coordinates plot of student profiles by grade band"))


# ═══════════════════════════════════════════════════════════════════════════
# tables
# ═══════════════════════════════════════════════════════════════════════════
cluster_rows = "".join(
    f"<tr><td><strong>{c['cluster']} · {c['name']}</strong></td>"
    f"<td class='num'>{c['n']}</td><td class='num'>{c['mean_G3']:.1f}</td>"
    f"<td class='num'>{c['median_G3']:.0f}</td><td class='num'>{c['pass_pct']:.0f}%</td></tr>"
    for c in CL["summary"]
)

pca_rows = "".join(
    f"<tr><td class='num'>PC{r['PC']}</td><td class='num'>{r['eigenvalue']:.2f}</td>"
    f"<td class='num'>{r['variance_pct']:.2f}%</td>"
    f"<td class='num'>{r['cumulative_pct']:.2f}%</td></tr>"
    for r in PCA["table"][:8]
)

famd_rows = "".join(
    f"<tr><td><strong>Dim {i + 1}</strong></td><td class='num'>{v:.2f}%</td>"
    f"<td>{', '.join(f'{d['variable']} ({d['contrib_pct']:.1f}%)' for d in FAMD[f'top_dim{i + 1}'][:3])}</td></tr>"
    for i, v in enumerate(FAMD["inertia_pct"][:2])
)

dropped_rows = """
<tr><td>Spearman correlation heatmap</td><td>Nearly identical to Pearson here (G2–G3 .94 vs .92); the ranked ρ chart already reports the same information.</td></tr>
<tr><td>Separate age and skewness plots</td><td>Age is now a panel in Fig 04; the two heavy tails are shown in Fig 05 and skew is reported in the text.</td></tr>
<tr><td>Nominal job grid and parent-job panels</td><td>Mjob/Fjob effects are weak once education is in the model; they are mentioned in the text instead of spending two figures.</td></tr>
<tr><td>Pairplot of core predictors</td><td>Duplicates the correlation matrix (Fig 06) and the G1/G2→G3 progression (Fig 08).</td></tr>
<tr><td>FAMD biplot and contributions</td><td>FAMD repeats the two PCA axes; the numbers are kept in the cross-check table and no figure is needed.</td></tr>
<tr><td>Silhouette profile, dendrogram, k-selection</td><td>All three support the same conclusion — the clusters are soft. One silhouette number and the t-SNE carry it.</td></tr>
<tr><td>PCA grade-gradient plot</td><td>Merged into the right panel of the biplot (Fig 15).</td></tr>
<tr><td>Facet grids (absences / failures)</td><td>Folded into the multi-panel driver figures (Figs 09–11), which compare the same groups without four near-identical scatter panels.</td></tr>
<tr><td>Key-numbers panel</td><td>Replaced by the HTML stat tiles at the top of this report — a stat tile is not a chart.</td></tr>
"""


# ═══════════════════════════════════════════════════════════════════════════
# HTML
# ═══════════════════════════════════════════════════════════════════════════
html = f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Student Performance — Visual Analysis Report</title>
<style>{CSS}</style>
</head>
<body>

<header class="hero">
  <div class="wrap">
    <div class="eyebrow">VMM · Multivariate Data Analysis · 2026</div>
    <h1>Student performance,<br>drawn from the data.</h1>
    <p class="lead">
      A reproducible visual analysis of <strong>{N} Portuguese secondary students</strong>.
      Every figure below is rendered by a Python script from <code style="background:rgba(255,255,255,.12);color:#E4E4E7">student_cleaned.csv</code>
      at run time — no AI-generated images, no hand-drawn charts.
    </p>
    <div class="meta">
      <span class="chip">20 figures</span>
      <span class="chip">5 scripts</span>
      <span class="chip">pass mark = 10 / 20 (assumption)</span>
      <span class="chip">generated {date.today().isoformat()}</span>
    </div>
  </div>
</header>

<nav class="toc"><div class="wrap">
  <a href="#overview">Overview</a>
  <a href="#reading">How to read</a>
  <a href="#univariate">1 · Univariate</a>
  <a href="#bivariate">2 · Bivariate</a>
  <a href="#multivariate">3 · Multivariate</a>
  <a href="#storytelling">4 · Storytelling</a>
  <a href="#dropped">What was dropped</a>
  <a href="#methods">Methods &amp; limits</a>
  <a href="#reproduce">Reproduce</a>
</div></nav>

<div class="wrap">

<section id="overview">
  <div class="sec-head"><span class="sec-num">00</span><h2>The short version</h2></div>
  <p class="sec-intro">
    Four research questions drove the analysis: what background factors are associated with the final
    grade, what latent dimensions underlie the descriptive variables, whether students form distinct
    segments, and how the patterns differ across sex, address and school.
  </p>

  <div class="stats">
    {stat(N, "Students", "33 raw attributes, 3 period grades", "#2563EB")}
    {stat(f"{PASS_PCT:.1f}%", "Pass rate", f"{s1['class_balance']['n_pass']} pass · {s1['class_balance']['n_fail']} fail", "#0CA30C")}
    {stat(f"{MEAN_G3:.1f}", "Mean final grade", f"median {MED_G3} · scale 0–20", "#7C3AED")}
    {stat(f"{TOP['failures']:+.2f}", "Past failures · ρ", "strongest background signal", "#D03B3B")}
    {stat(f"+{GAPS['higher']['gap']:.0f} pp", "Aspiration pass gap", f"{GAPS['higher']['p0']:.0f}% → {GAPS['higher']['p1']:.0f}%", "#F97316")}
    {stat("3", "Student segments", f"pass rates {CL['summary'][0]['pass_pct']:.0f}% / {CL['summary'][1]['pass_pct']:.0f}% / {CL['summary'][2]['pass_pct']:.0f}%", "#DB2777")}
  </div>

  <div class="callout good">
    <h3>Five findings worth presenting</h3>
    <ul class="clean">
      <li><strong>Prior grades dominate.</strong> G2 correlates with G3 at ρ = {s2['spearman_g3']['G2']:.2f}; it alone explains about {s2['pearson_g3']['G2'] ** 2 * 100:.0f}% of G3 variance. Any model without G1/G2 has a much lower ceiling.</li>
      <li><strong>Among background variables, past failures lead.</strong> ρ = {TOP['failures']:+.2f}, followed by higher-ed aspiration ({TOP['higher']:+.2f}), school ({TOP['school']:+.2f}), mother's education ({TOP['Medu']:+.2f}) and study time ({TOP['studytime']:+.2f}). All are moderate — no single background variable explains the grade.</li>
      <li><strong>Absences are weak overall but a real tail risk.</strong> ρ = {TOP['absences']:+.2f}, yet the 11+ absence band averages {s2['absence_band_means']['11+']:.2f} vs {s2['absence_band_means']['0']:.2f} for zero absences.</li>
      <li><strong>Two latent axes:</strong> socioeconomic advantage / engagement (PC1) and risk behaviour (PC2). Eight PCs are needed for 50% of variance, so the structure is broad and factor scores are summaries, not measurements.</li>
      <li><strong>Three soft segments.</strong> The high-risk, lower-SES group passes at {CL['summary'][0]['pass_pct']:.0f}% vs {CL['summary'][2]['pass_pct']:.0f}% for the low-risk, higher-SES group — but silhouette is only {CL['silhouette']['3']:.2f}, so these are prioritisation aids, not labels for individuals.</li>
    </ul>
  </div>
</section>

<section id="reading">
  <div class="sec-head"><span class="sec-num">01</span><h2>How to read the charts</h2></div>
  <p class="sec-intro">The same conventions are used across all 20 figures.</p>
  <div class="two-col">
    <div class="callout">
      <h3>Numbers and effect sizes</h3>
      <ul class="clean">
        <li><strong>Spearman ρ</strong> — rank correlation. |ρ| &lt; .10 negligible, .10–.30 weak, .30–.50 moderate, &gt; .50 strong.</li>
        <li><strong>ε² (epsilon-squared)</strong> — share of grade-rank variance explained by a grouping. ≈ .01 small, ≈ .06 medium, ≥ .14 large.</li>
        <li><strong>Wilson CI</strong> — a 95% interval for a pass rate; wide intervals mean a small group.</li>
        <li><strong>p-values</strong> are exploratory and not corrected for multiple comparisons.</li>
      </ul>
    </div>
    <div class="callout">
      <h3>Chart anatomy</h3>
      <ul class="clean">
        <li><strong>Violin</strong> — width is the density of students at that grade; the printed number is the median; red dotted line is the pass mark.</li>
        <li><strong>Heatmap</strong> — red is positive, blue is negative, white is zero. Numbers are printed in every cell.</li>
        <li><strong>Biplot</strong> — points are students; arrows point toward high values of a feature. Arrow length shows loading strength.</li>
        <li><strong>t-SNE</strong> — only local neighbourhoods are meaningful; gap sizes are not distances.</li>
        <li><strong>Palette</strong> — vivid categorical hues were checked for protan/deuteran separation; pass/fail uses reserved green/red and is always labelled.</li>
      </ul>
    </div>
  </div>
  <div class="callout warn">
    <h3>Two things this report does not claim</h3>
    <p>
      The data are observational, so every association is non-causal. And the pass mark of 10 is an
      assumption: the dataset documentation mentions a pass/fail task but does not state the cutoff.
      Confirm both with the supervisor before presenting.
    </p>
  </div>
</section>

<section id="univariate">
  <div class="sec-head"><span class="sec-num">02</span><h2>Step 1 · Univariate analysis</h2></div>
  <p class="sec-intro">
    Five figures describe the shape of the target, the class balance, and the distributions that
    later methods have to cope with. The original pipeline had eight plots here; the age, skewness and
    nominal-job views were folded into the panels below because they repeated the same message.
  </p>
  {''.join(FIG[:5])}
</section>

<section id="bivariate">
  <div class="sec-head"><span class="sec-num">03</span><h2>Step 2 · Bivariate analysis</h2></div>
  <p class="sec-intro">
    What moves the final grade, and how strongly. Eight figures cover the correlation structure, the
    ranked associations, the grade progression, the main drivers, binary pass-rate gaps and the
    trajectory of grades over the year.
  </p>
  {''.join(FIG[5:13])}
</section>

<section id="multivariate">
  <div class="sec-head"><span class="sec-num">04</span><h2>Step 3 · Multivariate analysis</h2></div>
  <p class="sec-intro">
    PCA, exploratory factor analysis and KMeans clustering on the 26 descriptive features. G1, G2 and
    G3 are excluded from every reduction and clustering, so the grade differences are external
    validation rather than circular evidence.
  </p>
  {''.join(FIG[13:19])}

  <h3 style="margin-top:34px">Cluster summary</h3>
  <table>
    <thead><tr><th>Segment</th><th>n</th><th>Mean G3</th><th>Median</th><th>Pass rate</th></tr></thead>
    <tbody>{cluster_rows}</tbody>
  </table>

  <div class="two-col" style="margin-top:26px">
    <div>
      <h3>PCA variance, first eight components</h3>
      <table>
        <thead><tr><th>Component</th><th>Eigenvalue</th><th>Variance</th><th>Cumulative</th></tr></thead>
        <tbody>{pca_rows}</tbody>
      </table>
      <p class="note">Parallel analysis retains {PCA['n_parallel']} components ({PCA['variance_at_n']:.1f}%). Kaiser would retain {PCA['n_kaiser']}.</p>
    </div>
    <div>
      <h3>FAMD cross-check (no figure)</h3>
      <table>
        <thead><tr><th>Dimension</th><th>Inertia</th><th>Top contributions</th></tr></thead>
        <tbody>{famd_rows}</tbody>
      </table>
      <p class="note">FAMD mixes the nominal job/reason/guardian variables with the numeric features. It reproduces the same two axes, so a separate figure would repeat Fig 15.</p>
    </div>
  </div>
</section>

<section id="storytelling">
  <div class="sec-head"><span class="sec-num">05</span><h2>Step 4 · Storytelling</h2></div>
  <p class="sec-intro">
    One high-impact chart for the presentation. The usual facet grids are not repeated here: the
    multi-panel driver figures already compare the same groups more compactly.
  </p>
  {FIG[19]}
</section>

<section id="dropped">
  <div class="sec-head"><span class="sec-num">06</span><h2>What was left out, and why</h2></div>
  <p class="sec-intro">
    The original pipeline produced about fifty PNGs. Most were variations on the same analysis. These
    were reviewed, found redundant or low-information, and dropped — no information from them is used
    in the report except where noted.
  </p>
  <table>
    <thead><tr><th>Dropped view</th><th>Reason</th></tr></thead>
    <tbody>{dropped_rows}</tbody>
  </table>
  <div class="callout">
    <h3>What survived review</h3>
    <p>
      All 20 figures above are retained because each answers a distinct question: what the target
      looks like, which variables move it, what the latent structure is, whether students cluster, and
      how an individual profile compares with the cohort. The old <code>step*_*.png</code> files are
      still in the project root for comparison; the new, reproducible set is in <code>plots/</code>.
    </p>
  </div>
</section>

<section id="methods">
  <div class="sec-head"><span class="sec-num">07</span><h2>Methods, assumptions and limitations</h2></div>
  <div class="two-col">
    <div class="callout">
      <h3>Pipeline</h3>
      <ul class="clean">
        <li><strong>Data:</strong> <code>student_cleaned.csv</code>, {N} × 46. KNN-imputed, binary features 0/1, nominal features one-hot encoded in Step 0.</li>
        <li><strong>Univariate:</strong> histograms, KDE, grade bands, Wilson intervals.</li>
        <li><strong>Bivariate:</strong> Pearson/Spearman, hexbin regression, Kruskal–Wallis ε², Cramér-style pass-rate gaps.</li>
        <li><strong>Multivariate:</strong> PCA (parallel analysis), EFA (varimax, 4 factors), FAMD (cross-check), KMeans (k = 3) on 8 PCs, t-SNE.</li>
        <li><strong>Software:</strong> Python 3.12, pandas 3.1, numpy 2.5, matplotlib 3.11, seaborn 0.13, scikit-learn 1.9, scipy 1.18, prince 0.23.</li>
      </ul>
    </div>
    <div class="callout warn">
      <h3>Limitations</h3>
      <ul class="clean">
        <li><strong>Pass mark:</strong> G3 ≥ 10 is a convention, not a documented fact.</li>
        <li><strong>Observational data:</strong> associations are not causal. Aspiration, study time and alcohol may be consequences as well as causes.</li>
        <li><strong>Factorability:</strong> KMO = {EFA['kmo']:.2f} is mediocre; the first eight PCs explain {PCA['variance_at_n']:.0f}% of variance; the four factors explain {EFA['total_variance_pct']:.1f}%.</li>
        <li><strong>Clusters:</strong> silhouette {CL['silhouette']['3']:.2f} at k = 3 (best k = {CL['best_k']} at {CL['best_silhouette']:.2f}); boundaries are soft.</li>
        <li><strong>Grade leakage:</strong> G1/G2 are excluded from the multivariate models. A predictive model must choose deliberately between early prediction (no G1/G2) and sequential tracking (with them).</li>
        <li><strong>Multiple testing:</strong> the association scan is exploratory; individual p-values should not be read as confirmatory.</li>
        <li><strong>Imputation:</strong> the sensitivity of the results to KNN imputation was not tested.</li>
      </ul>
    </div>
  </div>
</section>

<section id="reproduce">
  <div class="sec-head"><span class="sec-num">08</span><h2>Reproduce it</h2></div>
  <p class="sec-intro">
    Every figure is regenerated from the cleaned CSV. The scripts are in <code>analysis/</code>, the
    PNGs and numeric summaries are in <code>plots/</code>, and this report is built by the last script.
  </p>
  <table>
    <thead><tr><th>Script</th><th>Produces</th></tr></thead>
    <tbody>
      <tr><td><code>analysis/vmm.py</code></td><td>Shared palette, data loading, statistical helpers.</td></tr>
      <tr><td><code>analysis/01_univariate.py</code></td><td>Figs 01–05 + <code>results_step1.json</code></td></tr>
      <tr><td><code>analysis/02_bivariate.py</code></td><td>Figs 06–13 + <code>results_step2.json</code></td></tr>
      <tr><td><code>analysis/03_multivariate.py</code></td><td>Figs 14–19 + <code>results_step3.json</code> (includes FAMD numbers)</td></tr>
      <tr><td><code>analysis/04_storytelling.py</code></td><td>Fig 20 + <code>results_step4.json</code></td></tr>
      <tr><td><code>analysis/05_build_report.py</code></td><td>This <code>report.html</code></td></tr>
      <tr><td><code>analysis/run_all.py</code></td><td>Runs all of the above in order.</td></tr>
    </tbody>
  </table>
  <div class="callout">
    <h3>Commands</h3>
    <p style="font-family:ui-monospace,Consolas,monospace;font-size:14px;line-height:1.9">
      cd "C:/Users/Acer Aspire/Desktop/7. semestr/VMM/projekt"<br>
      python analysis/run_all.py
    </p>
  </div>
  <p class="note">
    Open this file from the project root so the relative <code>plots/…</code> image paths resolve.
    Re-running a script overwrites only its own figures; the raw and cleaned CSVs are never modified.
  </p>
</section>

<footer>
  <p>
    VMM project · Student Performance (UCI) · {N} students · report generated {date.today().isoformat()}.
    Charts rendered with matplotlib/seaborn from <code>student_cleaned.csv</code>; statistical results
    written to <code>plots/results_step*.json</code>.
  </p>
</footer>

</div>
</body>
</html>
"""

out = ROOT / "report.html"
out.write_text(html, encoding="utf-8")
print(f"wrote {out.relative_to(ROOT)} ({out.stat().st_size / 1024:.1f} KB, {len(FIG)} figures)")
