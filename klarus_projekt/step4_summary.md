# Final Project Summary — Student Performance (UCI)

## 1. Dataset and preprocessing

The cleaned analysis file contains **649 students** and 33 raw attributes (demographic, family, school, behavioural and three period grades). Step 0 validated every numeric bound, converted out-of-range values to missing, imputed with KNN, encoded binary variables as 0/1 and one-hot encoded the nominal job/reason/guardian variables. The raw file (`student_performance_Final.csv`) was never modified.

**Pass-mark assumption:** G3 ≥ **10** on the 0–20 Portuguese scale. This is not stated in `dataset_description.md`; it is the conventional Portuguese pass mark and should be stated explicitly in the presentation or confirmed with the supervisor.

## 2. Research questions

1. **Which background and behavioural factors are most strongly associated with the final grade?**
2. **What latent dimensions underlie the descriptive student characteristics?**
3. **Do students form distinct performance-related segments?**
4. **How do these patterns differ across sex, address and school context?**

## 3. Pipeline

- **Step 1 — Univariate:** distributions, skewness, class balance, pass/fail split.
- **Step 2 — Bivariate:** Pearson/Spearman matrices, ranked associations, effect sizes, pass-rate gaps, categorical association structure.
- **Step 3 — Multivariate:** PCA (parallel analysis, 8 components), EFA (4 varimax factors), FAMD (mixed data, 5 dimensions), KMeans (k = 3), t-SNE, silhouette and dendrogram.
- **Step 4 — Storytelling:** FacetGrids, parallel coordinates, key-number panel.

## 4. Key findings

### 4.1 Performance and balance

- Mean final grade **11.9/20** (median 12); **84.6%** pass (549/649).
- Grade bands: Fail 15.4%, Sufficient 31.0%, Good 23.7%, Very good 17.3%, Excellent 12.6%.
- Absences are zero-inflated (27% zero, median 2, max 32); failures are heavily right-skewed (skew +3.09).

### 4.2 What moves the final grade

- **Prior grades dominate:** G2 correlates with G3 at r = .919 / ρ = .944; G1 at r = .826 / ρ = .883.
- **Strongest background signals (Spearman ρ):** past failures −0.45, higher-education aspiration +0.35, school −0.29, mother's education +0.28, study time +0.28, father's education +0.23.
- **Largest binary pass-rate gaps:** higher-ed aspiration +36 pp (52% → 88%), school −23 pp (GP 92% vs MS 70%).
- **Absences:** weak overall (ρ = −0.09), but the 11+ band averages 10.8 vs 11.9 for zero absences (Mann-Whitney p = .009).

### 4.3 Latent structure

- **PCA:** parallel analysis retains 8 components (50.2% variance); PC1 (10.7%) = socioeconomic advantage / academic engagement, PC2 (9.0%) = risk behaviour / social life. PC1 correlates with G3 at r = +0.47.
- **EFA (4 varimax factors, 20.6% variance):** F1 risk behaviour, F2 socioeconomic advantage, F3 rural / MS school context, F4 academic risk history.
- **FAMD:** dimension 1 (8.7% inertia) is led by mother's education (16.5%), father's education (13.0%), school (7.7%) and higher-ed aspiration (6.3%); dimension 2 (6.4%) is led by weekend alcohol (22.6%), workday alcohol (18.8%), sex (11.8%) and going out (10.0%).

### 4.4 Student segments (KMeans, k = 3)

| Segment | n | Mean G3 | Pass rate | Profile |
|---|---:|---:|---:|---|
| C0 · High-risk, lower-SES | 140 | 9.8 | 68% | High alcohol, male-dominated, more failures, low study time/aspiration |
| C1 · Low-risk, lower-SES | 213 | 11.4 | 79% | Low alcohol/risk, lowest parental education, rural/MS |
| C2 · Low-risk, higher-SES | 296 | 13.2 | 96% | Low alcohol/risk, highest parental education, more urban/GP |

Silhouette is modest (0.14 at k = 3; best k = 2 at 0.16), so these are **soft segments, not clear-cut groups**. They were built without G3; the grade differences are external validation.

## 5. Suggested presentation flow

1. **Context:** 649 Portuguese secondary students; three period grades; pass mark assumption.
2. **Distributions and balance:** G3 is left-skewed; 84.6% pass; absences zero-inflated.
3. **Drivers:** past failures, higher-ed aspiration, school, parental education and study time lead; G1/G2 dominate if included.
4. **Latent structure:** two main axes — socioeconomic advantage and risk behaviour; four interpretable EFA factors.
5. **Segments:** three soft clusters that differ sharply in G3; high-risk/lower-SES group is the priority for intervention.
6. **Takeaways and limitations:** observational data, modest factor/cluster separation, pass-mark assumption.

## 6. Limitations

- **Pass mark:** G3 ≥ 10 is an assumption, not a dataset fact.
- **Observational data:** associations are not causal.
- **Factorability:** KMO = 0.64; the first 8 PCs explain only ~50% of variance.
- **Cluster separation:** silhouette ≈ 0.14; segments overlap and should be read descriptively.
- **Grade leakage:** G1/G2 are excluded from the multivariate models; any predictive model must choose deliberately between full prediction (no G1/G2) and sequential tracking (with them).
- **Imputation:** KNN imputation was applied to injected missing values; sensitivity to the imputation model was not tested.

## 7. Visual index

| Stage | File | What it shows |
|---|---|---|
| Step 1 | `step1_grades_distribution.png` | G1/G2/G3 overlay, skewness and pass threshold |
| Step 1 | `step1_target_class_balance.png` | Grade-band composition and pass/fail donut |
| Step 1 | `step1_skewness_profile.png` | Which features need a transform |
| Step 2 | `step2_g3_association_ranking.png` | Ranked Spearman associations with G3 |
| Step 2 | `step2_binary_passrate_gaps.png` | Pass-rate gaps for all binary flags |
| Step 2 | `step2_categorical_association_heatmap.png` | Cramér's V structure |
| Step 3 | `step3_scree_plot.png` | PCA variance + parallel analysis |
| Step 3 | `step3_pca_biplot.png` | PC1–PC2 biplot with loading arrows |
| Step 3 | `step3_factor_loadings.png` | Four varimax factors |
| Step 3 | `step3_factor_scores_by_grade.png` | Factor scores across G3 bands |
| Step 3 | `step3_famd_biplot.png` | FAMD axes with nominal variables |
| Step 3 | `step3_cluster_profiles.png` | Cluster z-score profiles |
| Step 3 | `step3_tsne_clusters.png` | t-SNE cluster separability |
| Step 3 | `step3_silhouette_plot.png` | Per-student cluster cohesion |
| Step 3 | `step3_dendrogram.png` | Hierarchical structure and cluster mixing |
| Step 4 | `step4_facet_absences_G3.png` | Absences vs G3 by sex and address |
| Step 4 | `step4_facet_failures_G3.png` | Failures vs G3 by sex and aspiration |
| Step 4 | `step4_parallel_coordinates.png` | Individual profiles by grade band |
| Step 4 | `step4_key_numbers.png` | Opening/closing stat panel |
