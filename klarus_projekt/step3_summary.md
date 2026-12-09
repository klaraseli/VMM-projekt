# Step 3 — Dimensionality Reduction, Factor Analysis & Clustering
## Method
Feature matrix: **26 descriptive features** (13 binary, 11 ordinal, age, absences). G1, G2 and G3 were excluded from all reductions and clusterings to avoid grade leakage. All features were standardized with `StandardScaler`. PCA, EFA and KMeans used this 26-feature matrix. FAMD used the same 26 features plus the four nominal variables (`Mjob`, `Fjob`, `reason`, `guardian`).
**Diagnostics:** KMO = 0.640 (mediocre but acceptable for EFA); Bartlett's test of sphericity χ² = 2168.2, p = 2.70e-269. The correlation matrix is therefore suitable for factor analysis.
**Software note:** `factor_analyzer` 0.5.1 was used for KMO/Bartlett, but its model-fitting API is incompatible with scikit-learn 1.9 (`force_all_finite`). The EFA itself was fitted with `sklearn.decomposition.FactorAnalysis(rotation='varimax')`, which implements the same maximum-likelihood factor model with varimax rotation.
## PCA — variance explained
| PC | Eigenvalue | Variance % | Cumulative % |
| --- | --- | --- | --- |
| 1 | 2.78 | 10.67 | 10.67 |
| 2 | 2.34 | 9.01 | 19.67 |
| 3 | 1.60 | 6.14 | 25.81 |
| 4 | 1.41 | 5.40 | 31.22 |
| 5 | 1.29 | 4.97 | 36.18 |
| 6 | 1.26 | 4.85 | 41.03 |
| 7 | 1.22 | 4.67 | 45.70 |
| 8 | 1.18 | 4.53 | 50.24 |
| 9 | 1.03 | 3.96 | 54.20 |
| 10 | 1.02 | 3.90 | 58.09 |
Kaiser's criterion (eigenvalue > 1) would retain **10 components**; parallel analysis (200 random datasets, 95th percentile) is more conservative and retains **8 components**, explaining **50.2%** of the variance. KMeans uses these 8 components. A stability check gave ARI ≥ 0.89 against solutions built on 5, 6 and 10 components, so the cluster structure is not an artefact of that choice. The first two components explain only **19.7%**, so the latent structure is broad rather than concentrated — typical of survey data with many binary and ordinal items.
**PC1–PC4 interpretation (from correlation loadings):**
- **PC1** (10.7% variance): Mother's education, Father's education, Higher-ed aspiration, School (GP/MS), Past failures.
- **PC2** (9.0% variance): Weekend alcohol, Workday alcohol, Sex (F/M), Going out, Father's education.
- **PC3** (6.1% variance): Absences, Parents together, Address (R/U), Family relations, Age.
- **PC4** (5.4% variance): Romantic relationship, Family size, Age, Sex (F/M), Free time.

## EFA — four varimax factors
| Factor | SS loadings | Variance % | Cumulative % |
| --- | --- | --- | --- |
| F1 · Risk behaviour | 1.79 | 6.90 | 6.90 |
| F2 · Socioeconomic advantage | 1.67 | 6.41 | 13.31 |
| F3 · Rural / MS school context | 1.00 | 3.84 | 17.15 |
| F4 · Academic risk history | 0.91 | 3.48 | 20.63 |
The four factors explain **20.6%** of total variance. Factor labels were assigned from the dominant loadings:
- **F1 · Risk behaviour**: Weekend alcohol (+0.87), Workday alcohol (+0.69), Going out (+0.41), Sex (F/M) (+0.39), Study time (-0.25).
- **F2 · Socioeconomic advantage**: Mother's education (+0.84), Father's education (+0.76), Travel time (-0.25), Internet (+0.24), School (GP/MS) (-0.24).
- **F3 · Rural / MS school context**: Address (R/U) (-0.62), School (GP/MS) (+0.52), Travel time (+0.42), Absences (-0.23), Internet (-0.19).
- **F4 · Academic risk history**: Past failures (+0.51), Age (+0.48), Higher-ed aspiration (-0.47), Romantic relationship (+0.27), Absences (+0.17).

The four factors map onto *risk behaviour* (alcohol, going out, male, low study time), *socioeconomic advantage* (parental education, internet, higher-education aspiration), *rural / MS school context* (address, school, travel time) and *academic risk history* (past failures, age, lower aspiration). This is the factor structure used for interpretation; the FAMD below adds the nominal job variables.

## FAMD — mixed data
FAMD (prince) extracted 5 dimensions. Dimension 1 explains 8.7% of inertia and is dominated by parental education, school and higher-education aspiration. Dimension 2 explains 6.4% and is dominated by workday/weekend alcohol, sex and going out. Mjob and Fjob category levels load on dimension 1, confirming the socioeconomic reading of the first axis.

## Clustering — KMeans (k = 3)
| Cluster | Name | n | Mean G3 | Median G3 | Pass rate % |
| --- | --- | --- | --- | --- | --- |
| C0 | High-risk, lower-SES | 140 | 9.83 | 10.00 | 67.86 |
| C1 | Low-risk, lower-SES | 213 | 11.43 | 11.00 | 79.34 |
| C2 | Low-risk, higher-SES | 296 | 13.23 | 13.00 | 96.28 |
Silhouette scores are modest (best k = 2 at 0.15; k = 3 at 0.14), so the clusters are **soft segments, not sharply separated groups**. k = 3 was retained because it isolates a clearly lower-performing group without over-fragmenting the cohort.
**Cluster interpretation:**
- **C0 — High-risk, lower-SES** (n=140, mean G3=9.8, pass=68%). Defining z-score deviations: Weekend alcohol +1.18; Workday alcohol +1.09; Sex (F/M) +0.86; Mother's education -0.31; Father's education -0.20.
- **C1 — Low-risk, lower-SES** (n=213, mean G3=11.4, pass=79%). Defining z-score deviations: Weekend alcohol -0.49; Workday alcohol -0.35; Sex (F/M) -0.44; Mother's education -0.66; Father's education -0.68.
- **C2 — Low-risk, higher-SES** (n=296, mean G3=13.2, pass=96%). Defining z-score deviations: Weekend alcohol -0.21; Workday alcohol -0.27; Sex (F/M) -0.09; Mother's education +0.62; Father's education +0.58.

## Key findings
1. **Risk behaviour is the clearest latent axis.** Alcohol, going out and gender form the second PCA component and the first EFA factor; they also separate the lowest-performing cluster.
2. **Socioeconomic advantage is the other main axis.** Parental education and school context form the first PCA/FAMD dimension. The highest-G3 cluster combines low risk with higher SES; the middle-G3 cluster is also low-risk but has the lowest SES; the lowest-G3 cluster combines high-risk behaviour with lower SES. Low risk alone does not compensate for low SES.
3. **Prior grades dominate any performance model.** G1/G2 were deliberately excluded from the reductions; PC1 still correlates with G3 at r = +0.47, showing that background factors carry a real but partial signal.
4. **The clusters differ strongly in G3** despite overlapping in t-SNE. The low-G3 cluster is male-dominated and has a markedly lower pass rate, more past failures, higher alcohol use, lower study time and lower higher-education aspiration; the high-G3 cluster is low-risk and higher-SES.
5. **Factor scores track grades.** The strongest grade-band separation is in F4 · Academic risk history (ε² = 0.094) and F2 · Socioeconomic advantage (ε² = 0.084); the remaining factors show smaller but still visible gradients.

## Caveats
- KMO = 0.64 is mediocre; several variables share little common variance, so factor scores should be treated as summary indices, not precise measurements.
- The first 8 PCs explain only 50% of variance, and silhouette at k = 3 is 0.14 (best k = 2 at 0.15). Cluster boundaries are soft; the segments are useful descriptively, not as a definitive taxonomy.
- Clusters were built without G3; the G3 differences are therefore an external validation, not a circular result.
- FAMD/PCA axes mix correlated survey items; factor labels are interpretations, not ground truth.
