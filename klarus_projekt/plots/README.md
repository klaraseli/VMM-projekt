# Figure index

Every PNG in this folder is rendered by a script in `../analysis/` from
`../student_cleaned.csv`. Re-run `python analysis/run_all.py` from the project
root to rebuild the whole set.

| File | Script | Question it answers |
|---|---|---|
| `fig01_grades_distribution.png` | `01_univariate.py` | What shape does the target grade have? |
| `fig02_class_balance.png` | `01_univariate.py` | How balanced is pass/fail and the grade bands? |
| `fig03_binary_balance.png` | `01_univariate.py` | Which binary flags are rare or near-universal? |
| `fig04_ordinal_landscape.png` | `01_univariate.py` | Where does the cohort sit on the ordinal scales? |
| `fig05_heavy_tails.png` | `01_univariate.py` | How skewed are absences and past failures? |
| `fig06_correlation_heatmap.png` | `02_bivariate.py` | Which variables move together? |
| `fig07_g3_association_ranking.png` | `02_bivariate.py` | What is associated with G3, ranked? |
| `fig08_grade_progression.png` | `02_bivariate.py` | How strongly do G1/G2 predict G3? |
| `fig09_academic_drivers.png` | `02_bivariate.py` | How do failures, study time and aspiration split G3? |
| `fig10_parental_education.png` | `02_bivariate.py` | Is there a parental-education gradient? |
| `fig11_lifestyle_risk.png` | `02_bivariate.py` | Do absences, going out and alcohol matter? |
| `fig12_binary_passrate_gaps.png` | `02_bivariate.py` | Which binary groups pass at different rates? |
| `fig13_grade_trajectory.png` | `02_bivariate.py` | Do grade gaps widen or narrow over the year? |
| `fig14_scree_plot.png` | `03_multivariate.py` | How many components does PCA retain? |
| `fig15_pca_biplot.png` | `03_multivariate.py` | What are the two latent axes, and do they track G3? |
| `fig16_factor_loadings.png` | `03_multivariate.py` | What four factors underlie the survey items? |
| `fig17_factor_scores_by_grade.png` | `03_multivariate.py` | Do factor scores separate grade bands? |
| `fig18_cluster_profiles.png` | `03_multivariate.py` | What student segments exist and how do they differ? |
| `fig19_tsne_clusters.png` | `03_multivariate.py` | How separable are the clusters really? |
| `fig20_parallel_coordinates.png` | `04_storytelling.py` | What does an individual profile look like? |

Numeric summaries used by the report:

- `results_step1.json`, `results_step2.json`, `results_step3.json`, `results_step4.json`

The full narrative report is `../report.html`.
