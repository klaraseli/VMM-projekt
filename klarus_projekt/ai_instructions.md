# AI Instructions: Multivariate Data Analysis Pipeline (Student Performance Dataset)

This document serves as an operational blueprint for Exploratory Data Analysis (EDA), dimensionality reduction, factor discovery, and data visualization.

## Execution Rules for Agent

1. **Sequential Execution:** Execute ONE step at a time.
2. **Explicit Approval Requirement:** **STOP** at the end of each step and wait for explicit user permission before proceeding to the next step.
3. **Artifact Saving:** Save all code output, transformed data files, and visualization images directly to disk as specified in each step.

---

## Step 0: Data Preparation, Validation & Encoding (Krok 0: Příprava dat, validace a kódování)

**Goal:** Clean raw datasets, validate attribute bounds, impute missing values, transform categorical variables, and export cleaned CSV datasets along with NaN diagnostic tables.

### 1. Data Validation & Boundary Constraints
Verify all numerical attributes adhere strictly to schema range limits:
* `age`: Filter or clip values to range $[15, 22]$.
* `absences`: Integer check ($0 \le n \le 93$).
* `G1`, `G2`, `G3`: Integer check ($0 \le n \le 20$).
* Ordinal scale variables (`traveltime`, `studytime`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`): Validate ranges ($1$ to $5$, or $1$ to $4$ per dataset specification).
* Out-of-bounds values must be set to `NaN` before imputation.

### 2. Missing Value Imputation
* Apply **KNNImputer** (`n_neighbors=5`) from `sklearn.impute` on numeric and encoded ordinal/binary attributes to handle all `NaN` values.

### 3. Feature Transformation Strategy
* **Binary Variables** (`sex`, `address`, `famsize`, `Pstatus`, `schoolsup`, `famsup`, `paid`, `activities`, `nursery`, `higher`, `internet`, `romantic`): Map to $0$ and $1$.
* **Ordinal Variables** (`Medu`, `Fedu`, `traveltime`, `studytime`, `famrel`, `freetime`, `goout`, `Dalc`, `Walc`, `health`): Retain integer scale.
* **Pure Nominal Variables** (`Mjob`, `Fjob`, `reason`, `guardian`): Apply One-Hot Encoding (`pd.get_dummies` or `OneHotEncoder`).

### Required Deliverables for Step 0:
1. Export clean dataset to CSV: `student_cleaned.csv`.
2. Generate and display a markdown table reporting **NaN counts per column** before (raw) and after (cleaned) preprocessing & imputation.
3. **PAUSE Execution:** Wait for user permission to continue to Step 1.

---

## Step 1: Univariate Analysis (Krok 1: Základní průzkum)

**Goal:** Analyze distribution, skewness, and class balance of individual variables, saving plots to image files.

* **Libraries:** `pandas`, `matplotlib`, `seaborn`

### Visualizations & Outputs:
* **Histograms with KDE:** Distribution plots for numerical features (`age`, `absences`, `G1`, `G2`, `G3`).
* **Bar Plots:** Frequency counts for categorical variables (`sex`, `Medu`, `Fedu`, `studytime`, etc.).

### Required Deliverables for Step 1:
1. Save all generated plots as individual PNG files (e.g., `step1_histogram_G3.png`, `step1_barplot_sex.png`).
2. Provide a short written summary of observed distribution shapes and potential skewness.
3. **PAUSE Execution:** Wait for user permission to continue to Step 2.

---

## Step 2: Bivariate Analysis (Krok 2: Hledání souvislostí)

**Goal:** Analyze pairwise relationships to formulate statistical hypotheses.

* **Libraries:** `seaborn`, `scipy.stats`

### Visualizations & Outputs:
* **Correlation Heatmaps:** Pearson and Spearman correlation matrices across all numerical features.
* **Box Plots / Violin Plots:** Categorical vs. numerical feature relationships (e.g., `romantic` vs. `G3`, `Mjob` vs. `absences`).
* **Pairplots:** Matrix scatter plots of core target predictors.

### Required Deliverables for Step 2:
1. Save all plots as PNG files (e.g., `step2_correlation_heatmap.png`, `step2_boxplot_romantic_G3.png`).
2. List key statistical findings and candidate variables for predictive modeling.
3. **PAUSE Execution:** Wait for user permission to continue to Step 3.

---

## Step 3: Dimensionality Reduction, Factor Analysis & Clustering (Krok 3: Redukce dimenzí, Faktorová analýza a Shlukování)

**Goal:** Discover latent factors, compress dataset dimensions, and detect natural student clusters.

* **Libraries:** `scikit-learn` (`PCA`, `StandardScaler`), `prince` (`FAMD`), `factor_analyzer`, `matplotlib`, `seaborn`
* **Pre-requisite:** Standardize feature matrix using `StandardScaler`.

### Visualizations & Outputs:
* **Exploratory Factor Analysis (EFA):** Extract latent constructs (e.g., combining `Medu`, `Fedu`, `Mjob`, `Fjob` into *"Socioeconomic Status"*).
* **Scree Plot:** Percentage of explained variance per Principal Component ($PC_1, PC_2, \dots$).
* **PCA / FAMD Biplot:** Scatter plot of student samples annotated with feature vectors.
* **Non-linear Clustering (t-SNE / UMAP):** Cluster separability visualization.

### Required Deliverables for Step 3:
1. Save all generated visualizations as PNG files (e.g., `step3_scree_plot.png`, `step3_pca_biplot.png`, `step3_factor_loadings.png`).
2. Output principal component loadings and factor variance summary tables.
3. **PAUSE Execution:** Wait for user permission to continue to Step 4.

---

## Step 4: Final Storytelling Visualizations (Krok 4: Závěrečné storytelling vizualizace)

**Goal:** Produce high-impact, publication-ready multi-variable charts for final team presentation.

* **Libraries:** `seaborn`, `pandas`, `matplotlib`

### Visualizations & Outputs:
* **Facet Grids (`FacetGrid`):** Multi-panel trend grids (e.g., `absences` vs. `G3` across combinations of `sex` and `address`).
* **Parallel Coordinates Plot:** Profile paths of individual students across continuous metrics, color-coded by performance level.

### Required Deliverables for Step 4:
1. Save all visual storytelling outputs as PNG files (e.g., `step4_facet_absences_G3.png`, `step4_parallel_coordinates.png`).
2. Final project summary ready for presentation.