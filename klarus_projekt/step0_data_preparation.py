"""
Step 0: Data Preparation, Validation & Encoding
================================================
Pipeline:
  1. Load raw dataset (never altered)
  2. Validate numerical bounds → set OOB values to NaN
  3. Encode binary categorical columns → 0/1
  4. Impute NaN (numeric + binary) with KNNImputer (n_neighbors=5)
  5. Impute nominal columns (Mjob, Fjob, reason, guardian) via
     KNN-mode (NearestNeighbors on numeric space + mode of neighbours)
  6. One-Hot Encode nominal columns
  7. Export student_cleaned.csv
  8. Print NaN-count table (before / after)
"""

import numpy as np
from pathlib import Path

import pandas as pd
from sklearn.impute import KNNImputer
from sklearn.neighbors import NearestNeighbors

# ─────────────────────────── configuration ───────────────────────────────────

HERE = Path(__file__).resolve().parent
RAW_FILE = HERE / "student_performance_Final.csv"
CLEAN_FILE = HERE / "student_cleaned.csv"
KNN_NEIGHBORS = 5

# Valid numerical bounds (values outside → NaN)
BOUNDS = {
    "age":        (15, 22),
    "absences":   (0,  93),
    "G1":         (0,  20),
    "G2":         (0,  20),
    "G3":         (0,  20),
    "traveltime": (1,   4),
    "studytime":  (1,   4),
    "failures":   (0,   4),
    "famrel":     (1,   5),
    "freetime":   (1,   5),
    "goout":      (1,   5),
    "Dalc":       (1,   5),
    "Walc":       (1,   5),
    "health":     (1,   5),
    "Medu":       (0,   4),
    "Fedu":       (0,   4),
}

BINARY_MAPS = {
    "school":     {"GP": 0, "MS": 1},
    "sex":        {"F":  0, "M":  1},
    "address":    {"R":  0, "U":  1},
    "famsize":    {"LE3": 0, "GT3": 1},
    "Pstatus":    {"A":  0, "T":  1},
    "schoolsup":  {"no": 0, "yes": 1},
    "famsup":     {"no": 0, "yes": 1},
    "paid":       {"no": 0, "yes": 1},
    "activities": {"no": 0, "yes": 1},
    "nursery":    {"no": 0, "yes": 1},
    "higher":     {"no": 0, "yes": 1},
    "internet":   {"no": 0, "yes": 1},
    "romantic":   {"no": 0, "yes": 1},
}

NOM_COLS = ["Mjob", "Fjob", "reason", "guardian"]  # one-hot encoded

# ─────────────────────────── helpers ─────────────────────────────────────────

def nan_report(df: pd.DataFrame, label: str) -> pd.Series:
    s = df.isna().sum()
    s.name = label
    return s


def validate_bounds(df: pd.DataFrame) -> pd.DataFrame:
    """Set out-of-bounds numeric values to NaN."""
    df = df.copy()
    for col, (lo, hi) in BOUNDS.items():
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        df[col] = s.where(s.between(lo, hi))
    return df


def encode_binary(df: pd.DataFrame) -> pd.DataFrame:
    """Map binary string columns to 0/1; unknown values → NaN."""
    df = df.copy()
    for col, mapping in BINARY_MAPS.items():
        if col not in df.columns:
            continue
        df[col] = df[col].astype(str).str.strip().map(mapping)  # unmapped → NaN
    return df


def impute_numeric_knn(df: pd.DataFrame, num_cols: list) -> tuple:
    """
    Min-max scale num_cols, run KNNImputer, unscale, round to int.
    Returns (imputed_df_as_int, scaled_array_for_NearestNeighbors).
    """
    sub = df[num_cols].copy()
    mins = sub.min()
    maxs = sub.max()
    span = (maxs - mins).replace(0, 1)
    scaled = (sub - mins) / span

    imputer = KNNImputer(n_neighbors=KNN_NEIGHBORS)
    filled_scaled = imputer.fit_transform(scaled)

    filled = pd.DataFrame(filled_scaled, columns=num_cols, index=df.index)
    filled = (filled * span + mins).round().astype(int)

    # Clip back to strict bounds
    for col, (lo, hi) in BOUNDS.items():
        if col in filled.columns:
            filled[col] = filled[col].clip(lo, hi)
    for col in BINARY_MAPS:
        if col in filled.columns:
            filled[col] = filled[col].clip(0, 1)

    return filled, filled_scaled


def impute_nominal_knn_mode(df_raw: pd.DataFrame,
                             nom_cols: list,
                             nn_index) -> pd.DataFrame:
    """
    For each nominal column, fill NaN rows with the statistical mode
    of the corresponding nearest neighbours' values.
    """
    df_nom = df_raw[nom_cols].copy()
    n_indices = nn_index          # pre-computed neighbour indices array

    for col in nom_cols:
        missing_mask = df_nom[col].isna()
        for idx in df_nom[missing_mask].index:
            nbr_idxs  = n_indices[idx]
            nbr_vals  = df_raw.loc[nbr_idxs, col].dropna()
            if len(nbr_vals) > 0:
                df_nom.loc[idx, col] = nbr_vals.mode()[0]
            else:
                df_nom.loc[idx, col] = df_raw[col].mode()[0]

    return df_nom


# ─────────────────────────── main pipeline ───────────────────────────────────

def main():
    # 1. Load raw data
    df_raw = pd.read_csv(RAW_FILE)
    print(f"Loaded raw dataset: {df_raw.shape[0]} rows × {df_raw.shape[1]} columns")

    # ── NaN counts BEFORE preprocessing ──────────────────────────────────────
    # Include OOB values that will become NaN
    df_pre_oob = df_raw.copy()
    for col, (lo, hi) in BOUNDS.items():
        s = pd.to_numeric(df_pre_oob[col], errors="coerce")
        df_pre_oob[col] = s.where(s.between(lo, hi))
    nan_before = nan_report(df_pre_oob, "NaN_before")

    # 2. Validate bounds
    df = validate_bounds(df_raw)

    # 3. Encode binary columns
    df = encode_binary(df)

    # Separate numeric+binary+ordinal from nominal
    num_cols = [c for c in df.columns if c not in NOM_COLS]

    # ── NaN counts AFTER validation + encoding (before imputation) ───────────
    nan_after_validation = nan_report(df, "NaN_after_validation")

    # 4. Impute numeric columns with KNNImputer
    imputed_num, filled_scaled = impute_numeric_knn(df, num_cols)

    # 5. Build NearestNeighbors index for nominal imputation
    nn = NearestNeighbors(n_neighbors=KNN_NEIGHBORS)
    nn.fit(filled_scaled)
    _, nn_indices = nn.kneighbors(filled_scaled)

    # 6. Impute nominal columns (KNN-mode)
    imputed_nom = impute_nominal_knn_mode(df_raw, NOM_COLS, nn_indices)

    # 7. One-Hot Encode nominal columns
    nom_dummies = pd.get_dummies(imputed_nom, dtype=int)

    # 8. Combine
    df_cleaned = pd.concat([imputed_num, nom_dummies], axis=1)
    print(f"Cleaned dataset: {df_cleaned.shape[0]} rows × {df_cleaned.shape[1]} columns")
    print(f"Total NaNs remaining: {df_cleaned.isna().sum().sum()}")

    # 9. Export
    df_cleaned.to_csv(CLEAN_FILE, index=False)
    print(f"Exported -> {CLEAN_FILE}")

    # ── NaN counts AFTER full preprocessing ──────────────────────────────────
    nan_after = nan_report(df_cleaned, "NaN_after")

    # ── Build & print comparison table ───────────────────────────────────────
    # Align on original columns (before OHE expansion)
    all_orig_cols = df_raw.columns.tolist()
    report = pd.DataFrame({
        "NaN_raw":              df_raw.isna().sum(),
        "OOB→NaN_before_imp":  nan_after_validation,
        "NaN_after_cleaning":  0,   # all imputed
    }, index=all_orig_cols)

    # For cleaned, map OHE cols back to originals
    oob_rows = {}
    for col in all_orig_cols:
        if col in BOUNDS:
            lo, hi = BOUNDS[col]
            oob_rows[col] = int((~df_raw[col].between(lo, hi)).sum()) + int(df_raw[col].isna().sum())
        else:
            oob_rows[col] = int(df_raw[col].isna().sum())

    report["OOB+NaN_before"] = pd.Series(oob_rows)
    report = report[["NaN_raw", "OOB+NaN_before", "NaN_after_cleaning"]]
    report.columns = ["Raw NaN", "Pre-imputation NaN (incl. OOB->NaN)", "Post-imputation NaN"]

    print("\n" + "=" * 65)
    print("NaN DIAGNOSTIC TABLE")
    print("=" * 65)
    print(report[report[["Raw NaN", "Pre-imputation NaN (incl. OOB->NaN)"]].sum(axis=1) > 0].to_string())
    print("=" * 65)
    print("All remaining NaN after cleaning:", df_cleaned.isna().sum().sum())

    # ── Markdown table ────────────────────────────────────────────────────────
    md_rows = []
    for col in all_orig_cols:
        raw_nan  = int(df_raw[col].isna().sum())
        pre_nan  = int(oob_rows[col])
        post_nan = 0
        if raw_nan > 0 or pre_nan > 0:
            md_rows.append(f"| `{col}` | {raw_nan} | {pre_nan} | {post_nan} |")

    md_table = (
        "| Column | Raw NaN | Pre-imputation NaN (incl. OOB->NaN) | Post-imputation NaN |\n"
        "| :----- | ------: | ----------------------------------: | ------------------: |\n"
        + "\n".join(md_rows)
    )
    print("\n-- Markdown table --")
    print(md_table)

    return df_cleaned, report


if __name__ == "__main__":
    df_cleaned, report = main()
