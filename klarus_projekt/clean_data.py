"""
Čištění student_performance_Final.csv (varianta s minimem příznaků).

Postup: nesmyslné hodnoty -> NaN, odlehlé hodnoty (IQR) -> NaN,
kategorie -> čísla (0/1), NaN doplnit pomocí KNN.

Oproti předchozí verzi se NEPOUŽÍVÁ one-hot encoding:
  - nepodstatné sloupce se zahodí (DROP_COLS),
  - vícehodnotové kategorie se sloučí do jednoho binárního sloupce
    (MULTI_TO_BINARY), takže každá dává jen 1 příznak místo 3-5.

Použití z main skriptu:

    from data_cleaning import clean_data
    df = load_data("student_performance_Final.csv")   # vaše načítací funkce
    df_clean = clean_data(df)
"""

import numpy as np
import pandas as pd
from sklearn.impute import KNNImputer

# ------------------------------ nastavení ------------------------------
# Přípustné rozsahy numerických sloupců (mimo -> nesmysl -> NaN)
RANGES = {
    "age": (15, 22),
    "Medu": (0, 4), "Fedu": (0, 4),
    "traveltime": (1, 4), "studytime": (1, 4),
    "failures": (0, 4),
    "famrel": (1, 5), "freetime": (1, 5), "goout": (1, 5),
    "Dalc": (1, 5), "Walc": (1, 5), "health": (1, 5),
    "G1": (0, 20), "G2": (0, 20), "G3": (0, 20),
}

# Sloupce, kde hledáme odlehlé hodnoty pomocí IQR (spojité / široký rozsah).
# Na ordinálních škálách 1-5 nebo "failures" (skoro samé nuly) by IQR smazal
# úplně normální hodnoty, proto je tam nepoužíváme.
IQR_COLS = ["absences"]
IQR_K = 1.5

# Sloupce, které se zahodí hned na začátku (málo informativní).
# Chcete-li "reason" zachovat, smažte ho odsud a přidejte do MULTI_TO_BINARY.
DROP_COLS = ["reason"]

# Binární kategorie -> 0/1
BINARY_MAPS = {
    "school": {"GP": 0, "MS": 1},
    "sex": {"F": 0, "M": 1},
    "address": {"R": 0, "U": 1},
    "famsize": {"LE3": 0, "GT3": 1},
    "Pstatus": {"A": 0, "T": 1},
    **{c: {"no": 0, "yes": 1} for c in
       ["schoolsup", "famsup", "paid", "activities", "nursery",
        "higher", "internet", "romantic"]},
}

# Vícehodnotové kategorie -> JEDEN binární sloupec.
#   původní sloupec: (nový sloupec, platné hodnoty, hodnoty, které dají 1)
# Hodnota mimo "platné hodnoty" (nesmysl) se stane NaN a doplní ji KNN.
MULTI_TO_BINARY = {
    "Mjob": ("Mjob_qualified",
             {"at_home", "health", "other", "services", "teacher"},
             {"health", "teacher"}),
    "Fjob": ("Fjob_qualified",
             {"at_home", "health", "other", "services", "teacher"},
             {"health", "teacher"}),
    "guardian": ("guardian_mother",
                 {"father", "mother", "other"},
                 {"mother"}),
}

KNN_NEIGHBORS = 5


# ------------------------------ funkce ---------------------------------
def drop_columns(df: pd.DataFrame, cols=DROP_COLS) -> pd.DataFrame:
    """Zahodí nepotřebné sloupce (pokud existují)."""
    return df.drop(columns=[c for c in cols if c in df.columns])


def replace_nonsense_numeric(df: pd.DataFrame) -> pd.DataFrame:
    """Nečíselné hodnoty a hodnoty mimo RANGES -> NaN."""
    df = df.copy()
    for col, (lo, hi) in RANGES.items():
        if col not in df.columns:
            continue
        s = pd.to_numeric(df[col], errors="coerce")
        df[col] = s.where(s.between(lo, hi))
    return df


def replace_outliers_iqr(df: pd.DataFrame, cols=IQR_COLS, k: float = IQR_K) -> pd.DataFrame:
    """Hodnoty mimo Q1 - k*IQR .. Q3 + k*IQR -> NaN."""
    df = df.copy()
    for col in cols:
        if col not in df.columns:
            continue
        q1, q3 = df[col].quantile(0.25), df[col].quantile(0.75)
        iqr = q3 - q1
        lower, upper = q1 - k * iqr, q3 + k * iqr
        df[col] = df[col].where(df[col].between(lower, upper))
    return df


def encode_categorical(df: pd.DataFrame) -> pd.DataFrame:
    """
    Kategorie -> 0/1. Neznámé hodnoty (nesmysly) se stanou NaN.
    Binární: podle BINARY_MAPS.
    Vícehodnotové: sloučené do jednoho binárního sloupce podle MULTI_TO_BINARY
    (původní sloupec se nahradí novým).
    """
    df = df.copy()
    for col, mapping in BINARY_MAPS.items():
        if col in df.columns:
            df[col] = df[col].astype("string").str.strip().map(mapping).astype("float")

    for col, (new_col, valid, positive) in MULTI_TO_BINARY.items():
        if col not in df.columns:
            continue
        s = df[col].astype("string").str.strip()
        known = s.isin(valid)
        binary = s.isin(positive).astype(float).where(known)   # neznámé -> NaN
        df = df.drop(columns=col)
        df[new_col] = binary
    return df


def impute_knn(df: pd.DataFrame, n_neighbors: int = KNN_NEIGHBORS) -> pd.DataFrame:
    """
    Doplní NaN nejbližšími sousedy. Sloupce se před výpočtem škálují na 0-1,
    aby 'absences' (0-93) nepřebily ostatní. Výsledky se zaokrouhlí na celá
    čísla, takže binární sloupce zůstanou 0/1.
    """
    df = df.copy()
    mins, maxs = df.min(), df.max()
    span = (maxs - mins).replace(0, 1)
    scaled = (df - mins) / span

    filled = KNNImputer(n_neighbors=n_neighbors).fit_transform(scaled)
    filled = pd.DataFrame(filled, columns=df.columns, index=df.index)

    df = filled * span + mins
    df = df.round().astype(int)

    # pojistka: hodnoty zpět do povolených mezí
    for col, (lo, hi) in RANGES.items():
        if col in df.columns:
            df[col] = df[col].clip(lo, hi)
    binary_cols = list(BINARY_MAPS) + [v[0] for v in MULTI_TO_BINARY.values()]
    for col in binary_cols:
        if col in df.columns:
            df[col] = df[col].clip(0, 1)
    return df


def clean_data(df: pd.DataFrame) -> pd.DataFrame:
    """Finální funkce: volá se z main skriptu."""
    df = drop_columns(df)
    df = replace_nonsense_numeric(df)
    df = replace_outliers_iqr(df)
    df = encode_categorical(df)
    df = impute_knn(df)
    return df