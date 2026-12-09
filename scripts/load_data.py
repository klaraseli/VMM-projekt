from pathlib import Path

import pandas as pd

DATA_PATH = Path(__file__).resolve().parents[1] / "data" / "raw" / "student_performance_Final.csv"


def load_data(file_path=DATA_PATH):
    return pd.read_csv(file_path)
