# -*- coding: utf-8 -*-
"""Run the whole figure pipeline in order, then rebuild report.html."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
SCRIPTS = [
    "01_univariate.py",
    "02_bivariate.py",
    "03_multivariate.py",
    "04_storytelling.py",
    "05_build_report.py",
]

for name in SCRIPTS:
    print(f"\n{'=' * 70}\n>>> {name}\n{'=' * 70}")
    subprocess.run([sys.executable, str(HERE / name)], check=True)

print("\nAll figures and report.html regenerated.")
