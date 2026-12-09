"""Spustí celý projekt od surových dat po report (lze spouštět odkudkoli).

    python spustit_vse.py            # hlavní report (report/generate_report.py), ≈ 2 min
    python spustit_vse.py --vse      # + starší průzkum (step0–4, analysis/) + memy + vygenerovaná prezentace

Finální ručně upravenou prezentaci report/prezentace.pptx skripty NIKDY nepřepisují
(generate_pptx.py ukládá do report/prezentace_vygenerovana.pptx).
"""
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent

HLAVNI = ["report/generate_report.py"]
VSE = [
    "step0_data_preparation.py",          # student_performance_Final.csv → student_cleaned.csv
    "step1_univariate_v2.py",
    "step2_bivariate_v2.py",
    "step3_dimred_factors_clusters.py",
    "step4_storytelling.py",
    "analysis/run_all.py",                # plots/ + report.html v kořeni (starší anglická verze)
    "report/generate_report.py",          # FINÁLNÍ report: report/report.html, report.pdf, figures/
    "report/generate_pptx.py",            # → report/prezentace_vygenerovana.pptx
    "memes/make_memes.py",
    "memes/make_real_memes.py",
]

for script in (VSE if "--vse" in sys.argv else HLAVNI):
    print(f"\n=== {script} ===", flush=True)
    subprocess.run([sys.executable, str(HERE / script)], check=True, cwd=HERE / Path(script).parent)
print("\nHotovo.")
