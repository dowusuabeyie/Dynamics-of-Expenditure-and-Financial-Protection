"""Reproduce the available analyses and manuscript figures."""
from pathlib import Path
import argparse
import os
import re
import subprocess
import sys

ROOT = Path(__file__).resolve().parent
CODE = ROOT / "code"
RAW = ROOT / "data" / "raw"


def run(script):
    print(f"Running {script.relative_to(ROOT)}", flush=True)
    subprocess.run(
        [sys.executable, str(script)], cwd=ROOT, check=True,
        env=dict(os.environ, MPLBACKEND="Agg", OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1"),
    )


def preparation(refresh):
    run(CODE / "data_preparation" / "01_prepare_analysis_inputs.py")
    if refresh:
        for filename, script in [("WDIEXCEL.xlsx", "extract_wdi.py"),
                                 ("GlobalFindexDatabase2025.xlsx", "extract_findex.py")]:
            if not (RAW / filename).is_file():
                raise FileNotFoundError(RAW / filename)
            run(CODE / "data_acquisition" / script)
    run(CODE / "data_preparation" / "02_prepare_icp_expenditure.py")
    run(CODE / "data_preparation" / "03_validate_analysis_inputs.py")


def analysis():
    for script in sorted((CODE / "analysis").glob("[0-9]*.py")):
        if script.name[:2] in ("06", "07") and not (RAW / "WLD_2024_FINDEX_v02_M_CSV.zip").is_file():
            print(f"Skipping {script.name}: 2024 Findex microdata not supplied.", flush=True)
            continue
        run(script)


def validation():
    for script in sorted((CODE / "validation").glob("validate_*.py")):
        run(script)


def figures():
    run(CODE / "validation" / "prepare_figure_data.py")
    def figure_order(path):
        parts = re.split(r"(\d+)", path.stem)
        return tuple(int(p) if p.isdigit() else p for p in parts)
    for script in sorted((CODE / "figures").glob("Fig_*.py"), key=figure_order):
        run(script)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=["all", "prepare", "analysis", "validation", "figures"], default="all")
    parser.add_argument("--refresh", action="store_true", help="Re-extract WDI and Findex from local provider workbooks.")
    args = parser.parse_args()
    if args.stage in ("all", "prepare", "analysis", "validation"):
        preparation(args.refresh)
    if args.stage in ("all", "analysis", "validation", "figures"):
        if args.stage == "figures":
            preparation(args.refresh)
        analysis()
    if args.stage in ("all", "validation", "figures"):
        validation()
    if args.stage in ("all", "figures"):
        figures()
    print("Completed successfully.")


if __name__ == "__main__":
    main()
