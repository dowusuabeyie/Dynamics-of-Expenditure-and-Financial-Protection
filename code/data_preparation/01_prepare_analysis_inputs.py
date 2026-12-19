"""Prepare analytical datasets for estimation."""
from pathlib import Path
import shutil

ROOT = Path(__file__).resolve().parents[2]
INPUT = ROOT / 'data' / 'processed' / 'analysis_inputs'
WORK = ROOT / 'output' / 'analysis'

for folder in ('data', 'results', 'figures'):
    (WORK / folder).mkdir(parents=True, exist_ok=True)
for source in INPUT.glob('*.csv'):
    shutil.copy2(source, WORK / 'data' / source.name)
print(f'Prepared {len(list(INPUT.glob("*.csv")))} analytical input tables.')
