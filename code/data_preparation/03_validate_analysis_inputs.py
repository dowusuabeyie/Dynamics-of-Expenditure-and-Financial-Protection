"""Check analytical input coverage and key integrity without modifying source data."""
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'output' / 'analysis' / 'data'
RESULTS = ROOT / 'output' / 'analysis' / 'results'
KEYS = {
    'icp_expenditure_panel.csv': ['country_code', 'year', 'vintage'],
    'icp_country_interval_composition.csv': ['country_code', 'period'],
    'wdi_indicators_2000_2024.csv': ['code', 'indicator_code', 'year'],
    'wdi_indicators_2005_2024.csv': ['code', 'indicator_code', 'year'],
    'ilostat_country_year.csv': ['country_code', 'year'],
    'findex_2024_icp_2021.csv': ['country_code', 'year'],
    'oecd_income_source_accounts.csv': ['iso3', 'year', 'income_source'],
}

rows = []
for filename, key in KEYS.items():
    frame = pd.read_csv(DATA / filename, low_memory=False)
    duplicates = int(frame.duplicated(key).sum())
    missing = int(frame[key].isna().any(axis=1).sum())
    rows.append({'file': filename, 'rows': len(frame), 'duplicate_keys': duplicates,
                 'missing_keys': missing, 'key': ', '.join(key)})
    if duplicates or missing:
        raise ValueError(f'Invalid analytical key in {filename}')

# Regional and income-group aggregates have no country region assignment.
# They must not enter the economy-only panel.
findex = pd.read_csv(DATA / 'findex_all_adults.csv', low_memory=False)
findex = findex.loc[findex.codewb.notna() & findex.regionwb24_hi.notna() &
                    findex.year.isin([2011, 2014, 2017, 2021, 2024])].copy()
assert not findex.duplicated(['codewb', 'year']).any()
rows.append({'file': 'Findex economy-only subset', 'rows': len(findex), 'duplicate_keys': 0,
             'missing_keys': 0, 'key': 'codewb, year'})
# GCD contains multiple source geography and product rows. Preserve these; the
# hierarchy script applies the national-record and product/segment selection.
gcd = pd.read_csv(DATA / 'gcd_expenditure_by_segment.csv', low_memory=False)
rows.append({'file': 'gcd_expenditure_by_segment.csv', 'rows': len(gcd),
             'duplicate_keys': None, 'missing_keys': None, 'key': 'source-level records; see hierarchy selection'})
pd.DataFrame(rows).to_csv(RESULTS / 'input_audit.csv', index=False)
print('Input audit completed.')
