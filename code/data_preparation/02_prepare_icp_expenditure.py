"""Reconstruct expenditure shares and diversity from the two ICP extracts."""
from pathlib import Path

import numpy as np
import pandas as pd
from openpyxl import load_workbook

ROOT = Path(__file__).resolve().parents[2]
RAW = ROOT / 'data' / 'raw'
DATA = ROOT / 'data' / 'processed' / 'analysis_inputs'
OUT = ROOT / 'output' / 'checks'
CATEGORIES = {
    '1101000': 'Food and nonalcoholic beverages',
    '1102000': 'Alcohol tobacco narcotics',
    '1103000': 'Clothing footwear',
    '1105000': 'Furnishings household equipment',
    '1107000': 'Transport',
    '1108000': 'Communication',
    '1111000': 'Restaurants hotels',
}
TOTAL = '9100000'
RESIDUAL = 'Other household consumption (residual)'
SHARES = list(CATEGORIES.values()) + [RESIDUAL]
KEY = ['country_code', 'year', 'vintage']
RELEASES = [('2017', '2017old', (2011, 2017)), ('2021', '2021', (2017, 2021))]


def extract_release(release, vintage, years, economies):
    book = load_workbook(RAW / f'P_Data_Extract_From_ICP_{release}.xlsx',
                         read_only=True, data_only=True)
    rows = book['Data'].values
    header = next(rows)
    positions = {year: header.index(f'{year} [YR{year}]') for year in years}
    records = []
    for row in rows:
        country, classification, series = row[1], row[3], str(row[5])
        if country not in economies or classification != 'CN' or series not in {*CATEGORIES, TOTAL}:
            continue
        for year, position in positions.items():
            records.append((country, year, vintage, series, row[position]))
    book.close()
    frame = pd.DataFrame(records, columns=KEY + ['series', 'expenditure'])
    frame['expenditure'] = pd.to_numeric(frame['expenditure'], errors='coerce')
    if frame.duplicated(KEY + ['series']).any():
        raise ValueError(f'Duplicate ICP keys in release {release}')
    return frame.pivot(index=KEY, columns='series', values='expenditure').reset_index()


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    reference = pd.read_csv(DATA / 'icp_expenditure_panel.csv')
    economies = set(reference.country_code)
    panel = pd.concat([extract_release(r, v, y, economies) for r, v, y in RELEASES], ignore_index=True)
    assert len(economies) == 146 and len(panel) == 584
    assert panel[list(CATEGORIES) + [TOTAL]].notna().all().all()
    assert (panel[TOTAL] > 0).all()
    for series, name in CATEGORIES.items():
        panel[name] = 100 * panel[series] / panel[TOTAL]
    panel[RESIDUAL] = 100 - panel[list(CATEGORIES.values())].sum(axis=1)
    shares = panel[SHARES].to_numpy() / 100
    assert (shares >= -1e-10).all()
    assert np.allclose(shares.sum(axis=1), 1)
    terms = np.zeros_like(shares)
    positive = shares > 0
    terms[positive] = shares[positive] * np.log(shares[positive])
    panel['H'] = -terms.sum(axis=1)
    panel['D'] = 1 - np.square(shares).sum(axis=1)
    panel = panel[KEY + SHARES + ['H', 'D']].merge(reference[KEY + ['region', 'country_name']], on=KEY, validate='one_to_one')
    merged = panel.merge(reference, on=KEY, suffixes=('_computed', '_saved'), validate='one_to_one')
    deviations = {name: float((merged[f'{name}_computed'] - merged[f'{name}_saved']).abs().max()) for name in SHARES + ['H', 'D']}
    pd.DataFrame(deviations.items(), columns=['variable', 'max_absolute_difference']).to_csv(OUT / 'icp_source_comparison.csv', index=False)
    panel.to_csv(OUT / 'icp_expenditure_panel.csv', index=False)
    print('ICP expenditure panel:', len(panel), 'country-year-vintage rows; maximum difference:', max(deviations.values()))
    if max(deviations.values()) > 1e-6:
        raise ValueError('Reconstructed shares do not match saved source panel; see comparison report.')


if __name__ == '__main__':
    main()
