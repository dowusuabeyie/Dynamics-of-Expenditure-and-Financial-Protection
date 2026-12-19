"""Calculate regional expenditure shares and annual diversity changes."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'output' / 'figure_data'
OUT = ROOT / 'output' / 'checks'
REGIONS = {'Sub-Saharan Africa': 'SSA', 'South Asia': 'SA', 'East Asia and Pacific': 'EAP',
           'Europe and Central Asia': 'ECA', 'Latin America and Caribbean': 'LAC', 'North America': 'NA'}
CATEGORIES = {'Food and nonalcoholic beverages': 'Food and non-alcoholic beverages',
              'Alcohol tobacco narcotics': 'Alcohol and tobacco', 'Clothing footwear': 'Clothing and footwear',
              'Furnishings household equipment': 'Furnishings and household equipment', 'Transport': 'Transport',
              'Communication': 'Communication', 'Restaurants hotels': 'Restaurants and hotels',
              'Other household consumption (residual)': 'Other consumption (residual)'}
PERIODS = [('2017old', 2011, 2017, 'ICP 2017 publication'), ('2021', 2017, 2021, 'ICP 2021 publication')]


def compare(actual, filename, keys, columns, atol=1e-7):
    saved = pd.read_csv(DATA / filename, keep_default_na=False)
    comparison = actual.merge(saved, on=keys, suffixes=('_new', '_saved'), validate='one_to_one')
    assert len(comparison) == len(actual) == len(saved), filename
    for col in columns:
        np.testing.assert_allclose(comparison[col + '_new'], comparison[col + '_saved'], atol=atol, rtol=0, err_msg=filename + ': ' + col)
    print('Verified', filename)


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(OUT / 'icp_expenditure_panel.csv')
    df['region_code'] = df.region.map(REGIONS)
    assert df.region_code.notna().all()
    assert not df.duplicated(['country_code', 'vintage', 'year']).any()
    assert np.allclose(df[list(CATEGORIES)].sum(axis=1), 100)
    regional, changes = [], []
    for vintage, start, end, publication in PERIODS:
        period = f'{start}–{end}'
        subset = df[df.vintage == vintage].copy()
        assert len(subset) == 292
        long = subset.melt(id_vars=['country_code', 'region', 'region_code', 'year'], value_vars=list(CATEGORIES), var_name='category', value_name='share_pct')
        long['category'] = long.category.map(CATEGORIES)
        region = long.groupby(['region', 'region_code', 'year', 'category'], as_index=False).agg(mean_share_pct=('share_pct', 'mean'), n_economies=('country_code', 'nunique'))
        regional.append(region.assign(period=period, publication=publication))
        keys = ['country_code', 'country_name', 'region', 'region_code']
        left = subset.loc[subset.year == start, keys + ['H', 'D']]
        right = subset.loc[subset.year == end, keys + ['H', 'D']]
        paired = left.merge(right, on=keys, suffixes=('_start', '_end'), validate='one_to_one')
        assert len(paired) == 146
        paired['annual_change_shannon'] = (paired.H_end - paired.H_start) / (end - start)
        paired['annual_change_gini_simpson'] = (paired.D_end - paired.D_start) / (end - start)
        changes.append(paired[keys + ['annual_change_shannon', 'annual_change_gini_simpson']].assign(period=period, years_in_interval=end-start))
    regional = pd.concat(regional, ignore_index=True)
    changes = pd.concat(changes, ignore_index=True)
    compare(regional, 'Fig_1_regional_mean_shares.csv', ['region', 'region_code', 'period', 'year', 'publication', 'category'], ['mean_share_pct', 'n_economies'])
    compare(changes, 'Fig_2_country_annual_diversity_changes.csv', ['country_code', 'region_code', 'period'], ['annual_change_shannon', 'annual_change_gini_simpson'])
    regional.to_csv(OUT / 'regional_expenditure_shares.csv', index=False)
    changes.to_csv(OUT / 'country_annual_diversity_changes.csv', index=False)


if __name__ == '__main__':
    main()
