"""Calculate cross-country summaries from survey-weighted country estimates."""
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / 'output' / 'figure_data'
OUT = ROOT / 'output' / 'checks'


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    data = pd.read_csv(DATA / 'Fig_9_country_quintile_weighted_means.csv')
    keys = ['outcome', 'income_quintile']
    assert not data.duplicated(keys + ['country_code']).any()
    assert data.country_weighted_pct.between(0, 100).all()
    summary = data.groupby(keys, as_index=False).agg(n_countries=('country_code', 'nunique'), mean_pct=('country_weighted_pct', 'mean'), sd_cross_country=('country_weighted_pct', 'std'))
    summary['se_pct'] = summary.sd_cross_country / np.sqrt(summary.n_countries)
    summary['ci_low'] = summary.mean_pct - 1.96 * summary.se_pct
    summary['ci_high'] = summary.mean_pct + 1.96 * summary.se_pct
    reference = pd.read_csv(DATA / 'Fig_9_summary.csv')
    merged = summary.merge(reference, on=keys, suffixes=('_computed', '_saved'), validate='one_to_one')
    assert len(merged) == len(reference) == len(summary)
    for col in ['n_countries', 'mean_pct', 'sd_cross_country', 'se_pct', 'ci_low', 'ci_high']:
        np.testing.assert_allclose(merged[col + '_computed'], merged[col + '_saved'], rtol=0, atol=1e-8)
    summary.to_csv(OUT / 'financial_protection_by_quintile.csv', index=False)
    print('Verified Figure 9 summary:', len(summary), 'outcome-quintile cells')


if __name__ == '__main__':
    main()
