"""Household resource accounts and transparent policy-calibration scenarios.
Source: OECD distributional income/saving by main income source, OECD source CSV.
The calculation applies to average households in each country-year-income-source group;
scenario feasibility is not an individual participation probability.
"""
from pathlib import Path
import os
import numpy as np
import pandas as pd
from scipy import stats

ROOT=(Path(__file__).resolve().parents[2] / 'output' / 'analysis')
SRC=Path(os.environ.get('OECD_SOURCE', str((Path(__file__).resolve().parents[2] / 'data' / 'raw')/'OECD_income_saving_main_source.csv')))
for s in ('data','results','figures'): (ROOT/s).mkdir(exist_ok=True)
if SRC.exists():
    D=pd.read_csv(SRC,low_memory=False)
    D=D[(D['UNIT_MEASURE']=='XDC_HH') & D['MAIN_INCOME_SOURCE'].isin(['SW','SE']) & D['TRANSACTION'].isin(['B6G','B7G','B8G','D8','P41','D5','D61'])].copy()
    D['measure']=D['TRANSACTION'].astype(str)+'_'+D['ACCOUNTING_ENTRY'].astype(str)
    D['year']=D['TIME_PERIOD'].astype('Int64'); D['value']=pd.to_numeric(D['OBS_VALUE'],errors='coerce')
    assert not D.duplicated(['REF_AREA','year','MAIN_INCOME_SOURCE','measure']).any()
    P=D.pivot_table(index=['REF_AREA','year','MAIN_INCOME_SOURCE'],columns='measure',values='value',aggfunc='first').reset_index()
    P=P.rename(columns={'REF_AREA':'iso3','MAIN_INCOME_SOURCE':'income_source','B6G_B':'disposable_income','B7G_B':'adjusted_disposable_income','B8G_B':'recorded_gross_saving','D8_C':'pension_entitlement_adjustment','P41__Z':'actual_final_consumption','D61_D':'social_contributions_paid','D5_D':'income_taxes_paid'})
    P['source_label']=P['income_source'].map({'SW':'Wage and salary','SE':'Self-employment'})
    base=['adjusted_disposable_income','recorded_gross_saving','pension_entitlement_adjustment','actual_final_consumption','disposable_income']
    A=P.dropna(subset=base).copy()
    A=A[(A.disposable_income>0)&(A.actual_final_consumption>0)]
    A['identity_error']=A.adjusted_disposable_income+A.pension_entitlement_adjustment-A.actual_final_consumption-A.recorded_gross_saving
    assert A.identity_error.abs().max()<0.01
    # Final consumption P3 is recovered from the SNA identities, not labelled liquid consumption.
    A['final_consumption_implied']=A.disposable_income+A.pension_entitlement_adjustment-A.recorded_gross_saving
    A['income_minus_consumption']=A.disposable_income-A.final_consumption_implied
    A['gross_saving_rate']=A.recorded_gross_saving/A.disposable_income
    A['pension_adjustment_rate']=A.pension_entitlement_adjustment/A.disposable_income
    A['income_minus_consumption_rate']=A.income_minus_consumption/A.disposable_income
    A['consumption_to_income']=A.final_consumption_implied/A.disposable_income
    A['social_contributions_to_income']=A.social_contributions_paid/A.disposable_income
    A['taxes_to_income']=A.income_taxes_paid/A.disposable_income
    A['observed']=1
    A['OECD_metric']='XDC_HH (national currency per household)'
    # subset 2005 onward for tables; retain all available observations for extended series
else:
    A = pd.read_csv(ROOT/'data'/'oecd_income_source_accounts.csv')
A.to_csv(ROOT/'data'/'oecd_income_source_accounts.csv',index=False)
keys=['iso3','year']; pairs=A.pivot_table(index=keys,columns='income_source',values=['gross_saving_rate','income_minus_consumption_rate','pension_adjustment_rate','consumption_to_income','disposable_income'],aggfunc='first')
pairs.columns=[f'{m}_{g}' for m,g in pairs.columns]
pairs=pairs.reset_index().dropna(subset=['gross_saving_rate_SE','gross_saving_rate_SW'])
for v in ('gross_saving_rate','income_minus_consumption_rate','pension_adjustment_rate','consumption_to_income'):
 pairs[f'diff_SE_minus_SW_{v}']=pairs[f'{v}_SE']-pairs[f'{v}_SW']
pairs.to_csv(ROOT/'results'/'oecd_same_country_year_income_source_differences.csv',index=False)

# Simple descriptive estimates, not tests of self-employment causal effects.
summary=A.groupby('income_source').agg(n_group_years=('iso3','size'),n_countries=('iso3','nunique'),start=('year','min'),end=('year','max'),median_gross_saving=('gross_saving_rate','median'),median_pension_adjustment=('pension_adjustment_rate','median'),median_consumption_adj=('consumption_to_income','median'),median_unadjusted_margin=('income_minus_consumption_rate','median'),mean_unadjusted_margin=('income_minus_consumption_rate','mean')).reset_index()
summary.to_csv(ROOT/'results'/'oecd_income_source_summary.csv',index=False)

# Country-year difference per account: SE - SW; descriptive bootstrap by country for matched sample.
from numpy.random import default_rng
rng=default_rng(73151)
def cluster_ci(df,var,clusters='iso3',draws=1400):
 u=df[clusters].unique(); n=len(u)
 if n<2:return (np.nan,np.nan)
 grouped={x:df.loc[df[clusters]==x,var].to_numpy(dtype=float) for x in u}
 out=[]
 for _ in range(draws):
  sample=rng.choice(u,size=n,replace=True)
  vals=np.concatenate([grouped[x] for x in sample])
  out.append(np.nanmean(vals))
 return np.percentile(out,[2.5,97.5])
CI=[]
for var in ['gross_saving_rate','pension_adjustment_rate','income_minus_consumption_rate','consumption_to_income']:
 v=f'diff_SE_minus_SW_{var}'
 ci=cluster_ci(pairs,v)
 CI.append({'measure':var,'N_matched_country_year':len(pairs),'N_countries':pairs.iso3.nunique(),'mean_SE_minus_SW':pairs[v].mean(),'median_SE_minus_SW':pairs[v].median(),'bootstrap_lo':ci[0],'bootstrap_hi':ci[1]})
pd.DataFrame(CI).to_csv(ROOT/'results'/'matched_source_differences.csv',index=False)

# Accounting-calibrated policy frontier: each observation is a country-year-income-source
# representative account. lambda*consumption preserves baseline share, buffer is reserved.
# Contributions only from hypothesized reduction in expenditures and net resources, NOT observed cash.
rows=[]
for r in A.itertuples(index=False):
 Y=r.disposable_income; C=r.final_consumption_implied
 for consumption_floor in [0.90,0.95,1.00]:
  for reserve in [0.00,0.03,0.08]:
   for shock in [0.00,0.10,0.25]:
    available=Y*(1-shock)-consumption_floor*C-reserve*Y
    capacity=max(0.0,available)
    for rate in [0.01,0.03,0.05]:
     pay=rate*Y
     rows.append({'iso3':r.iso3,'year':r.year,'income_source':r.income_source,'consumption_floor':consumption_floor,'reserve_fraction':reserve,'income_shock':shock,'target_rate':rate,'income':Y,'consumption':C,'capacity_rate':capacity/Y,'capacity':capacity,'feasible_fixed':int(available>=pay),'contribution_gap_rate':max(0,pay-available)/Y,'flexible_payment_rate':min(capacity/Y,rate),'matched_employer_50pct_feasible':int(available>=.5*pay)})
S=pd.DataFrame(rows); S.to_csv(ROOT/'data'/'oecd_contribution_scenarios.csv',index=False)
T=S.groupby(['income_source','consumption_floor','reserve_fraction','income_shock','target_rate'],as_index=False).agg(n=('feasible_fixed','size'),countries=('iso3','nunique'),share_feasible=('feasible_fixed','mean'),mean_capacity_rate=('capacity_rate','mean'),mean_flexible_payment_rate=('flexible_payment_rate','mean'),mean_gap_rate=('contribution_gap_rate','mean'),matched_50pct_feasible=('matched_employer_50pct_feasible','mean'))
T.to_csv(ROOT/'results'/'contribution_scenarios_full_sensitivity.csv',index=False)
B=T[(T.consumption_floor==.95)&(T.reserve_fraction==.03)&(T.income_shock.isin([0,.1,.25]))].copy()
B.to_csv(ROOT/'results'/'contribution_baseline_and_stress.csv',index=False)

# Exact one-to-one source contrast within same country year to remove geographical/year sample differences
SQ=S[(S.consumption_floor==.95)&(S.reserve_fraction==.03)&(S.income_shock==0)&(S.target_rate==.03)][['iso3','year','income_source','feasible_fixed','capacity_rate','mean_gap_rate' if 'mean_gap_rate' in S else 'contribution_gap_rate']]
Z=SQ.pivot(index=['iso3','year'],columns='income_source',values=['feasible_fixed','capacity_rate','contribution_gap_rate']);Z.columns=[a+'_'+b for a,b in Z.columns];Z=Z.reset_index().dropna()
Z['feasibility_gap_SE_minus_SW']=Z.feasible_fixed_SE-Z.feasible_fixed_SW
Z.to_csv(ROOT/'results'/'paired_scenario_contrast.csv',index=False)

# Individual-level estimates provide contextual evidence, not a merged household panel.
F=ROOT/'results'/'findex_2024_individual_country_fixed_effects.csv'
if F.exists():
 ff=pd.read_csv(F); ff.to_csv(ROOT/'results'/'2024_individual_outcome_associations_reference.csv',index=False)

H = S[(S.consumption_floor==.95)&(S.reserve_fraction==.03)&(S.income_shock==0)&(S.target_rate==.03)].groupby(['iso3','income_source']).agg(feasible=('feasible_fixed','mean'),n=('iso3','size')).reset_index()
print('OBSERVED_PAIRS',len(pairs),'COUNTRIES',pairs.iso3.nunique())
print('FULL_ACCOUNT',len(A),'COUNTRIES',A.iso3.nunique(),'YEARS',A.year.min(),A.year.max());print(summary.to_string(index=False))
print('T02',pd.DataFrame(CI).to_string(index=False))
print('BASELINE',B.to_string(index=False))
print('COUNTRY_FEAS',H.to_string(index=False))
