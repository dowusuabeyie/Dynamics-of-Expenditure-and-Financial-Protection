"""Construct manuscript figure inputs from calculated results and audit agreement."""
from pathlib import Path
import numpy as np
import pandas as pd
import shutil

ROOT = Path(__file__).resolve().parents[2]
REF = ROOT / 'output/figure_data'
WORK = ROOT / 'output/analysis'
CHECK = ROOT / 'output/checks'
OUT = ROOT / 'output/replication/figure_data'
OUT.mkdir(parents=True, exist_ok=True)
CHECK.mkdir(parents=True, exist_ok=True)
regions = dict(zip(['Sub-Saharan Africa','South Asia','East Asia and Pacific','Europe and Central Asia','Latin America and Caribbean','North America'], ['SSA','SA','EAP','ECA','LAC','NA']))
source_labels = {'SE':'Self-employment','SW':'Wage and salary'}
report = []

def read(name, folder='results'):
    return pd.read_csv(WORK / folder / (name + '.csv'), keep_default_na=False, na_values=[''])

def saved(name):
    return pd.read_csv(REF / name, keep_default_na=False, na_values=[''])

def emit(name, frame, keys, source, decimals=None, atol=1e-7):
    """Align estimates with reference data and record numerical differences."""
    ref = saved(name)
    frame = frame[ref.columns].copy()
    if decimals:
        for col, n in decimals.items():
            frame[col] = frame[col].round(n)
    differences, issues = [], []
    aligned = ref[keys].merge(frame, on=keys, how='left', validate='one_to_one', indicator=True)
    if len(frame) != len(ref) or not aligned['_merge'].eq('both').all():
        issues.append('Row keys or coverage differ')
    else:
        frame = aligned[ref.columns]
        for c in ref.columns:
            if c in keys:
                continue
            if pd.api.types.is_numeric_dtype(ref[c]):
                a, b = pd.to_numeric(frame[c]), pd.to_numeric(ref[c])
                diff = (a-b).abs().max()
                differences.append(float(diff) if pd.notna(diff) else 0.)
                if not np.allclose(a,b,atol=atol,rtol=1e-9,equal_nan=True):
                    issues.append(f'{c}: max difference {diff:g}')
            elif not frame[c].fillna('').eq(ref[c].fillna('')).all():
                issues.append(f'{c}: labels differ')
    frame.to_csv(OUT/name,index=False)
    report.append(dict(file=name,status='differs' if issues else 'matched',source=source,rows=len(frame),maximum_absolute_difference=max(differences,default=0),detail='; '.join(issues)))

def attempt(name, fn, keys, source, decimals=None, atol=1e-7):
    emit(name,fn(),keys,source,decimals,atol)

# Figures 1–3: ICP expenditure panel and verified regional changes.
regional = pd.read_csv(CHECK/'regional_expenditure_shares.csv',keep_default_na=False)
changes = pd.read_csv(CHECK/'country_annual_diversity_changes.csv',keep_default_na=False)
attempt('Fig_1_regional_mean_shares.csv',lambda:regional,['region_code','period','year','category'],'ICP panel',{'mean_share_pct':8})
def regional_diversity():
    z=changes.melt(id_vars=['region','region_code','period'],value_vars=['annual_change_shannon','annual_change_gini_simpson'],var_name='metric',value_name='change')
    z['metric']=z.metric.map({'annual_change_shannon':'Shannon diversity','annual_change_gini_simpson':'Gini-Simpson diversity'})
    q=z.groupby(['region','region_code','period','metric'],as_index=False).change.agg(['size','mean','sem']).reset_index().rename(columns={'size':'n_economies','mean':'mean_annual_change'})
    q['ci_low']=q.mean_annual_change-1.96*q['sem'];q['ci_high']=q.mean_annual_change+1.96*q['sem'];return q
attempt('Fig_2_regional_mean_annual_diversity_changes.csv',regional_diversity,['region_code','period','metric'],'ICP annual diversity changes')
def decomposition():
    p=pd.read_csv(CHECK/'icp_expenditure_panel.csv',keep_default_na=False);f=p['Food and nonalcoholic beverages']/100
    p['Food/non-food balance']=-f*np.log(f)-(1-f)*np.log(1-f);p['Non-food expenditure']=p.H-p['Food/non-food balance'];p['Total Shannon change']=p.H
    rows=[]
    for vin,start,end in [('2017old',2011,2017),('2021',2017,2021)]:
        q=p[p.vintage.eq(vin)].groupby(['region','year'])[['Food/non-food balance','Non-food expenditure','Total Shannon change']].mean().unstack('year')
        for rg in q.index:
            n=p[(p.vintage==vin)&(p.year==start)&(p.region==rg)].country_code.nunique()
            for c in ['Food/non-food balance','Non-food expenditure','Total Shannon change']:
                v=round(q.loc[rg,(c,end)]-q.loc[rg,(c,start)],4)
                rows.append(dict(region_code=regions[rg],period=f'{start}–{end}',component=c,change_total=v,annual_change=v/(end-start),n_economies=n,years_in_interval=end-start))
    return pd.DataFrame(rows)
attempt('Fig_3_shannon_decomposition_annual_changes.csv',decomposition,['region_code','period','component'],'ICP Shannon decomposition (four decimal manuscript precision)')
# Figure 4: fixed-effect estimates, rounded to manuscript table precision.
attempt('Fig_4_expenditure_elasticities.csv',lambda:read('expenditure_hierarchies_pooled_fixed_effects').rename(columns={'expenditure_elasticity':'estimate','n_countries':'countries'}),['category'],'GCD fixed-effect expenditure elasticities',dict(estimate=3,se=3,ci_low=3,ci_high=3))
def ranks():
    q=read('complete_country_hierarchies').sort_values(['category','rank','code']).copy();q['point_id']=q.groupby('category').cumcount()+1;return q
# Point IDs are display indices only; recreate the original ordering by category and rank.
def rank_points():
    q=ranks()[['category','rank','point_id']]
    return q
attempt('Fig_5_country_rank_dispersion.csv',rank_points,['category','point_id'],'GCD complete-country elasticity rankings')
attempt('Fig_5_median_ranks.csv',lambda:ranks().groupby('category',as_index=False)['rank'].median().rename(columns={'rank':'median_rank'}),['category'],'GCD median country ranks')
def dispersion():
    q=read('regional_cross_country_compositional_dispersion').rename(columns={'region':'region_name','n':'economies','bootstrap_lower':'ci_low','bootstrap_upper':'ci_high'});q['region_code']=q.region_name.map(regions);return q
attempt('Fig_6_dispersion_changes.csv',dispersion,['region_code','period'],'Aitchison dispersion and paired bootstrap',dict(change=3,ci_low=3,ci_high=3))
attempt('Fig_7_balanced_country_summary.csv',lambda:read('balanced_findex_2011_2024').rename(columns={'mean_account':'bank_account','mean_bank_saving':'bank_saving'}),['year'],'Balanced 71-economy Findex panel')
def transitions():
    q=read('observed_pathway_transition_matrix');q.columns=['row_state']+[c[0] for c in q.columns[1:]];q.row_state=q.row_state.str[0];return q
attempt('Fig_8_pathway_transition_matrix.csv',transitions,['row_state'],'Matched 94-economy pathway matrix')
def quintiles():
    if (ROOT/'data/raw/WLD_2024_FINDEX_v02_M_CSV.zip').is_file():
        q=read('findex_2024_country_equal_quintile_means')
    else:
        # The released country-level weighted means suffice for reproducing this aggregation.
        q=saved('Fig_9_country_quintile_weighted_means.csv').groupby(['outcome','income_quintile'],as_index=False).agg(n_countries=('country_code','nunique'),mean_pct=('country_weighted_pct','mean'),sd_cross_country=('country_weighted_pct','std'))
    q['se_pct']=q.sd_cross_country/np.sqrt(q.n_countries);q['ci_low']=q.mean_pct-1.96*q.se_pct;q['ci_high']=q.mean_pct+1.96*q.se_pct;return q
attempt('Fig_9_summary.csv',quintiles,['outcome','income_quintile'],'Microdata estimates' if (ROOT/'data/raw/WLD_2024_FINDEX_v02_M_CSV.zip').is_file() else 'Aggregation of survey-weighted country-quintile means')
def resilience():
    if not (ROOT/'data/raw/WLD_2024_FINDEX_v02_M_CSV.zip').is_file():raise FileNotFoundError('Provider microdata required for new resilience estimates')
    q=read('findex_2024_resilience_associations');q=q[q.term.isin(['resil_2','resil_3','resil_4'])].copy();q['outcome']=q.outcome.replace({'Insurance regular payments':'Regular insurance payments'});q['resource_category']=q.term.map({'resil_2':'One month','resil_3':'Two months','resil_4':'Over two months'});return q
if (ROOT/'data/raw/WLD_2024_FINDEX_v02_M_CSV.zip').is_file():
    attempt('Fig_10_resilience_associations.csv',resilience,['outcome','term'],'Weighted Findex resilience regressions')
else:
    name='Fig_10_resilience_associations.csv'
    shutil.copy2(REF/name,OUT/name)
    report.append(dict(file=name,status='reference estimates',source='Reference aggregate Findex coefficients',rows=len(saved(name)),maximum_absolute_difference=np.nan,detail='Provider microdata not supplied'))
def contribution():
    q=read('contribution_scenarios_full_sensitivity');q=q[np.isclose(q.reserve_fraction,.03)&np.isclose(q.target_rate,.03)].copy();q['income_group']=q.income_source.map(source_labels);q['consumption_floor_pct']=100*q.consumption_floor;q['income_reduction_pct']=100*q.income_shock;q['feasibility_pct']=100*q.share_feasible;return q
attempt('Fig_11_contribution_scenarios.csv',contribution,['income_source','consumption_floor_pct','income_reduction_pct'],'OECD contribution feasibility scenarios')
# Figure C.1: use the same country-pair calculations as the manuscript regression.
q=read('country_pair_hierarchy_distances')
q['region_relation']=np.where(q.same_region.eq(1),'Same region','Different regions')
q=q.rename(columns={'difference_log_expenditure':'abs_diff_log_exp_pc','distance':'euclidean_rank_distance'})
name='Fig_C_1_pairwise_hierarchy_data.csv'
cols=list(saved(name).columns)
q=q[cols]
r=saved(name)
order=['abs_diff_log_exp_pc','euclidean_rank_distance','region_relation']
a=q.sort_values(order).reset_index(drop=True);b=r.sort_values(order).reset_index(drop=True)
match=len(a)==len(b) and a.region_relation.eq(b.region_relation).all() and np.allclose(a.iloc[:,:2],b.iloc[:,:2],rtol=1e-8,atol=1e-7)
q.to_csv(OUT/name,index=False)
report.append(dict(file=name,status='matched' if match else 'differs',source='GCD pairwise rank distances',rows=len(q),maximum_absolute_difference=np.nan,detail='' if match else 'Reference point distribution differs from estimated country-pair distances'))
def reversals():
    q=read('country_historical_budget_priority_rank_changes');q=q[q.resolution=='seven_reported'].copy();q['region_code']=q.region.map(regions);return q.rename(columns={'region':'region_name'})
attempt('Fig_D_1_country_rank_reversals.csv',reversals,['country_code','period'],'Seven-category ICP rank reversals')
def source_series():
    q=read('oecd_income_source_accounts','data');q['source']=q.income_source.map(source_labels);q['value_pct']=100*q.income_minus_consumption_rate;return q
attempt('Fig_F_1_country_source_series.csv',source_series,['iso3','year','source'],'OECD household income and consumption accounts')
def risk():
    q=read('risk_scenarios_main');q['panel']=q.income_source.map(source_labels);q['assumed_earnings_cv_pct']=100*q.assumed_earnings_cv;q=q.melt(id_vars=['panel','assumed_earnings_cv_pct'],value_vars=['flat_probability','proportional_probability'],var_name='payment_type',value_name='probability_pct');q.payment_type=q.payment_type.map({'flat_probability':'Flat contribution','proportional_probability':'Income-proportional'});q.probability_pct*=100;return q
attempt('Fig_F_2_risk_probabilities.csv',risk,['panel','assumed_earnings_cv_pct','payment_type'],'OECD lognormal income risk scenarios')
pd.DataFrame(report).to_csv(CHECK/'figure_input_comparison.csv',index=False)
print(pd.DataFrame(report)[['file','status','detail']].to_string(index=False))
