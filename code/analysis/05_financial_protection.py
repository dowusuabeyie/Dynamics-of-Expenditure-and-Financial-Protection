from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from scipy.stats import t as tdist
BASE=(Path(__file__).resolve().parents[2] / 'output' / 'analysis');DATA=BASE/'data';RES=BASE/'results';FIG=BASE/'figures'
for d in [DATA,RES,FIG]:d.mkdir(parents=True,exist_ok=True)
ink='#172B3A';blue='#1B777E';orange='#BA6847';gray='#8A969E';pale='#DEE4E8'
regions=['Sub-Saharan Africa','South Asia','East Asia and Pacific','Europe and Central Asia','Latin America and Caribbean','North America']
f=pd.read_csv(DATA/'findex_all_adults.csv',low_memory=False)
f=f[f['year'].isin([2011,2014,2017,2021,2024]) & f['codewb'].notna() & f['regionwb24_hi'].notna()].copy()
for c in ['fiaccount.t.d','fin17a','account.t.d','fin17a.17a1.d','fin17f','fin19','fin38','fin24aP']:
 f[c]=pd.to_numeric(f[c],errors='coerce')
f['year']=f['year'].astype(int)
f=f.rename(columns={'codewb':'country_code','countrynewwb':'economy','fiaccount.t.d':'bank_account','fin17a':'bank_saving','fin17f':'saved_old_age','fin19':'regular_insurance_payment','fin38':'public_pension_receipt','fin24aP':'emergency_funds_possible'})
core=f[['country_code','economy','year','pop_adult','bank_account','bank_saving','saved_old_age','regular_insurance_payment','public_pension_receipt','emergency_funds_possible']].copy()
core.to_csv(DATA/'findex_country_wave_outcomes.csv',index=False)
ex=pd.read_csv(DATA/'icp_country_interval_composition.csv')
ex['period']=ex['period'].str.replace('–','-',regex=False)
# Findex wave pair exact match, avoids mixing 2017 releases.
frames=[]
for (a,b),e in ex.groupby(['baseline_year','end_year']):
 st=core[core.year==int(a)].set_index('country_code');ed=core[core.year==int(b)].set_index('country_code')
 v=e.merge(st[['bank_account','bank_saving','pop_adult']].add_suffix('_start'),left_on='country_code',right_index=True,how='left').merge(ed[['bank_account','bank_saving','pop_adult']].add_suffix('_end'),left_on='country_code',right_index=True,how='left')
 for metric in ['bank_account','bank_saving']:
  v['delta_'+metric+'_pp']=100*(v[metric+'_end']-v[metric+'_start'])
 v['delta_gap_pp']=v['delta_bank_account_pp']-v['delta_bank_saving_pp']
 v['gap_start_pp']=100*(v['bank_account_start']-v['bank_saving_start'])
 v['gap_end_pp']=100*(v['bank_account_end']-v['bank_saving_end'])
 v['years']=int(b)-int(a)
 frames.append(v)
j=pd.concat(frames,ignore_index=True)
# Calculate interval growth from source-aligned WDI observations.
verified=pd.read_csv(DATA/'wdi_indicators_2000_2024.csv')
wide=verified.pivot_table(index=['code','year'],columns='indicator_code',values='value').reset_index()
start=wide.rename(columns={'code':'country_code','year':'baseline_year'})
end=wide.rename(columns={'code':'country_code','year':'end_year'})
ctrl_codes={'NY.GDP.PCAP.KD':'gdp_constant_2015','NE.CON.PRVT.PC.KD':'consumption_constant_2015','SL.EMP.SELF.ZS':'selfemployment_pct'}
start=start.rename(columns={k:v+'_start' for k,v in ctrl_codes.items()})[['country_code','baseline_year']+[v+'_start' for v in ctrl_codes.values()]]
end=end.rename(columns={k:v+'_end' for k,v in ctrl_codes.items()})[['country_code','end_year']+[v+'_end' for v in ctrl_codes.values()]]
j=j.merge(start,on=['country_code','baseline_year'],how='left').merge(end,on=['country_code','end_year'],how='left')
for nm in ['gdp_constant_2015','consumption_constant_2015']:
 j['delta_log_'+nm]=np.log(j[nm+'_end']/j[nm+'_start'])
j['gdp_log_change']=j['delta_log_gdp_constant_2015']
j['delta_selfemployment_pp']=j.selfemployment_pct_end-j.selfemployment_pct_start
# No imputation in principal empirical sample.
j.to_csv(DATA/'icp_findex_matched_intervals.csv',index=False)
# audit country / overlap
cov=j.groupby(['period','region'],observed=True).agg(expenditure_countries=('country_code','size'),bank_saving_matched=('delta_bank_saving_pp','count'),bank_account_matched=('delta_bank_account_pp','count')).reset_index()
cov.to_csv(RES/'country_matching_coverage.csv',index=False)
# all-wave balanced 2011-2024 high-coverage sample
latest=core[core.year==2024]
balance=core.pivot(index='country_code',columns='year',values='bank_saving').dropna(subset=[2011,2014,2017,2021,2024])
balanced=core[core.country_code.isin(balance.index)]
trend=balanced.groupby('year').agg(n=('country_code','nunique'),mean_account=('bank_account','mean'),mean_bank_saving=('bank_saving','mean')).reset_index()
trend.to_csv(RES/'balanced_findex_2011_2024.csv',index=False)
# regional paired matched measures, t 95 country sampling intervals
records=[]
for (per,reg),g in j.groupby(['period','region'],observed=True):
 for var,lab in [('delta_bank_account_pp','Bank account ownership'),('delta_bank_saving_pp','Saving at a financial institution'),('delta_gap_pp','Account-saving gap')]:
  v=g[var].dropna().values; n=len(v)
  if not n:continue
  m=np.mean(v);se=np.std(v,ddof=1)/np.sqrt(n) if n>1 else np.nan
  ci=tdist.ppf(.975,n-1)*se if n>1 else np.nan
  records.append(dict(period=per,region=reg,outcome=lab,n=n,change_pp=m,se=se,lower=m-ci,upper=m+ci))
summ=pd.DataFrame(records);summ.to_csv(RES/'protection_transitions_region_period.csv',index=False)
# Annualised thresholds: 0.0025 Shannon units and 0.75 percentage points of saving.
def classification(g,h_th=.0025,s_th=.75):
 return np.select([(g.delta_H/g.interval_years>h_th)&(g.delta_bank_saving_pp/g.interval_years>s_th),(g.delta_H/g.interval_years>h_th)&(g.delta_bank_saving_pp/g.interval_years<=s_th),(g.delta_H/g.interval_years<=h_th)&(g.delta_bank_saving_pp/g.interval_years>s_th)],['A Diversification and saving','B Diversification without saving','C Saving without diversification'],default='D Neither threshold crossed')
class_data=j.dropna(subset=['delta_H','delta_bank_saving_pp']).copy()
class_data['path']=classification(class_data)
class_data.to_csv(DATA/'icp_findex_saving_pathways.csv',index=False)
paths=class_data.groupby(['period','region','path'],observed=True).size().rename('n').reset_index()
tot=class_data.groupby(['period','region']).size().rename('total').reset_index();paths=paths.merge(tot);paths['percent']=100*paths['n']/paths['total']
paths.to_csv(RES/'transition_paths_region.csv',index=False)
path_tot=class_data.groupby(['period','path']).size().rename('n').reset_index(); path_tot['share']=path_tot['n']/path_tot.groupby('period')['n'].transform('sum')
path_tot.to_csv(RES/'transition_paths_overall.csv',index=False)
sens=[]
for h in [.0,.0025,.005]:
 for p in [0,.75,1.25]:
  dd=class_data.copy();dd['path']=classification(dd,h_th=h,s_th=p)
  for (per,path),g in dd.groupby(['period','path']):sens.append(dict(period=per,diversity_threshold=h,saving_threshold_pp=p,path=path,n=len(g),sample_n=len(dd[dd.period==per])))
pd.DataFrame(sens).to_csv(RES/'path_threshold_sensitivity.csv',index=False)
# Paired panel path transition: restrict to countries with usable observations in both intervals.
pathwide=class_data.pivot_table(index='country_code',columns='period',values='path',aggfunc='first').dropna(subset=['2011-2017','2017-2021'])
pathwide.to_csv(DATA/'icp_findex_matched_pathways.csv')
pathmatrix=pd.crosstab(pathwide['2011-2017'],pathwide['2017-2021']);pathmatrix.to_csv(RES/'transition_path_matrix.csv')
# Reproduce the transition proportions in the exact same countries for both intervals.
class_bal=class_data[class_data.country_code.isin(pathwide.index)]
class_bal.groupby(['period','path']).size().rename('n').reset_index().to_csv(RES/'same_country_paths.csv',index=False)
# Robust country-clustered first-difference models: outcome pp per 0.1 Shannon change.
j['delta_H_01']=j.delta_H/.1
j['growth_10pp']=j.gdp_log_change/.1
j['consumption_growth_10pp']=j.delta_log_consumption_constant_2015/.1
j['delta_urban_pp']=j.delta_urban_pp_annual*j.interval_years
wdi=pd.read_csv(DATA/'wdi_indicators_2000_2024.csv')
# WDI self-employment and other controls may be introduced in later robustness; matched region and period are baseline.
models=[];fits={}
for outcome in ['delta_bank_saving_pp','delta_bank_account_pp','delta_gap_pp']:
 for spec,formula in [('bivariate',f'{outcome} ~ delta_H_01 + C(period)'),('adjusted',f'{outcome} ~ delta_H_01 + growth_10pp + delta_urban_pp + C(region) + C(period)'),('allocation',f'{outcome} ~ delta_H_01 + growth_10pp + delta_food_pp + C(region) + C(period)'),('economic_structure',f'{outcome} ~ delta_H_01 + growth_10pp + relative_price_basket + delta_selfemployment_pp + C(region) + C(period)'),('consumption_growth',f'{outcome} ~ delta_H_01 + consumption_growth_10pp + delta_urban_pp + C(region) + C(period)')]:
  dat=j[[outcome,'delta_H_01','growth_10pp','delta_urban_pp','delta_food_pp','relative_price_basket','delta_selfemployment_pp','consumption_growth_10pp','region','period','country_code']].dropna(subset=[x for x in ['delta_H_01',outcome]+(['growth_10pp','delta_urban_pp'] if spec=='adjusted' else ['growth_10pp','delta_food_pp'] if spec=='allocation' else ['growth_10pp','relative_price_basket','delta_selfemployment_pp'] if spec=='economic_structure' else ['consumption_growth_10pp','delta_urban_pp'] if spec=='consumption_growth' else [])])
  if dat.country_code.nunique()<35:continue
  mod=smf.ols(formula,data=dat).fit(cov_type='cluster',cov_kwds={'groups':dat.country_code})
  fits[(outcome,spec)]=(mod,dat)
  for term in (['delta_H_01'] if spec=='bivariate' else ['delta_H_01','consumption_growth_10pp' if spec=='consumption_growth' else 'growth_10pp']):
   ci=mod.conf_int().loc[term]
   models.append(dict(outcome=outcome,specification=spec,term=term,countries=dat.country_code.nunique(),country_periods=len(dat),coef=mod.params[term],se=mod.bse[term],p=mod.pvalues[term],lo=ci.iloc[0],hi=ci.iloc[1],r2=mod.rsquared))
mods=pd.DataFrame(models);mods.to_csv(RES/'country_interval_panel_regressions.csv',index=False)
# Period-specific correlation with logged income and region; estimates uncertain if few countries
periodfits=[]
for outcome in ['delta_bank_saving_pp','delta_bank_account_pp']:
 for period,g in j.groupby('period'):
  dd=g[['delta_H_01',outcome,'growth_10pp','country_code']].dropna()
  if len(dd)<20:continue
  mod=smf.ols(f'{outcome} ~ delta_H_01 + growth_10pp',dd).fit(cov_type='HC3')
  periodfits.append(dict(outcome=outcome,period=period,countries=len(dd),coef=mod.params['delta_H_01'],se=mod.bse['delta_H_01'],p=mod.pvalues['delta_H_01']))
pd.DataFrame(periodfits).to_csv(RES/'period_specific_slope.csv',index=False)
# Cross-wave old age and insurance ONLY 2024, comparison at fixed observed 2021 ICP profile.
ex21=pd.read_csv(DATA/'icp_expenditure_panel.csv')
ex21=ex21[(ex21.year==2021)&(ex21.vintage=='2021')][['country_code','H','D','real_gdp_pc','region','self_employment_share_employed_pct','Food and nonalcoholic beverages']]
# Use 2021 WDI constant-PPP GDP per capita.
wdigdp=wdi[(wdi['year']==2021) & (wdi['indicator_code']=='NY.GDP.PCAP.PP.KD')][['code','value']].rename(columns={'code':'country_code','value':'wdi_gdp_pc_ppp_2021'})
ex21=ex21.drop(columns=['real_gdp_pc']).merge(wdigdp,on='country_code',how='left')
c24=core[core.year==2024].merge(ex21,on='country_code',how='inner')
c24['real_gdp_pc']=c24['wdi_gdp_pc_ppp_2021']
c24['H_01']=c24.H/.1;c24['log_gdp']=np.log(c24.real_gdp_pc)
c24.to_csv(DATA/'findex_2024_icp_2021.csv',index=False)
cs=[]
for outcome in ['saved_old_age','regular_insurance_payment','public_pension_receipt']:
 for spec,formula in [('bivariate',f'{outcome} ~ H_01'),('adjusted',f'{outcome} ~ H_01 + log_gdp + C(region)'),('plus_employment',f'{outcome} ~ H_01 + log_gdp + self_employment_share_employed_pct + C(region)')]:
  vars=[outcome,'H_01','log_gdp','region','self_employment_share_employed_pct']
  subset=([outcome,'H_01'] if spec=='bivariate' else [outcome,'H_01','log_gdp','region'] if spec=='adjusted' else vars)
  dd=c24.dropna(subset=subset)
  if len(dd)<30:continue
  model=smf.ols(formula,dd).fit(cov_type='HC3')
  ci=model.conf_int().loc['H_01']
  cs.append(dict(outcome=outcome,spec=spec,countries=len(dd),coefficient_pp_per_01_H=100*model.params['H_01'],se_pp=100*model.bse['H_01'],p=model.pvalues['H_01'],ci_low_pp=100*ci.iloc[0],ci_high_pp=100*ci.iloc[1],r2=model.rsquared))
cs=pd.DataFrame(cs);cs.to_csv(RES/'2024_retirement_saving_insurance_cross_section.csv',index=False)
# ILO pension coverage dynamics 2019 - 2022 exact observed years, no interpolation.
ilo=pd.read_csv(DATA/'ilostat_country_year.csv')
ilorec=[]
for outcome in ['old_age_pension_receipt_pct','social_protection_coverage_pct']:
 piv=ilo.pivot_table(index='country_code',columns='year',values=outcome,aggfunc='first')
 eligible=piv.dropna(subset=[2019,2022])
 for c,r in eligible.iterrows():ilorec.append(dict(country_code=c,outcome=outcome,year_start=2019,year_end=2022,start=r[2019],end=r[2022],change_pp=r[2022]-r[2019]))
ilochange=pd.DataFrame(ilorec);ilochange.to_csv(DATA/'ilostat_pension_coverage_pairs.csv',index=False)
# Assoc ILO 2019-22 pension trend vs expenditure 2017-21 exploratory overlap
iloresults=[]
for outcome in ['old_age_pension_receipt_pct','social_protection_coverage_pct']:
 d=ilochange[ilochange.outcome==outcome].merge(j[j.period=='2017-2021'][['country_code','region','delta_H_01','growth_10pp']],on='country_code',how='inner')
 for spec,formula in [('bivariate','change_pp ~ delta_H_01'),('adjusted','change_pp ~ delta_H_01 + growth_10pp + C(region)')]:
  dd=d.dropna(subset=['change_pp','delta_H_01']+(['growth_10pp'] if spec=='adjusted' else []))
  if len(dd)<25:continue
  m=smf.ols(formula,data=dd).fit(cov_type='HC3');c=m.conf_int().loc['delta_H_01']
  iloresults.append(dict(outcome=outcome,spec=spec,n_countries=len(dd),coef=m.params['delta_H_01'],se=m.bse['delta_H_01'],p=m.pvalues['delta_H_01'],lo=c.iloc[0],hi=c.iloc[1]))
pd.DataFrame(iloresults).to_csv(RES/'ilostat_coverage_changes_association.csv',index=False)
print('COUNTRY PERIOD SAVING',j[['period','delta_bank_saving_pp','delta_bank_account_pp']].groupby('period').agg(['count','mean']).to_string())
print('BALANCED trend',trend.to_string(index=False))
print('PATHS',path_tot.to_string(index=False))
print('MODELS',mods.to_string(index=False))
print('CROSS',cs.to_string(index=False))
print('ILO PAIRED',ilochange.groupby('outcome').size().to_dict())
