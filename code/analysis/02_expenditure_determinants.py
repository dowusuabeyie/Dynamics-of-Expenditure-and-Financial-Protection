"""Multi-period determinants of expenditure reallocation, source-vintage-consistent ICP.
Inputs: observed ICP interval changes (two releases), WDI year mapping.
Inference: country-clustered, exploratory observational models; no annual interpolation.
"""
from pathlib import Path
import numpy as np, pandas as pd
import statsmodels.formula.api as smf
import statsmodels.api as sm
from statsmodels.stats.multitest import multipletests
from scipy.stats import t as tdist
P=(Path(__file__).resolve().parents[2] / 'output' / 'analysis')
PREV=(Path(__file__).resolve().parents[2] / 'output' / 'analysis')
D=P/'data';R=P/'results';F=P/'figures'
for p in [D,R,F]:p.mkdir(exist_ok=True,parents=True)
COL={'ink':'#172B3A','teal':'#1B777E','rust':'#BA6847','gray':'#8A969E','light':'#DEE4E8','blue':'#536D91'}
def fit(formula,d,kind='ols'):
 if kind=='ols':m=smf.ols(formula,data=d).fit(cov_type='cluster',cov_kwds={'groups':d.country_code})
 elif kind=='poisson':m=smf.glm(formula,data=d,family=sm.families.Poisson()).fit(cov_type='cluster',cov_kwds={'groups':d.country_code})
 else:raise ValueError(kind)
 return m
def cstats(m,term):
 if term not in m.params:return dict(b=np.nan,se=np.nan,lo=np.nan,hi=np.nan,p=np.nan)
 ci=m.conf_int().loc[term];return dict(b=m.params[term],se=m.bse[term],lo=ci[0],hi=ci[1],p=m.pvalues[term])
W=pd.read_csv(D/'wdi_indicators_2000_2024.csv')
W=W.dropna(subset=['code','year','indicator_code','value'])
W=W.pivot_table(index=['code','year'],columns='indicator_code',values='value',aggfunc='first').reset_index()
wmap={(x.code,int(x.year)):x for x in W.itertuples(index=False)}
# Use a column-name keyed frame, not ordinal positions or guessed data years.
W=W.set_index(['code','year'])
def v(code,year,indicator):
 try:return float(W.loc[(code,year),indicator])
 except (KeyError,ValueError,TypeError):return np.nan
def near(code,year,indicator,radius=2):
 opts=[(abs(yy-year),yy,v(code,yy,indicator)) for yy in range(year-radius,year+radius+1)]
 opts=[x for x in opts if np.isfinite(x[2])]
 if not opts:return (np.nan,np.nan)
 _,yy,val=sorted(opts,key=lambda x:(x[0],x[1]))[0]
 return val,yy
x=pd.read_csv(PREV/'data/icp_country_interval_composition.csv')
x['food_change_ann_pp']=x.delta_food_pp/x.interval_years
x['realloc_ann_pp']=x.R_pct/x.interval_years
x['ann_abs_food']=x.food_change_ann_pp.abs()
x['ann_abs_price']=x.relative_price_basket.abs()
panel=pd.read_csv(PREV/'data/icp_expenditure_panel.csv')
# Pre/post levels must match the exact ICP source publication used in each interval.
rows=[]
for a in x.itertuples(index=False):
 t0=int(a.baseline_year);t1=int(a.end_year);cd=a.country_code;n=t1-t0
 def annlog(ind):
  p0=v(cd,t0,ind);p1=v(cd,t1,ind)
  return np.log(p1/p0)/n if np.isfinite(p0) and np.isfinite(p1) and p0>0 and p1>0 else np.nan
 def delta(ind):
  p0=v(cd,t0,ind);p1=v(cd,t1,ind)
  return (p1-p0)/n if np.isfinite(p0) and np.isfinite(p1) else np.nan
 ini0=panel[(panel.country_code==cd)&(panel.year==t0)&(panel.vintage==a.vintage)]
 init=float(ini0.iloc[0]['Food and nonalcoholic beverages']) if len(ini0)==1 else np.nan
 cg0,cgy0=near(cd,t0,'SI.POV.GINI',2);cg1,cgy1=near(cd,t1,'SI.POV.GINI',2)
 r=dict(country_code=cd,period=a.period,
  gdp_gr=annlog('NY.GDP.PCAP.KD'),real_cons_gr=annlog('NE.CON.PRVT.PC.KD'),
  income_level=np.log(v(cd,t0,'NY.GDP.PCAP.KD')) if v(cd,t0,'NY.GDP.PCAP.KD')>0 else np.nan,
  selfemp_dpp=delta('SL.EMP.SELF.ZS'), selfemp_start=v(cd,t0,'SL.EMP.SELF.ZS'),
  agrshare_dpp=delta('NV.AGR.TOTL.ZS'),urban_dpp=delta('SP.URB.TOTL.IN.ZS'),
  gini_start_observed=v(cd,t0,'SI.POV.GINI'),gini_end_observed=v(cd,t1,'SI.POV.GINI'),
  gini_start_nearest=cg0,gini_end_nearest=cg1,gini_start_year=cgy0,gini_end_year=cgy1,
  gini_dpp=(cg1-cg0)/n if np.isfinite(cg0) and np.isfinite(cg1) and cgy1>cgy0 else np.nan,
  food_share_start=init)
 rows.append(r)
merge=pd.DataFrame(rows)
x=x.merge(merge,on=['country_code','period'],validate='one_to_one')
q=pd.read_csv(PREV/'results/country_historical_budget_priority_rank_changes.csv')
q=q[q.resolution.eq('seven_reported')][['country_code','period','reversed_pairs','kendall_tau']]
x=x.merge(q,on=['country_code','period'],validate='one_to_one')
x['reversals_ann']=x.reversed_pairs/x.interval_years
x['price_bp']=x.relative_price_basket
# Construct the country-interval model data.
x.to_csv(D/'icp_country_interval_macro.csv',index=False)
# Data coverage tables
varcols=['gdp_gr','real_cons_gr','selfemp_dpp','agrshare_dpp','urban_dpp','gini_start_observed','gini_end_observed','gini_dpp']
cov=[]
for per,g in x.groupby('period'):
 for c in varcols:cov.append(dict(period=per,variable=c,n_obs=g[c].notna().sum(),countries=g.loc[g[c].notna(),'country_code'].nunique()))
pd.DataFrame(cov).to_csv(R/'data_coverage_by_interval.csv',index=False)
# Annualization: all change variables divided by interval in years.
# Core broad analysis country-clustered and year + region fixed effects, specified before observing results
base='C(period)+C(region)'
Xcore='gdp_gr+relative_price_basket+urban_dpp+selfemp_dpp+'
Y={'Food share (pp/year)':'food_change_ann_pp','Shannon diversity (index/year)':'annual_delta_H','Reallocation (pp/year)':'realloc_ann_pp','Category rank reversals (count/year)':'reversals_ann'}
results=[];models={}
for label,y in Y.items():
 specs={'GDP':f'{y} ~ gdp_gr+{base}',
        'GDP + prices':f'{y} ~ gdp_gr+relative_price_basket+{base}',
        'Economic structure':f'{y} ~ '+Xcore+base,
        'Household consumption':f'{y} ~ real_cons_gr+relative_price_basket+urban_dpp+selfemp_dpp+{base}',
        'Income level':f'{y} ~ gdp_gr+income_level+relative_price_basket+urban_dpp+selfemp_dpp+{base}',
        'GDP period interaction':f'{y} ~ gdp_gr*C(period)+relative_price_basket+urban_dpp+selfemp_dpp+C(region)'}
 for sn,form in specs.items():
  need=['gdp_gr'] if 'GDP'==sn else ([])
  d=x.dropna(subset=[c for c in ['gdp_gr','relative_price_basket','urban_dpp','selfemp_dpp'] if c in form]).copy()
  if 'real_cons_gr' in form:d=d.dropna(subset=['real_cons_gr'])
  if 'income_level' in form:d=d.dropna(subset=['income_level'])
  m=fit(form,d);models[(label,sn)]=(m,d)
  for term in ['gdp_gr','real_cons_gr','relative_price_basket','urban_dpp','selfemp_dpp','income_level','gdp_gr:C(period)[T.2017–2021]']:
   if term not in m.params:continue
   results.append(dict(outcome=label,model=sn,term=term,n=len(d),countries=d.country_code.nunique(),r2=m.rsquared,**cstats(m,term)))
pd.DataFrame(results).to_csv(R/'economic_determinants_main_models.csv',index=False)
# Category log-ratio panel full 7 outcomes, sample of GDP + own relative price + urbanization + self employment.
cat_names=['Alcohol_tobacco','Clothing','Furnishings','Transport','Communication','Restaurants','Other']
cat_labels=['Alcohol and tobacco','Clothing and footwear','Furnishings','Transport','Communication','Restaurants and hotels','Remaining consumption']
cat_rows=[]
for nm,lab in zip(cat_names,cat_labels):
 price='rp_'+nm if nm!='Other' else 'relative_price_basket'
 y='dlr_'+nm
 form=f'{y} ~ gdp_gr+{price}+urban_dpp+selfemp_dpp+{base}'
 d=x.dropna(subset=[y,'gdp_gr',price,'urban_dpp','selfemp_dpp']).copy()
 m=fit(form,d)
 for term in ['gdp_gr',price,'urban_dpp','selfemp_dpp']:
  cat_rows.append(dict(category=lab,price_variable=price,term=term,n=len(d),countries=d.country_code.nunique(),r2=m.rsquared,**cstats(m,term)))
catdf=pd.DataFrame(cat_rows)
for group,mask in [('income',catdf.term.eq('gdp_gr')),('price',catdf.term.eq(catdf.price_variable))]:
 catdf.loc[mask,'bh_q']=multipletests(catdf.loc[mask,'p'],method='fdr_bh')[1]
catdf.to_csv(R/'category_logratio_models.csv',index=False)
# Period-specific growth and true within-country year/period fixed effects in difference of annualized changes
per_results=[]
for ylab,y in Y.items():
 d=x.dropna(subset=['gdp_gr','relative_price_basket','urban_dpp','selfemp_dpp',y])
 for per,g in d.groupby('period'):
  m=fit(f'{y} ~ gdp_gr+relative_price_basket+urban_dpp+selfemp_dpp+C(region)',g)
  per_results.append(dict(outcome=ylab,period=per,n=len(g),countries=g.country_code.nunique(),term='gdp_gr',**cstats(m,'gdp_gr')))
 # test equality of periods (interaction)
 m,dd=models[(ylab,'GDP period interaction')]
 key='gdp_gr:C(period)[T.2017–2021]'
 per_results.append(dict(outcome=ylab,period='Difference in GDP slopes',n=len(dd),countries=dd.country_code.nunique(),term='interaction',**cstats(m,key)))
pd.DataFrame(per_results).to_csv(R/'period_specific_coefficients.csv',index=False)
# Country fixed-effects on repeated country intervals: time-varying determinants with year interval indicator
country_fe=[]
for ylab,y in Y.items():
 d=x.dropna(subset=['gdp_gr','relative_price_basket','urban_dpp','selfemp_dpp',y])
 m=fit(f'{y} ~ gdp_gr+relative_price_basket+urban_dpp+selfemp_dpp+C(period)+C(country_code)',d)
 for t in ['gdp_gr','relative_price_basket','urban_dpp','selfemp_dpp']:
  country_fe.append(dict(outcome=ylab,n=len(d),countries=d.country_code.nunique(),r2=m.rsquared,term=t,**cstats(m,t)))
pd.DataFrame(country_fe).to_csv(R/'country_fixed_effects_changes.csv',index=False)
# Robustness: reallocation skew; influential observations; household consumption; inequality restricted sub-sample
rob=[]
for ylab,y in Y.items():
 baseform=f'{y} ~ gdp_gr+relative_price_basket+urban_dpp+selfemp_dpp+{base}'
 full=x.dropna(subset=['gdp_gr','relative_price_basket','urban_dpp','selfemp_dpp',y]); subsets={
  'Full observed':full,
  'Exclude upper/lower 2.5% outcome':full[full[y].between(*full[y].quantile([.025,.975]))],
  'Exclude upper/lower 2.5% income growth':full[full.gdp_gr.between(*full.gdp_gr.quantile([.025,.975]))],
  'Observed Gini both endpoints':full[full.gini_start_observed.notna()&full.gini_end_observed.notna()],
  'Exclude 2021 pandemic interval':full[full.period=='2011–2017'],
 }
 for nm,dd in subsets.items():
  form=baseform.replace('+C(period)','') if nm=='Exclude 2021 pandemic interval' else baseform
  if nm=='Observed Gini both endpoints': form=form+'+gini_dpp';dd=dd.dropna(subset=['gini_dpp'])
  if len(dd)<35:continue
  try: m=fit(form,dd)
  except Exception as e: print('model issue',nm,ylab,str(e),flush=True);continue
  rob.append(dict(outcome=ylab,scenario=nm,n=len(dd),countries=dd.country_code.nunique(),term='gdp_gr',**cstats(m,'gdp_gr')))
pd.DataFrame(rob).to_csv(R/'influence_and_inequality_robustness.csv',index=False)
# Baseline inequality concentration and regression; samples equal for comparison
inequality=[]
for ylab,y in [('Food share (pp/year)','food_change_ann_pp'),('Shannon diversity (index/year)','annual_delta_H'),('Reallocation (pp/year)','realloc_ann_pp')]:
 dd=x.dropna(subset=[y,'gdp_gr','relative_price_basket','selfemp_dpp','urban_dpp','gini_dpp'])
 for vlabel,form in [('Without Gini',f'{y} ~ gdp_gr+relative_price_basket+urban_dpp+selfemp_dpp+{base}'),('With Gini change',f'{y} ~ gdp_gr+relative_price_basket+urban_dpp+selfemp_dpp+gini_dpp+{base}')]:
  m=fit(form,dd)
  for t in ['gdp_gr','gini_dpp']:
   if t in m.params:inequality.append(dict(outcome=ylab,spec=vlabel,term=t,n=len(dd),countries=dd.country_code.nunique(),**cstats(m,t)))
pd.DataFrame(inequality).to_csv(R/'inequality_restricted_sample.csv',index=False)
# Conditional region-year means for diversification and food from region×period model (economic structures controlled)
regout=[]
for ylab,y in [('Food share (pp/year)','food_change_ann_pp'),('Shannon diversity (index/year)','annual_delta_H')]:
 dd=x.dropna(subset=[y,'gdp_gr','relative_price_basket','urban_dpp','selfemp_dpp']).copy()
 form=f'{y} ~ gdp_gr+relative_price_basket+urban_dpp+selfemp_dpp+C(region)*C(period)'
 mm=fit(form,dd)
 means={z:dd[z].mean() for z in ['gdp_gr','relative_price_basket','urban_dpp','selfemp_dpp']}
 for region in sorted(dd.region.unique()):
  for per in ['2011–2017','2017–2021']:
   dref=pd.DataFrame([{**means,'region':region,'period':per}]);pred=mm.get_prediction(dref).summary_frame(alpha=.05).iloc[0]
   obs=dd[(dd.region==region)&(dd.period==per)]
   regout.append(dict(outcome=ylab,region=region,period=per,n_country=len(obs),observed=obs[y].mean(),adjusted=float(pred['mean']),ci_low=float(pred['mean_ci_lower']),ci_high=float(pred['mean_ci_upper'])))
pd.DataFrame(regout).to_csv(R/'region_period_standardized_changes.csv',index=False)
# Country paired-period acceleration in each outcome, periods have different durations, already annualized
long=x.pivot(index='country_code',columns='period',values=['annual_delta_H','food_change_ann_pp','realloc_ann_pp','gdp_gr','relative_price_basket']).dropna(subset=[('annual_delta_H','2011–2017'),('annual_delta_H','2017–2021')])
acc=[]
for country,row in long.iterrows():
 q=x[x.country_code==country].iloc[0]
 d={'country_code':country,'region':q.region}
 for c in ['annual_delta_H','food_change_ann_pp','realloc_ann_pp','gdp_gr','relative_price_basket']:
  d['shift_'+c]=(row[(c,'2017–2021')]-row[(c,'2011–2017')]) if (c,'2017–2021') in row and (c,'2011–2017') in row else np.nan
 acc.append(d)
acc=pd.DataFrame(acc);acc.to_csv(R/'country_changes_in_interval_trends.csv',index=False)
country_export=x[['country_code','country_name','region','period','gdp_gr','real_cons_gr','relative_price_basket','selfemp_dpp','urban_dpp','agrshare_dpp','gini_dpp','food_change_ann_pp','annual_delta_H','realloc_ann_pp','reversals_ann','reversed_pairs']].copy()
country_export.to_csv(R/'country_interval_model_data.csv',index=False)
# Region descriptives and uncertainty on paired countries (not household sampling error)
regional=x.groupby(['region','period']).agg(n=('country_code','nunique'),food_change_pp=('delta_food_pp','mean'),shannon_change=('delta_H','mean'),total_reallocation_pp=('R_pct','mean'),rank_reversals=('reversed_pairs','mean'),income_growth=('gdp_gr','mean'),selfemployment_change=('selfemp_dpp','mean')).reset_index()
regional.to_csv(R/'region_period_observed_summaries.csv',index=False)
# Document WDI source-year alignment.
with open(R/'wdi_year_mapping.md','w') as fp:
 fp.write('The earlier WDI extraction mapped year values by the ordinal position of non-empty cells. The corrected WDI extraction reads the actual year heading and cell coordinates, restoring GDP per-capita data for 145 of 146 ICP countries. Earlier GDP-dependent regression tables must not be combined with this release. All new results use corrected source data.\n')
res = pd.read_csv(R/'economic_determinants_main_models.csv')
inc = catdf[catdf.term.eq('gdp_gr')].sort_values('b')
# Model text summary for reproducibility
with open(R/'model_summaries.txt','w') as fp:
 for (lab,spec),(m,d) in models.items():
  if spec in ['GDP','Economic structure','Household consumption','GDP period interaction']:
   fp.write('\n'+lab+' / '+spec+'; n='+str(len(d))+'; countries='+str(d.country_code.nunique())+'; R2='+str(round(m.rsquared,4))+'\n'+m.summary().as_text()+'\n')
print('Completed',P)
print('MODEL MAIN')
print(res[(res.model=='Economic structure')&res.term.isin(['gdp_gr','relative_price_basket','selfemp_dpp'])][['outcome','term','countries','b','se','p']].to_string(index=False))
print('category growth')
print(inc[['category','b','se','p','bh_q']].to_string(index=False))
print('DIFFERENCES')
print(pd.read_csv(R/'period_specific_coefficients.csv').to_string(index=False))
