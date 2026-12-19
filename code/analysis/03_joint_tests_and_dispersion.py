"""Joint expenditure-system inference, temporal stability and regional convergence.
Original data are unchanged; every bootstrap resamples countries within region and source interval.
"""
from pathlib import Path
import numpy as np,pandas as pd
import statsmodels.formula.api as smf
from scipy.stats import t as tdist
P=(Path(__file__).resolve().parents[2] / 'output' / 'analysis');R=P/'results';F=P/'figures';D=P/'data'
Q=(Path(__file__).resolve().parents[2] / 'output' / 'analysis')
clr=['#172B3A','#1B777E','#BA6847','#8A969E','#DEE4E8','#536D91']
x=pd.read_csv(D/'icp_country_interval_macro.csv')
# Test joint conditional GDP effects for 7 category-to-food ratios.
nms=['Alcohol_tobacco','Clothing','Furnishings','Transport','Communication','Restaurants','Other']
ids=['Alcohol and tobacco','Clothing','Furnishings','Transport','Communication','Restaurants','Remaining consumption']
long=[]
for nm,lab in zip(nms,ids):
 t=x[['country_code','region','period','gdp_gr','selfemp_dpp','urban_dpp','dlr_'+nm,'rp_'+nm if nm!='Other' else 'relative_price_basket']].copy()
 t=t.rename(columns={'dlr_'+nm:'dlog_share_ratio',('rp_'+nm if nm!='Other' else 'relative_price_basket'):'price_change'})
 t['category']=lab
 long.append(t)
d=pd.concat(long,ignore_index=True).dropna().copy()
form='dlog_share_ratio ~ 0+C(category)+C(category):gdp_gr+C(category):price_change+C(category):urban_dpp+C(category):selfemp_dpp+C(category):C(region)+C(category):C(period)'
m=smf.ols(form,d).fit(cov_type='cluster',cov_kwds={'groups':d.country_code})
par=list(m.params.index)
terms=[t for t in par if ':gdp_gr' in t]
L=np.zeros((len(terms),len(par)))
for j,t in enumerate(terms):L[j,par.index(t)]=1
w=m.wald_test(L,scalar=True)
# Null of zero slopes for *all* categories, robust country-clustered Wald chi-square.
pd.DataFrame([{'test':'Joint GDP response of seven category-to-food log ratios','n_eq_obs':len(d),'countries':d.country_code.nunique(),'n_categories':len(terms),'wald_chi2':float(w.statistic),'df':len(terms),'p':float(w.pvalue),'n_country_intervals':d[['country_code','period']].drop_duplicates().shape[0]}]).to_csv(R/'joint_composition_wald_test.csv',index=False)
print('WALD TEST',float(w.statistic),float(w.pvalue),flush=True)
# Heterogeneous region slopes: report joint test, do not over-interpret small sample North America
het=[]
for name,y in [('Food share','food_change_ann_pp'),('Shannon','annual_delta_H'),('Total reallocation','realloc_ann_pp')]:
 a=x.dropna(subset=['gdp_gr','relative_price_basket','selfemp_dpp','urban_dpp',y])
 h=smf.ols(f'{y} ~ gdp_gr*C(region)+relative_price_basket+selfemp_dpp+urban_dpp+C(period)',a).fit(cov_type='cluster',cov_kwds={'groups':a.country_code})
 tt=[t for t in h.params.index if t.startswith('gdp_gr:C(region)')]
 Rmat=np.zeros((len(tt),len(h.params)))
 for j,t in enumerate(tt):Rmat[j,list(h.params.index).index(t)]=1
 test=h.wald_test(Rmat,scalar=True)
 het.append({'outcome':name,'n':len(a),'countries':a.country_code.nunique(),'joint_chi2':float(test.statistic),'df':len(tt),'p':float(test.pvalue),'regional_gdp_slope_r2':h.rsquared})
pd.DataFrame(het).to_csv(R/'region_income_gradient_heterogeneity.csv',index=False)
# Spatial divergence/convergence in *composition* (distinct from household budget evenness).
q=pd.read_csv(Q/'data/icp_expenditure_panel.csv')
features=['Food and nonalcoholic beverages','Alcohol tobacco narcotics','Clothing footwear','Furnishings household equipment','Transport','Communication','Restaurants hotels','Other household consumption (residual)']
vs=q[features].values/100
assert np.isfinite(vs).all() and (vs>0).all()
q['clr_dummy']=0.
for i,c in enumerate(features):q['clr_'+str(i)]=np.log(vs[:,i])-np.log(vs).mean(axis=1)
regions=['Sub-Saharan Africa','South Asia','East Asia and Pacific','Europe and Central Asia','Latin America and Caribbean','North America']
allrecords=[]; boot_records=[]
rng=np.random.default_rng(226)
for region in regions:
 for name,vin,syr,eyr in [('2011–2017','2017old',2011,2017),('2017–2021','2021',2017,2021)]:
  subset=q[(q.region==region)&(q.vintage==vin)&(q.year.isin([syr,eyr]))].copy()
  d0=subset[subset.year==syr].sort_values('country_code').reset_index(drop=True)
  d1=subset[subset.year==eyr].sort_values('country_code').reset_index(drop=True)
  assert list(d0.country_code)==list(d1.country_code)
  p0=d0[['clr_'+str(i) for i in range(8)]].values
  p1=d1[['clr_'+str(i) for i in range(8)]].values
  dist=lambda arr:np.sqrt(((arr-arr.mean(axis=0))**2).sum(axis=1))
  m0=float(dist(p0).mean());m1=float(dist(p1).mean());changes=m1-m0
  n=len(d0);bs=[]
  if n>=5:
   for b in range(499):
    take=rng.integers(0,n,n)
    bs.append(float(dist(p1[take]).mean()-dist(p0[take]).mean()))
   lo,hi=np.percentile(bs,[2.5,97.5])
  else:lo,hi=np.nan,np.nan
  allrecords.append(dict(region=region,period=name,n=n,mean_aitchison_distance_start=m0,mean_aitchison_distance_end=m1,change=changes,bootstrap_lower=lo,bootstrap_upper=hi))
  for i in range(n):boot_records.append(dict(country_code=d0.country_code.iloc[i],region=region,period=name,baseline_center_distance=float(dist(p0)[i]),endpoint_center_distance=float(dist(p1)[i])))
a=pd.DataFrame(allrecords);a.to_csv(R/'regional_cross_country_compositional_dispersion.csv',index=False)
pd.DataFrame(boot_records).to_csv(R/'country_distances_to_region_composition.csv',index=False)
print(a[['region','period','n','change','bootstrap_lower','bootstrap_upper']].to_string(index=False))
