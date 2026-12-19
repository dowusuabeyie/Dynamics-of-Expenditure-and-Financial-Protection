"""Survey-weighted income gradients and individual-level fixed-effects models for Global Findex 2024."""
import pandas as pd,numpy as np,zipfile,io,statsmodels.api as sm
from pathlib import Path
BASE=(Path(__file__).resolve().parents[2] / 'output' / 'analysis');RES=BASE/'results';DAT=BASE/'data';FIG=BASE/'figures'
with zipfile.ZipFile((Path(__file__).resolve().parents[2] / 'data' / 'raw')/'WLD_2024_FINDEX_v02_M_CSV.zip') as z:
 file=[a for a in z.namelist() if a.endswith('.csv')][0]
 micro=pd.read_csv(io.BytesIO(z.read(file)),usecols=['economycode','wgt','female','age','inc_q','emp_in','fin17a','fin17b','fin17f','fin19'],low_memory=False)
f=pd.read_csv(DAT/'findex_2024_icp_2021.csv')
results=[];means=[];country_slopes=[]
for outcome,col,official in [('Old-age saving','fin17f','saved_old_age'),('Regular insurance payment','fin19','regular_insurance_payment')]:
 countries=set(f[f[official].notna()].country_code)
 m=micro[micro.economycode.isin(countries) & micro.inc_q.isin([1,2,3,4,5]) & (micro.wgt>0)].copy()
 if outcome=='Old-age saving':
  # fin17f is asked only after a positive report of formal saving through a bank
  # or mobile money account. A documented negative screen is an observed zero for
  # the indicator 'formal old-age saving among all adults'. Missing answers after
  # an uncertain/refused screen are not zeros; they are excluded.
  no_formal_saving=(m.fin17f.isna() & (m.fin17a==2) & (m.fin17b.isna() | (m.fin17b==2)))
  asked=m.fin17f.isin([1,2])
  m=m[asked | no_formal_saving].copy()
 else:
  m=m[m[col].isin([1,2])].copy()
 m['y']=(m[col]==1).astype(float)
 for (c,q),g in m.groupby(['economycode','inc_q'],observed=True):
  if len(g)<12:continue
  means.append(dict(outcome=outcome,country_code=c,income_quintile=int(q),respondents=len(g),country_weighted_pct=100*np.average(g.y,weights=g.wgt)))
 m=m[m.age.between(15,100)&m.emp_in.isin([1,2])&m.female.isin([1,2])].copy()
 for q in [2,3,4,5]:m[f'q{q}']=(m.inc_q==q).astype(float)
 m['female_ind']=(m.female==1).astype(float)
 m['employed']=(m.emp_in==1).astype(float)
 m['age_dec']=(m.age/10);m['age_sq']=m.age_dec**2
 feats=['q2','q3','q4','q5','female_ind','employed','age_dec','age_sq']
 # One unit of total weight per country; weighted fixed-effects transformation.
 sum_weight=m.groupby('economycode').wgt.transform('sum');m['ew']=m.wgt/sum_weight
 w_m_y=(m.y*m.wgt).groupby(m.economycode).transform('sum')/sum_weight
 m['dy']=m.y-w_m_y
 for v in feats:
  m['d_'+v]=m[v]-(m[v]*m.wgt).groupby(m.economycode).transform('sum')/sum_weight
 X=m[['d_'+v for v in feats]]
 mod=sm.WLS(m.dy,X,weights=m.ew).fit(cov_type='cluster',cov_kwds={'groups':m.economycode})
 for v in feats:
  term='d_'+v;ci=mod.conf_int().loc[term]
  results.append(dict(outcome=outcome,term=v,respondents=len(m),countries=m.economycode.nunique(),effect_pp=100*mod.params[term],se_pp=100*mod.bse[term],lower_pp=100*ci.iloc[0],upper_pp=100*ci.iloc[1],p=mod.pvalues[term]))
 for c,g in m.groupby('economycode'):
  q=g.inc_q.to_numpy();y=g.y.to_numpy();w=g.wgt.to_numpy();xbar=np.average(q,weights=w);ybar=np.average(y,weights=w)
  slope=np.average((q-xbar)*(y-ybar),weights=w)/np.average((q-xbar)**2,weights=w)
  country_slopes.append(dict(outcome=outcome,country_code=c,n=len(g),pp_per_quintile=slope*100))
result=pd.DataFrame(results);result.to_csv(RES/'findex_2024_individual_country_fixed_effects.csv',index=False)
means=pd.DataFrame(means);means.to_csv(DAT/'findex_2024_country_quintile_means.csv',index=False)
means.groupby(['outcome','income_quintile']).agg(n_countries=('country_code','nunique'),mean_pct=('country_weighted_pct','mean'),sd_cross_country=('country_weighted_pct','std')).reset_index().to_csv(RES/'findex_2024_country_equal_quintile_means.csv',index=False)
pd.DataFrame(country_slopes).to_csv(RES/'findex_2024_country_level_slopes.csv',index=False)
av = pd.read_csv(RES/'findex_2024_country_equal_quintile_means.csv')
print('MODEL')
print(result.to_string(index=False))
print('MEANS')
print(av.to_string(index=False))
