"""Global Findex 2024: conditional within-country associations of financial resilience with protection.
Resilience: fin24b, months household can cover expenses following income interruption.
Protection: fin19 regular insurance payments; fin17f formal old-age saving among eligible respondents.
Observational associations; not causal nor pension-contribution measures.
"""
from pathlib import Path
from zipfile import ZipFile
import io
import numpy as np, pandas as pd
import statsmodels.api as sm
root=(Path(__file__).resolve().parents[2] / 'output' / 'analysis')
z=(Path(__file__).resolve().parents[2] / 'data' / 'raw')/'WLD_2024_FINDEX_v02_M_CSV.zip'
cols=['economycode','wgt','female','age','inc_q','emp_in','fin17f','fin19','fin24b']
with ZipFile(z) as zz:
 fname=[f for f in zz.namelist() if f.lower().endswith('.csv')][0]
 m=pd.read_csv(io.BytesIO(zz.read(fname)),usecols=cols,low_memory=False)
m=m[(m.inc_q.isin([1,2,3,4,5])) & (m.wgt>0) & m.age.between(15,100)&m.female.isin([1,2])&m.emp_in.isin([1,2])&m.fin24b.isin([1,2,3,4])].copy()
results=[];means=[];logs=[]
for outcome,col in [('Insurance regular payments','fin19'),('Formal old-age saving','fin17f')]:
 d=m[m[col].isin([1,2])].copy(); d['y']=(d[col]==1).astype(float)
 # exclude economies with fewer than 60 eligible respondents or no variation in survey outcome
 counts=d.groupby('economycode').agg(n=('y','size'),outcome_categories=('y','nunique'),resilience_categories=('fin24b','nunique'))
 valid=counts[(counts.n>=60)&(counts.outcome_categories==2)&(counts.resilience_categories>=3)].index
 d=d[d.economycode.isin(valid)].copy()
 for g,group in d.groupby(['economycode','fin24b']):
  if len(group)>=12: means.append({'outcome':outcome,'country':g[0],'resilience_class':int(g[1]),'weighted_pct':100*np.average(group.y,weights=group.wgt),'respondents':len(group)})
 for a in (2,3,4):d[f'resil_{a}']=(d.fin24b==a).astype(float)
 for a in (2,3,4,5):d[f'q_{a}']=(d.inc_q==a).astype(float)
 d['female_ind']=(d.female==1).astype(float);d['employed']=(d.emp_in==1).astype(float)
 d['age_dec']=d.age/10;d['age_sq']=d.age_dec**2
 features=[f'resil_{a}' for a in (2,3,4)]+[f'q_{a}' for a in (2,3,4,5)]+['female_ind','employed','age_dec','age_sq']
 sw=d.groupby('economycode').wgt.transform('sum'); d['w']=d.wgt/sw
 d['dy']=d.y-(d.y*d.wgt).groupby(d.economycode).transform('sum')/sw
 for v in features:
  d['d_'+v]=d[v]-(d[v]*d.wgt).groupby(d.economycode).transform('sum')/sw
 mod=sm.WLS(d.dy,d[['d_'+f for f in features]],weights=d.w).fit(cov_type='cluster',cov_kwds={'groups':d.economycode})
 for v in features:
  ci=mod.conf_int().loc['d_'+v]
  results.append(dict(outcome=outcome,term=v,countries=d.economycode.nunique(),respondents=len(d),effect_pp=100*mod.params['d_'+v],se_pp=100*mod.bse['d_'+v],ci_low_pp=100*ci.iloc[0],ci_high_pp=100*ci.iloc[1],p_value=mod.pvalues['d_'+v]))
 logs.append({'outcome':outcome,'respondents':len(d),'economies':d.economycode.nunique(),'weighted_mean_country_equal_pct':100*d.groupby('economycode').apply(lambda g:np.average(g.y,weights=g.wgt)).mean()})
res=pd.DataFrame(results);res.to_csv(root/'results'/'findex_2024_resilience_associations.csv',index=False)
means=pd.DataFrame(means);means.to_csv(root/'data'/'findex_2024_country_resilience_means.csv',index=False)
pd.DataFrame(logs).to_csv(root/'results'/'findex_2024_resilience_sample.csv',index=False)
print(pd.DataFrame(logs).to_string(index=False));print(res.to_string(index=False))
