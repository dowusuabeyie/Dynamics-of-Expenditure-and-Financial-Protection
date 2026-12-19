"""Analytic lognormal risk scenarios; assumed CVs, NOT estimated household earnings volatility.
Calibrated annual country-year group accounts from OECD, including observed income/consumption.
"""
from pathlib import Path
import numpy as np, pandas as pd
from scipy.stats import norm
root=(Path(__file__).resolve().parents[2] / 'output' / 'analysis')
A=pd.read_csv(root/'data'/'oecd_income_source_accounts.csv')
ink='#172B3A';blue='#1B777E';clay='#BA6847'

def tail_log_normal(threshold,logmean,sig):
 return 1.-norm.cdf((np.log(np.maximum(threshold,1e-12))-logmean)/sig)

def truncated_above(threshold,mu,logmean,sig):
 # E[Y 1(Y >= threshold)] for lognormal
 return mu*norm.cdf((logmean+sig**2-np.log(np.maximum(threshold,1e-12)))/sig)

# Flat desired payment p=3% * mean Y; proportional p=3% * realized Y.
# Fixed protected consumption floor λ * observed baseline expenditure C.
# Reserve b * mean Y is preserved; no double-counting with source series.
rows=[]
for r in A.itertuples(index=False):
 mu=float(r.disposable_income); C=float(r.final_consumption_implied)
 for lam in [.90,.95,1.0]:
  for reserve in [0,.03,.08]:
   necessary=lam*C+reserve*mu
   for cv in [.15,.35,.60]:
    sigma=np.sqrt(np.log(1+cv**2)); m=np.log(mu)-sigma**2/2
    for k in [.01,.03,.05]:
     pflat=k*mu
     flat=tail_log_normal(necessary+pflat,m,sigma)
     prop=tail_log_normal(necessary/(1-k),m,sigma)
     # resource-conditional expected contribution / expected income
     exp_flat_ratio=k*flat
     exp_prop_ratio=k*truncated_above(necessary/(1-k),mu,m,sigma)/mu
     # risk quantile at 10%: maximum fixed premium with >=90% chance of feasibility
     q10=mu*np.exp(sigma*norm.ppf(.10)-sigma**2/2)
     max90=max(0,q10-necessary)/mu
     # payment date model: contributions are paid from annual income (hypothetical, not observed)
     rows.append(dict(iso3=r.iso3,year=r.year,income_source=r.income_source,consumption_floor=lam,reserve_fraction=reserve,assumed_earnings_cv=cv,contribution_rate=k,relative_necessities=necessary/mu,flat_feasible_prob=flat,proportional_feasible_prob=prop,flat_expected_paid_rate=exp_flat_ratio,proportional_expected_paid_rate=exp_prop_ratio,risk90_max_flat_premium_rate=max90,mean_income=mu,mean_consumption=C,scenario='assumed_income_risk'))
S=pd.DataFrame(rows)
S.to_csv(root/'data'/'oecd_income_risk_scenarios.csv',index=False)
T=S.groupby(['income_source','consumption_floor','reserve_fraction','assumed_earnings_cv','contribution_rate'],as_index=False).agg(n=('flat_feasible_prob','size'),countries=('iso3','nunique'),flat_probability=('flat_feasible_prob','mean'),proportional_probability=('proportional_feasible_prob','mean'),flat_expected_paid=('flat_expected_paid_rate','mean'),proportional_expected_paid=('proportional_expected_paid_rate','mean'),risk90_max_flat_rate=('risk90_max_flat_premium_rate','mean'))
T.to_csv(root/'results'/'risk_scenarios_all.csv',index=False)
T0=T[(T.consumption_floor==.95)&(T.reserve_fraction==.03)&(T.contribution_rate==.03)]
T0.to_csv(root/'results'/'risk_scenarios_main.csv',index=False)
# Equal-country aggregation and jackknife for baseline 3%, cv=.35
E=S[(S.consumption_floor==.95)&(S.reserve_fraction==.03)&(S.contribution_rate==.03)&(S.assumed_earnings_cv==.35)].copy()
E2=E.groupby(['iso3','income_source'],as_index=False)[['flat_feasible_prob','proportional_feasible_prob','risk90_max_flat_premium_rate']].mean()
E2.to_csv(root/'results'/'equal_country_account_policy.csv',index=False)
J=[]
for src,g in E2.groupby('income_source'):
 for cc in g.iso3.unique():
  rr=g[g.iso3!=cc]
  J.append(dict(source=src,omit=cc,n=rr.iso3.nunique(),flat=rr.flat_feasible_prob.mean(),prop=rr.proportional_feasible_prob.mean()))
pd.DataFrame(J).to_csv(root/'results'/'omit_one_country_risk_sensitivity.csv',index=False)

print('MAIN_RISK',T0.to_string(index=False))
print('EQUAL_COUNTRY',E2.groupby('income_source')[['flat_feasible_prob','proportional_feasible_prob','risk90_max_flat_premium_rate']].mean().to_string())
