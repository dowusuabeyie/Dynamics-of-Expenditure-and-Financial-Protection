from pathlib import Path
import pandas as pd,numpy as np
import statsmodels.formula.api as smf
from sklearn.model_selection import GroupKFold
P=(Path(__file__).resolve().parents[2] / 'output' / 'analysis'); R=P/'results';D=P/'data'
x=pd.read_csv(D/'icp_country_interval_macro.csv')
s=x.dropna(subset=['gdp_gr','relative_price_basket','urban_dpp','selfemp_dpp']).copy().reset_index(drop=True)
kfold=GroupKFold(n_splits=5)
rows=[]
for train, test in kfold.split(s,groups=s.country_code):
 a=s.iloc[train];b=s.iloc[test]
 for y in ['annual_delta_H','food_change_ann_pp','realloc_ann_pp']:
  models={
   'Zero change':None,
   'Period-only':smf.ols(f'{y} ~ C(period)',a).fit(),
   'Income and relative prices':smf.ols(f'{y} ~ gdp_gr+relative_price_basket+C(period)+C(region)',a).fit(),
   'Full economic structure':smf.ols(f'{y} ~ gdp_gr+relative_price_basket+urban_dpp+selfemp_dpp+C(period)+C(region)',a).fit(),
  }
  for name,model in models.items():
   pred=np.zeros(len(b)) if model is None else model.predict(b).to_numpy()
   for i,(ob,pdct) in enumerate(zip(b[y].to_numpy(),pred)):
    rows.append(dict(country_code=b.country_code.iloc[i],period=b.period.iloc[i],outcome=y,model=name,actual=ob,predicted=pdct,sqerror=(ob-pdct)**2))
a=pd.DataFrame(rows);a.to_csv(R/'grouped_country_cv_predictions.csv',index=False)
summary=a.groupby(['outcome','model']).agg(n=('sqerror','size'),n_country=('country_code','nunique'),mse=('sqerror','mean')).reset_index();summary['rmse']=np.sqrt(summary.mse)
summary.to_csv(R/'grouped_country_crossvalidation.csv',index=False)
print(summary[['outcome','model','n','rmse']].to_string(index=False))
