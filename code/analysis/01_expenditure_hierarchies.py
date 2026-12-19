#!/usr/bin/env python3
"""Estimate expenditure elasticities, country hierarchies and pairwise rank distances.

Inputs: Global Consumption Database expenditure segments, ICP benchmark-interval
composition data and World Development Indicators.
"""
from pathlib import Path
import numpy as np,pandas as pd
from scipy import stats
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
R=(Path(__file__).resolve().parents[2] / 'output' / 'analysis')
(R/'results').mkdir(exist_ok=True);(R/'figures').mkdir(exist_ok=True)
GCD=R/'data/gcd_expenditure_by_segment.csv'
MACRO=R/'data/icp_country_interval_composition.csv'
WDI=R/'data/wdi_indicators_2005_2024.csv'
np.random.seed(20261108)
COL={'navy':'#172B3A','blue':'#536D91','muted':'#8A969E','gray':'#63666A','light':'#DEE4E8','white':'#FFFFFF','teal':'#1B777E'}
def save(df,name):df.to_csv(R/'results'/(name+'.csv'),index=False,float_format='%.9g')
def pooled_within(d,x='logx',y='logshare'):
 # Country FE via within-transformation, cluster covariance for original grouped observations.
 d=d.copy();d['xd']=d[x]-d.groupby('code')[x].transform('mean');d['yd']=d[y]-d.groupby('code')[y].transform('mean')
 d=d[d.xd.notna()&d.yd.notna()]
 fit=sm.OLS(d.yd,d[['xd']]).fit(cov_type='cluster',cov_kwds={'groups':d.code})
 return fit,d
# ---------- GCD national data; retain 92 country codes with original national record ----------
df=pd.read_csv(GCD,low_memory=False)
# For country codes with subnational records use the shortest original country name.
national=df[['code','country_name']].drop_duplicates();national['len']=national.country_name.str.len();national=national.sort_values(['code','len']).drop_duplicates('code').drop(columns='len')
df=df.merge(national,on=['code','country_name'],how='inner')
region={'AFR':'Sub-Saharan Africa','SAR':'South Asia','EAP':'East Asia and Pacific','ECA':'Europe and Central Asia','LAC':'Latin America and Caribbean','MNA':'Middle East and North Africa'}
df['region']=df.gcd_region.map(region)
seg=['Lowest','Low','Middle','Higher'];sorder={s:i for i,s in enumerate(seg)}
base=df[(df.indicator=='Annual expenditure, per capita')&(df.unit=='PPP$')&(df.segment.isin(seg))][['code','country_name','region','segment','value']].drop_duplicates(['code','segment']).rename(columns={'value':'x'})
base['logx']=np.log(base.x)
sample=df[(df.indicator=='Nb. of households in sample')&(df.segment.isin(seg))][['code','segment','value']].drop_duplicates(['code','segment']).rename(columns={'value':'nh'})
base=base.merge(sample,on=['code','segment'],how='left')
cat=df[(df.indicator=='Share of sector in total expenditure (%)')&(df.segment.isin(seg))][['code','segment','product_code','product_name','value']].copy()
cat['catcode']=cat.product_code.astype(str);cat['category']=cat.product_name;cat['share']=cat.value
cat=cat.merge(base,on=['code','segment'],how='left')
# 11 source-defined groups
labels={'Food and beverages':'Food and beverages','Clothing and footwear':'Clothing and footwear','Water':'Water','Energy':'Energy','Housing':'Housing','Health':'Health','Transport':'Transport','ICT':'Communication (ICT)','Education':'Education','Financial services':'Financial services','Other goods and services':'Other goods and services'}
cat['category']=cat.category.map(labels).fillna(cat.category)
# Requirements for main: at least 30 observed households in segment, positive share, positive expenditure.
cat=cat[(cat.nh>=30)&(cat.x>0)&(cat.share>0)].copy()
cat['logshare']=np.log(cat.share)
cat['grp']=cat.segment.map(sorder)
# Country-by-category gradients with at least three valid cells. Each expenditure group equal weight.
rows=[]
for (code,name,rg,c),d in cat.groupby(['code','country_name','region','category']):
 d=d.sort_values('grp')
 if len(d)<3 or d.logx.nunique()<3:continue
 x=d.logx.to_numpy();y=d.logshare.to_numpy();
 b=np.polyfit(x,y,1)[0];w=np.minimum(d.nh.to_numpy(),np.nanpercentile(d.nh,75));X=np.column_stack([np.ones(len(x)),x]);bw=np.linalg.lstsq(X*np.sqrt(w[:,None]),y*np.sqrt(w),rcond=None)[0][1]
 rows.append({'code':code,'country_name':name,'region':rg,'category':c,'n_segments':len(d),'n_households_sum':d.nh.sum(),'eta':1+b,'eta_weighted':1+bw,'logshare_gradient':b})
el=pd.DataFrame(rows)
main_reg=el[el.region.ne('Middle East and North Africa')].copy()
save(el,'country_category_elasticities_all_regions')
# Country complete 11 categories
allcats=sorted(cat.category.unique());K=len(allcats)
complete=main_reg.groupby('code').category.nunique();complete=set(complete[complete==K].index)
rank=main_reg[main_reg.code.isin(complete)].copy();rank['rank']=rank.groupby('code').eta.rank(method='average');rank['rank_w']=rank.groupby('code').eta_weighted.rank(method='average')
save(rank,'complete_country_hierarchies')
# Category country FE estimates, bootstrap of countries for CI of elasticities using sufficient stats.
rows=[]
for c in allcats:
 d=cat[(cat.category==c)&(cat.region.ne('Middle East and North Africa'))].copy()
 valid=d.groupby('code').segment.nunique();d=d[d.code.isin(valid[valid>=3].index)]
 fit,dd=pooled_within(d)
 b=float(fit.params['xd']);se=float(fit.bse['xd']);
 rows.append({'category':c,'n_segments':len(d),'n_countries':d.code.nunique(),'expenditure_elasticity':1+b,'se':se,'ci_low':1+b-1.96*se,'ci_high':1+b+1.96*se,'p_null_unit':2*stats.norm.sf(abs(b/se)) if se>0 else np.nan})
pooled=pd.DataFrame(rows).sort_values('expenditure_elasticity');pooled['hierarchy_rank']=np.arange(1,len(pooled)+1)
rankstats=rank.groupby('category').agg(n_country=('code','nunique'),median_eta=('eta','median'),mean_country_rank=('rank','mean'),sd_rank=('rank','std'),mean_weighted_rank=('rank_w','mean')).reset_index()
pooled=pooled.merge(rankstats,on='category',how='left');save(pooled,'expenditure_hierarchies_pooled_fixed_effects')
# Country-relative ranking stability: Kendall pairwise and normalized Euclidean distance.
RANK=rank.pivot(index='code',columns='category',values='rank')[allcats];RW=rank.pivot(index='code',columns='category',values='rank_w')[allcats]
ct=rank.drop_duplicates('code').set_index('code')[['region','country_name']]
obs=base[base.segment=='Low'].set_index('code')[['x']].rename(columns={'x':'x_low'})
allincome=df[(df.indicator=='Annual expenditure, per capita')&(df.unit=='PPP$')&(df.segment=='All')][['code','value']].drop_duplicates('code').set_index('code').rename(columns={'value':'x_all'})
ct=ct.join(allincome,how='left');cc=RANK.index.tolist();n=len(cc)
wdi=pd.read_csv(WDI)
wdi=wdi[(wdi.year==2010)&wdi.indicator_code.isin(['NY.GDP.PCAP.KD','SP.URB.TOTL.IN.ZS'])]
wdi=wdi.pivot(index='code',columns='indicator_code',values='value');ct=ct.join(wdi,how='left')
pair=[]
for i in range(n):
 for j in range(i+1,n):
  a=cc[i];b=cc[j];r1=RANK.loc[a].to_numpy();r2=RANK.loc[b].to_numpy()
  dist=np.sqrt(np.sum((r1-r2)**2));rho=stats.spearmanr(r1,r2).statistic
  pair.append({'country_1':a,'country_2':b,'region_1':ct.loc[a,'region'],'region_2':ct.loc[b,'region'],'distance':dist,'spearman_rank_corr':rho,'same_region':int(ct.loc[a,'region']==ct.loc[b,'region']), 'difference_log_expenditure':abs(np.log(ct.loc[a,'x_all']/ct.loc[b,'x_all'])),'difference_log_gdp':abs(np.log(ct.loc[a,'NY.GDP.PCAP.KD']/ct.loc[b,'NY.GDP.PCAP.KD'])) if pd.notna(ct.loc[a,'NY.GDP.PCAP.KD']) and pd.notna(ct.loc[b,'NY.GDP.PCAP.KD']) else np.nan,'difference_urban_pp':abs(ct.loc[a,'SP.URB.TOTL.IN.ZS']-ct.loc[b,'SP.URB.TOTL.IN.ZS']) if pd.notna(ct.loc[a,'SP.URB.TOTL.IN.ZS']) and pd.notna(ct.loc[b,'SP.URB.TOTL.IN.ZS']) else np.nan})
pp=pd.DataFrame(pair);save(pp,'country_pair_hierarchy_distances')
# QAP for non-independent dyads; model with log exp gap and same region, GDP gap extra sensitivity
model=smf.ols('distance ~ difference_log_expenditure + same_region',pp).fit()
rng=np.random.default_rng(20261108)
# d is fixed; explanatory country-level attributes permuted as a block
pair_i=np.triu_indices(n,1)
DD=np.sqrt(np.sum((RANK.to_numpy()[pair_i[0]]-RANK.to_numpy()[pair_i[1]])**2,axis=1))
c_logx=np.log(ct.loc[cc,'x_all'].to_numpy());c_reg=ct.loc[cc,'region'].to_numpy()
XX=np.column_stack([np.ones(len(DD)),np.abs(c_logx[pair_i[0]]-c_logx[pair_i[1]]), (c_reg[pair_i[0]]==c_reg[pair_i[1]]).astype(float)])
coef=np.linalg.lstsq(XX,DD,rcond=None)[0];qap=[]
for z in range(1199):
 perm=rng.permutation(n);xp=c_logx[perm];rp=c_reg[perm]
 x=np.column_stack([np.ones(len(DD)),np.abs(xp[pair_i[0]]-xp[pair_i[1]]),(rp[pair_i[0]]==rp[pair_i[1]]).astype(float)])
 qap.append(np.linalg.lstsq(x,DD,rcond=None)[0])
qap=np.array(qap)
qap_tab=pd.DataFrame({'term':['Intercept','Difference in log expenditure','Same region'],'coefficient':coef,'qap_p_two_sided':[np.nan]+[float((1+(np.abs(qap[:,k])>=abs(coef[k])).sum())/(len(qap)+1)) for k in [1,2]],'qap_null_lower':[np.nan,*np.quantile(qap[:,1:],[.025],axis=0)[0]],'qap_null_upper':[np.nan,*np.quantile(qap[:,1:],[.975],axis=0)[0]]})
save(qap_tab,'dyadic_hierarchy_model_qap')
# Robustness of bilateral model to weighting expenditure segments by cell sample size.
WD=np.sqrt(np.sum((RW.to_numpy()[pair_i[0]]-RW.to_numpy()[pair_i[1]])**2,axis=1))
wx=np.linalg.lstsq(XX,WD,rcond=None)[0]
wrng=np.random.default_rng(20261109);wq=[]
for z in range(999):
 perm=wrng.permutation(n);xp=c_logx[perm];rp=c_reg[perm]
 x=np.column_stack([np.ones(len(WD)),np.abs(xp[pair_i[0]]-xp[pair_i[1]]),(rp[pair_i[0]]==rp[pair_i[1]]).astype(float)])
 wq.append(np.linalg.lstsq(x,WD,rcond=None)[0])
wq=np.array(wq)
save(pd.DataFrame({'term':['Intercept','Difference in log expenditure','Same region'],'equal_segment_coefficient':coef,'sample_weighted_coefficient':wx,'sample_weighted_permutation_p':[np.nan]+[float((1+(np.abs(wq[:,k])>=abs(wx[k])).sum())/(len(wq)+1)) for k in [1,2]]}),'dyadic_weighted_rank_robustness')
# Alternative dyadic model with GDP per capita gap, where observed
pp2=pp.dropna(subset=['difference_log_gdp','difference_urban_pp'])
malt=smf.ols('distance ~ difference_log_gdp + difference_urban_pp + same_region',pp2).fit()
save(pd.DataFrame({'term':malt.params.index,'estimate':malt.params.values,'naive_ols_se_not_for_inference':malt.bse.values,'dyads':len(pp2),'countries':len(set(pp2.country_1)|set(pp2.country_2))}),'dyadic_alternative_gdp_urban_descriptive')
# Ranking uncertainties: between-country distribution and equal vs weighted segments
rankrob=rank.groupby('code').apply(lambda x:stats.spearmanr(x['rank'],x['rank_w']).statistic,include_groups=False).rename('spearman_equal_vs_sample_weighted').reset_index()
save(rankrob,'country_rank_weighting_sensitivity')
# Bin lower and upper category ordering disagreement
paircats=[]
for i,a in enumerate(allcats):
 for b in allcats[i+1:]:
  sub=rank[rank.category.isin([a,b])].pivot(index='code',columns='category',values='eta').dropna();frac=(sub[a]<sub[b]).mean()
  paircats.append({'category_a':a,'category_b':b,'countries':len(sub),'proportion_a_below_b':frac,'agreement_with_global_majority':max(frac,1-frac)})
save(pd.DataFrame(paircats),'category_pair_order_stability')
# Recompute threshold robustness for country rank ordering 1 vs 30 vs 100
throws=[]
for threshold in (1,30,100):
 q=df[(df.indicator=='Share of sector in total expenditure (%)')&(df.segment.isin(seg))][['code','segment','product_name','value']].copy();q=q.merge(base[['code','segment','nh','logx','region']],on=['code','segment']);q=q[(q.value>0)&(q.nh>=threshold)&q.region.ne('Middle East and North Africa')]
 for (code,c),d in q.groupby(['code','product_name']):
  if d.segment.nunique()<3:continue
  b=np.polyfit(d.logx,np.log(d.value),1)[0]
  throws.append({'threshold':threshold,'code':code,'category':labels.get(c,c),'eta':1+b,'n_cells':len(d)})
rob=pd.DataFrame(throws)
main_eta=rob[rob.threshold.eq(30)].set_index(['code','category']).eta
for tr in [1,100]:
 z=rob[rob.threshold.eq(tr)].set_index(['code','category']).eta
 shared=main_eta.to_frame('main').join(z.rename('alternate'),how='inner').reset_index()
 sr=shared.groupby('code').apply(lambda q:stats.spearmanr(q.main,q.alternate).statistic if len(q)>=7 else np.nan,include_groups=False).dropna()
 print('threshold',tr,'paired countries',len(sr),'median rank corr',sr.median())
save(rob,'country_elasticity_cell_thresholds')
# ---------- Historical aggregate expenditure responses: release-consistent ICP ----------
h=pd.read_csv(MACRO);h=h.replace([np.inf,-np.inf],np.nan)
h['period_short']=h.period.str.replace('–','-',regex=False)
# GDP first-difference response to component allocation relative to food, with corresponding price controls
hist=[]
for item,equation,price in [
 ('Alcohol and tobacco','dlr_Alcohol_tobacco','rp_Alcohol_tobacco'),('Clothing and footwear','dlr_Clothing','rp_Clothing'),('Furnishings','dlr_Furnishings','rp_Furnishings'),('Transport','dlr_Transport','rp_Transport'),('Communication','dlr_Communication','rp_Communication'),('Restaurants and hotels','dlr_Restaurants','rp_Restaurants')]:
 for period in ['2011–2017','2017–2021']:
  q=h[h.period.eq(period)].dropna(subset=[equation,price,'gdp_log_growth_annual']).copy()
  if q.empty:continue
  # outcome and price first differences total interval, GDP growth normalized annual -> adjust income effect below
  # standardize all regressors per year to keep coefficients as long-run response per unit annualized log change
  q['y']=q[equation]/q.interval_years;q['px']=q[price]/q.interval_years;q['income']=q.gdp_log_growth_annual
  m=smf.ols('y ~ income + px + C(region)',q).fit(cov_type='HC3')
  hist.append({'category':item,'period':period,'countries':q.country_code.nunique(),'b':m.params['income'],'se':m.bse['income'],'ci_low':m.conf_int().loc['income',0],'ci_high':m.conf_int().loc['income',1],'p':m.pvalues['income'],'price_response':m.params['px'],'price_se':m.bse['px'],'r2':m.rsquared})
hist=pd.DataFrame(hist)
for period,idx in hist.groupby('period').groups.items():hist.loc[idx,'q_fdr']=multipletests(hist.loc[idx,'p'],method='fdr_bh')[1]
save(hist,'historical_aggregate_relative_expenditure_responses')
# Sector changes: exact arithmetic, observed country pairs, across 6 regions
mats=[]
for period in h.period.unique():
 p=h[h.period.eq(period)]
 for c in ['Food and nonalcoholic beverages','Alcohol tobacco narcotics','Clothing footwear','Furnishings household equipment','Transport','Communication','Restaurants hotels','Other household consumption (residual)']:
  key='delta_pp_'+c
  if key not in p:continue
  for reg,g in p.groupby('region'):
   a=g[key].dropna()
   if len(a)<2:continue
   t=stats.t.interval(.95,len(a)-1,loc=a.mean(),scale=a.std(ddof=1)/np.sqrt(len(a)))
   mats.append({'period':period,'region':reg,'category':c,'n':len(a),'mean_change_pp':a.mean(),'ci_low':t[0],'ci_high':t[1]})
save(pd.DataFrame(mats),'historical_category_shares_by_period')
# historical rank changes: order sectors by population-unweighted regional shares in each period
# (NOT income elasticities); all 146 country pairs for 2011-2017 and 2017-2021
from collections import defaultdict
# ---------- Changes in the ordering of category budget shares across ICP benchmarks ----------
src=pd.read_csv(R/'data/icp_expenditure_panel.csv')
seven=['Food and nonalcoholic beverages','Alcohol tobacco narcotics','Clothing footwear','Furnishings household equipment','Transport','Communication','Restaurants hotels']
eight=seven+['Other household consumption (residual)']
rankchanges=[]
for name,t0,t1,vintage in [('2011–2017',2011,2017,'2017old'),('2017–2021',2017,2021,'2021')]:
 q=src[src.vintage==vintage].set_index(['country_code','year'])
 for c in q.index.get_level_values(0).unique():
  if (c,t0) not in q.index or (c,t1) not in q.index:continue
  a=q.loc[(c,t0)];b=q.loc[(c,t1)]
  for width,cats in [('seven_reported',seven),('all_eight',eight)]:
   if a[cats].isna().any() or b[cats].isna().any():continue
   v1=a[cats].to_numpy(dtype=float);v2=b[cats].to_numpy(dtype=float)
   r1=stats.rankdata(v1);r2=stats.rankdata(v2)
   reversal=sum((v1[i]-v1[j])*(v2[i]-v2[j])<0 for i in range(len(cats)) for j in range(i+1,len(cats)))
   rankchanges.append({'country_code':c,'country_name':a.country_name,'region':a.region,'period':name,'resolution':width,'kendall_tau':stats.kendalltau(r1,r2).statistic,'reversed_pairs':reversal,'n_pairs':len(cats)*(len(cats)-1)//2,'share_orderings_reversed':reversal/(len(cats)*(len(cats)-1)//2)})
cr=pd.DataFrame(rankchanges);save(cr,'country_historical_budget_priority_rank_changes')
rt=cr[cr.resolution=='seven_reported'].groupby(['period','region']).agg(countries=('country_code','nunique'),mean_tau=('kendall_tau','mean'),median_tau=('kendall_tau','median'),mean_reversals=('reversed_pairs','mean'),proportion_any_reversal=('reversed_pairs',lambda x:(x>0).mean())).reset_index()
save(rt,'historical_category_budget_rank_changes_by_region')
# Report key figures
print('NATIONAL',national.code.nunique(),'valid GCD cells',base[base.nh>=30].shape[0],'main sectors',main_reg.code.nunique(),'full rank',len(complete),'dyads',len(pp))
print('TABLE 1',pooled[['category','expenditure_elasticity','se','n_countries']].to_string(index=False))
print('TABLE 2',qap_tab.to_string(index=False));print('rank robustness',rankrob.spearman_equal_vs_sample_weighted.describe().to_string())
print('historical',hist[['category','period','countries','b','se','p','q_fdr']].to_string(index=False))
