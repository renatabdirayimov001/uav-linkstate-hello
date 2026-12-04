"""Paired Wilcoxon signed-rank tests on the stage 7 grid (pairs = same scenario and seed).

Usage: .\\venv\\Scripts\\python.exe experiments\\stage7_stats.py
Output: results/stage7_wilcoxon.csv
"""
import pandas as pd, numpy as np
from scipy.stats import wilcoxon
d=pd.read_csv('results/stage7_runs.csv'); print(len(d), d.groupby('method').size().unique())
key=['terrain','n_uav','speed','seed']
P=d.pivot_table(index=key,columns='method',values='pdr'); H=d.pivot_table(index=key,columns='method',values='hello_Bps_per_node')
O=d.pivot_table(index=key,columns='method',values='outage_%')
TA='Proposed (terrain-aware adaptive T)'; PF='Proposed (fixed T = 1 s)'; KA='Proposed (adaptive T)'
pairs=[(PF,'Fixed HELLO 1 s'),(TA,'Fixed HELLO 1 s'),(KA,'Fixed HELLO 1 s'),(TA,'Prediction-error (SFA-OLSR)'),(TA,'LET-CDF'),(TA,'OLSR-SLD'),(TA,'Fuzzy beacon (ABNT)'),(TA,KA),(PF,'Prediction-error (SFA-OLSR)')]
rows=[]
for sub in ['all','flat','mountain']:
    idx = P.index if sub=='all' else P.index[P.index.get_level_values(0)==sub]
    for a,b in pairs:
        x,y=P.loc[idx,a],P.loc[idx,b]; diff=x-y
        try: p=wilcoxon(x,y,zero_method='zsplit').pvalue
        except ValueError: p=np.nan
        hx,hy=H.loc[idx,a].mean(),H.loc[idx,b].mean()
        rows.append(dict(subset=sub,proposed=a,baseline=b,n=len(idx),dPDR_pp=round(100*diff.mean(),2),
            wins=int((diff>0).sum()),losses=int((diff<0).sum()),p_wilcoxon=p,
            dHello_pct=round(100*(hx-hy)/hy,1),dOutage_pp=round((O.loc[idx,a]-O.loc[idx,b]).mean(),2)))
R=pd.DataFrame(rows); R['p_wilcoxon']=R.p_wilcoxon.map(lambda v: f'{v:.2e}')
pd.set_option('display.width',250); print(R.to_string(index=False))
R.to_csv('results/stage7_wilcoxon.csv',index=False)
# per-scenario sign table proposed fixed vs fixed, TA vs fixed
for a in (PF,TA):
  s=(P[a]-P['Fixed HELLO 1 s']).groupby(level=[0,1,2]).mean().unstack(2).round(4)*100
  print('\n',a,'minus Fixed1s PDR (pp)\n',s)
