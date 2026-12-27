from pathlib import Path
import pandas as pd,numpy as np,math,json
P=Path(__file__).resolve().parent
read=lambda n:pd.read_csv(P/(n+'.csv'))
d=read('position_master');c=read('behavioural_cashflows');v=read('expected_valuation_sensitivity').set_index('position_id');s=read('expected_stress_results');p=read('simulation_paths');t=read('validation_cases')
assert d.position_id.is_unique and len(d)==61
a=d.groupby('side').balance_inr_m.sum();assert abs(a.A-a.L-a.E)<1e-9
assert c[['position_id','month']].duplicated().sum()==0
assert set(c.position_id)==set(d[d.side!='E'].position_id)
mx=0
for pos,g in c.groupby('position_id'):
 q=d.set_index('position_id').loc[pos];assert abs(sum(g.principal_inr_m)-q.balance_inr_m)<1e-7
 pv=sum((r.principal_inr_m+r.interest_inr_m)*math.exp(-r.spot_rate*r.month/12) for r in g.itertuples());mx=max(mx,abs(pv-v.loc[pos,'base_pv_inr_m']))
assert mx<1e-6
assert t.test_id.is_unique and len(t)>=500 and t.application_actual.isna().all() and t.application_status.isna().all()
assert len(p)==20000 and p.path_id.is_unique and p.select_dtypes('number').notna().all().all()
detail=read('stress_position_detail').merge(d[['position_id','side']],on='position_id',validate='many_to_one')
detail['signed']=detail.pv_inr_m*detail.side.map({'A':1,'L':-1,'E':0})
delta=s.set_index('scenario').eve_inr_m-detail.groupby('scenario').signed.sum()
assert delta.abs().max()<1e-6
day=read('daily_liquidity');assert (day.opening_buffer_inr_m-day.net_daily_outflow_inr_m-day.closing_buffer_inr_m).abs().max()<1e-6
for _,r in s.iterrows():
 assert abs(r.hqla_inr_m/r.net_outflow_inr_m-r.lcr)<1e-8
 assert abs(r.asf_inr_m/r.rsf_inr_m-r.nsfr)<1e-8
for f in P.rglob('*.csv'):
 z=pd.read_csv(f);assert len(z)>0 and z.columns.is_unique,f
print('PASS: file parsing, primary keys, balance sheet, PV max absolute residual',mx,'scenario PV max residual',delta.abs().max(),'daily cash, ratios, simulation count and pending application fields.')
