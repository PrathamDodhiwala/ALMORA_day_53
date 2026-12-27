"""ALMORA engine adapted from the collaborator's executable specification."""
from pathlib import Path
import numpy as np, pandas as pd, json, math
from functools import lru_cache
P=Path(__file__).parent/'finance'
def read(n):return pd.read_csv(P/(n+'.csv'))
D=read('position_master')
def validate_positions(d):
    if d.position_id.isna().any() or d.position_id.duplicated().any():raise ValueError('duplicate or missing position ID')
    if not d.side.isin(['A','L','E']).all() or (d.side=='E').sum()!=1:raise ValueError('invalid sides')
    if not d.currency.isin(['INR','USD']).all():raise ValueError('invalid currency')
    for k in ['balance_inr_m','balance_native_m','annual_coupon','fx_inr','contract_months','behaviour_months','reset_months','beta','hqla_haircut','stable_funding_weight','lcr_runoff','pd','lgd','annual_cpr']:
        if not np.isfinite(d[k]).all():raise ValueError('invalid '+k)
    if (d.balance_inr_m<0).any() or (d.balance_native_m<0).any() or (d.fx_inr<=0).any():raise ValueError('invalid balance or FX')
    for k in ['contract_months','behaviour_months','reset_months']:
        if (d[k]<0).any() or (d[k]%1!=0).any() or (d[k]>120).any():raise ValueError('invalid '+k)
    for k in ['beta','hqla_haircut','stable_funding_weight','lcr_runoff','pd','lgd','annual_cpr']:
        if not d[k].between(0,1).all():raise ValueError('invalid '+k)
    if abs(d.balance_inr_m[d.side=='A'].sum()-d.balance_inr_m[d.side!='A'].sum())>1e-6:raise ValueError('balance sheet mismatch')
validate_positions(D)
A=D[D.side=='A'].balance_inr_m.sum();L=D[D.side=='L'].balance_inr_m.sum()
curve=pd.read_csv(P/'source/tenor_curve.csv')
S=D.side.map({'A':1,'L':-1,'E':0}).to_numpy(); B=D.balance_inr_m.to_numpy(); R=D.annual_coupon.to_numpy(); T=D.behaviour_months.to_numpy(); C=D.contract_months.to_numpy(); K=D.reset_months.to_numpy(); beta=D.beta.to_numpy(); h=D.hqla_haircut.to_numpy(); w=D.stable_funding_weight.to_numpy(); out=D.lcr_runoff.to_numpy()
asset=S==1; liab=S==-1; eq=D.side.eq('E').to_numpy(); nmd=D.category.isin(['Current accounts','Savings accounts']).to_numpy(); gov=D.category.eq('Government securities').to_numpy(); corp=D.category.eq('Corporate bonds').to_numpy(); lending=D.category.str.endswith('loans').to_numpy(); term=D.category.eq('Fixed deposits').to_numpy(); wholesale=D.category.isin(['Wholesale funding','Interbank borrowings']).to_numpy(); foreign=D.currency.ne('INR').to_numpy(); earning=asset&(R>0)
# rate grid as in TENOR; USD curve flat from FOREXIA, INR extrapolation flat at endpoints.
months=np.arange(1,121); t=months/12
y=np.interp(t,curve.maturity_years,curve.continuous_spot_rate)
rates=np.where(foreign[:,None],float(pd.read_csv(P/'source/forexia_currency_master.csv').set_index('currency').loc['USD','rate_1y']),y)
def flows(life, coupon):
 active=months[None,:]<=life[:,None]
 principal=B[:,None]*(months[None,:]==life[:,None])
 interest=B[:,None]*coupon/12*active
 principal[eq]=0; interest[eq]=0
 return principal,interest
baseP,baseI=flows(T,R[:,None])
basePV=(baseP+baseI)*np.exp(-rates*t)
pv0=basePV.sum(1)+B*(T==0)*(~eq)
pvup=((baseP+baseI)*np.exp(-(rates+.0001)*t)).sum(1)+B*(T==0)*(~eq)
pvdn=((baseP+baseI)*np.exp(-(rates-.0001)*t)).sum(1)+B*(T==0)*(~eq)
dv=(pvdn-pvup)/2; dur=np.divide(dv,pv0*.0001,out=np.zeros_like(dv),where=pv0>0); conv=np.divide(pvdn+pvup-2*pv0,pv0*1e-8,out=np.zeros_like(dv),where=pv0>0)
EVE=float(S@pv0); NII=float(S@(B*R)); EA=float(B[earning].sum())
# maturity buckets: contractual/behavioural/repricing all principal, not coupon; equity excluded
def bucket(m): return np.searchsorted([0,1,3,6,12,36,60],m,side='left')
labels=['Overnight','2-30 days','1-3 months','3-6 months','6-12 months','1-3 years','3-5 years','>5 years']
def gaps(life,tag):
 b=bucket(life); result=[]; cum=0
 for j,label in enumerate(labels):
  a=B[asset&(b==j)].sum(); l=B[liab&(b==j)].sum(); cum+=a-l
  result.append(dict(profile=tag,bucket=label,asset_inr_m=a,liability_inr_m=l,gap_inr_m=a-l,cumulative_gap_inr_m=cum))
 return result
def evaluate(s):
 name,short,long,run,wh,cpr,db,depl,spread,x,loss=s
 shift=short+(long-short)*np.clip((t-.25)/4.75,0,1)
 life=T.copy(); life[lending]=np.maximum(1,np.rint(C[lending]*(1-np.minimum(.95,D.annual_cpr.to_numpy()[lending]*cpr)))).astype(int)
 # extra withdrawals shorten NMD representative maturity and term deposits too
 life[nmd|term]=np.maximum(1,np.rint(T[nmd|term]*(1-run))).astype(int)
 localbeta=np.minimum(1,beta+db*(nmd|term))
 # coupon repricing projected on reset (reset 0 immediate); fixed coupon beta=0
 resetshift=short+(long-short)*np.clip((K/12-.25)/4.75,0,1)
 adj=localbeta*resetshift
 coupon=R[:,None]+adj[:,None]*(months[None,:]>K[:,None])
 pp,ii=flows(life,coupon)
 v=((pp+ii)*np.exp(-(rates+shift[None,:]+spread*(corp|lending)[:,None])*t)).sum(1)+B*(life==0)*(~eq)
 f=1+x*foreign
 v*=f
 # constant-balance annual NII: replacement of early runoff with wholesale funding at base .074 + short
 frac=np.maximum(0,1-K/12); income=B*(R+adj*frac)*f
 replacement=B*((nmd|term)*run+wholesale*wh)*liab
 cost=float(np.sum(replacement*np.maximum(0,.074+short-R)))
 nii=float(S@income-cost)
 hqla=float(np.sum(B*(1-h)*asset*f)*(1-depl))
 outflow=np.minimum(1,out+run*(nmd|term)+wh*wholesale)
 outgross=float(np.sum(B*outflow*liab*f))
 # non-HQLA performing principal maturing <=30d plus 1 month interest; 50% loan inflows, 100% interbank; no derivative netting
 factor=np.where(lending,.5,1.)
 ineligible=(h==1)&asset
 inflow=float(np.sum(B*f*ineligible*factor*((life<=1)+R/12)))
 net=outgross-min(inflow,.75*outgross)
 asf=float(np.sum(B*w*(liab|eq)*f)-np.sum(replacement*w*f))
 rsf=float(np.sum(B*w*asset*f))
 # uniform daily net outflows over 30 days, then continue constant for 90 days; HQLA opening stock, exclude HQLA principal from inflows
 days=np.arange(1,91); balance=hqla-net*days/30
 breached=np.flatnonzero(balance<0); survive=int(breached[0]) if len(breached) else 90
 cf_loss=float(np.sum(B*(corp|lending)*loss*f))
 # buffer proxy not capital adequacy; EVE change not booked
 actual_eve=float(S@v)
 b1=float(sum((pp[:,0]+ii[:,0])*S*f)-np.sum(B*liab*f*(run*(nmd|term)+wh*wholesale)))
 result=dict(scenario=name,eve_inr_m=actual_eve,nii_12m_inr_m=nii,nim=nii/float(np.sum(B[earning]*f[earning])),funding_cost_inr_m=float(income[liab].sum()+cost),hqla_inr_m=hqla,gross_outflow_inr_m=outgross,eligible_inflow_inr_m=inflow,net_outflow_inr_m=net,lcr=hqla/net if net>0 else None,asf_inr_m=asf,rsf_inr_m=rsf,nsfr=asf/rsf,survival_days_capped_90=survive,contingency_30d_inr_m=max(0,net-hqla),liquidity_buffer_30d_inr_m=hqla-net,month1_behavioural_gap_inr_m=b1,credit_loss_proxy_inr_m=cf_loss,capital_buffer_proxy_inr_m=float(B[eq].sum()-cf_loss),replacement_funding_inr_m=float(replacement.sum()),replacement_cost_inr_m=cost)
 detail=[dict(scenario=name,position_id=D.position_id[i],behaviour_months=int(life[i]),pv_inr_m=float(v[i]),annual_interest_inr_m=float(income[i]),fx_factor=float(f[i]),gross_outflow_inr_m=float(B[i]*outflow[i]*liab[i]*f[i]),replacement_funding_inr_m=float(replacement[i]),credit_loss_proxy_inr_m=float(B[i]*(corp|lending)[i]*loss*f[i])) for i in range(len(D))]
 daily=[dict(scenario=name,day=int(k),opening_buffer_inr_m=float(hqla if k==1 else balance[k-2]),net_daily_outflow_inr_m=net/30,closing_buffer_inr_m=float(balance[k-1])) for k in days]
 return result,detail,daily
SC=read('liquidity_scenarios')
cols=SC.columns.tolist()
def scenario(name='Base',overrides=None):
    d=SC[SC.scenario==name]
    if d.empty:raise ValueError('unknown scenario')
    d=d.iloc[0].to_dict()
    for k,v in (overrides or {}).items():
        if k not in cols[1:]:raise ValueError('unknown assumption '+k)
        v=float(v)
        if not np.isfinite(v):raise ValueError('nonfinite '+k)
        if k in ['deposit_runoff_add','wholesale_runoff_add','deposit_beta_add','hqla_depletion','credit_loss_rate'] and not 0<=v<=1:raise ValueError('invalid '+k)
        if k=='cpr_multiplier' and not 0<=v<=20:raise ValueError('invalid CPR multiplier')
        if k=='fx_shift' and not -.95<v<=2:raise ValueError('invalid FX shift')
        if k in ['short_shift','long_shift','credit_spread_shift'] and not -.2<=v<=.5:raise ValueError('invalid rate shift')
        d[k]=v
    return [d[k] for k in cols]
def deal(name='Base',overrides=None):
    a,b,c=evaluate(scenario(name,overrides));a.update(delta_eve_inr_m=a['eve_inr_m']-EVE,delta_nii_inr_m=a['nii_12m_inr_m']-NII)
    return dict(summary=a,positions=b,daily=c)
base=deal()['summary']
def safe_ratio(a,b):return a/b if b>0 else None
V=pd.DataFrame(dict(position_id=D.position_id,base_pv_inr_m=pv0,pv_up_1bp=pvup,pv_down_1bp=pvdn,dv01_inr_m=dv,effective_modified_duration=dur,convexity=conv,yearly_interest_inr_m=B*R,asf_inr_m=B*w*(liab|eq),rsf_inr_m=B*w*asset,hqla_inr_m=B*(1-h)*asset))
def aggregate():
    da=float(np.sum(pv0[asset]*dur[asset])/pv0[asset].sum());dl=float(np.sum(pv0[liab]*dur[liab])/pv0[liab].sum())
    return dict(assets=A,liabilities=L,equity=B[eq].sum(),EVE=EVE,NII=NII,NIM=NII/EA,EA=EA,DV01=S@dv,asset_duration=da,liability_duration=dl,duration_gap=da-dl*pv0[liab].sum()/pv0[asset].sum(),LCR=base['lcr'],NSFR=base['nsfr'],HQLA=base['hqla_inr_m'],survival=base['survival_days_capped_90'],positions=len(D),funding_cost=(B*R)[liab].sum()/L,asset_yield=(B*R)[asset].sum()/EA,weighted_asset_maturity=np.sum(B[asset]*T[asset]/12)/A,weighted_liability_maturity=np.sum(B[liab]*T[liab]/12)/L)
def key_rates():
    knots=np.array([.25,1,2,5,10,30]); rows=[]
    for j,k in enumerate(knots):
        bump=np.interp(t,knots,np.eye(len(knots))[j])*.0001
        plus=((baseP+baseI)*np.exp(-(rates+bump)*t)).sum(1)+B*(T==0)*(~eq)
        minus=((baseP+baseI)*np.exp(-(rates-bump)*t)).sum(1)+B*(T==0)*(~eq)
        z=(minus-plus)/2
        rows.append(dict(tenor_years=k,asset_dv01_inr_m=z[asset].sum(),liability_dv01_inr_m=z[liab].sum(),eve_dv01_inr_m=S@z))
    return rows
HD=read('treasury_positions')
def hedge(bp=100,fx=0,scales=None):
    bp=float(bp);fx=float(fx)
    if not np.isfinite(bp+fx) or abs(bp)>2000 or not -.95<fx<=2:raise ValueError('invalid hedge shocks')
    scales=scales or {}
    if any(k not in HD.hedge_id.values for k in scales):raise ValueError('unknown hedge')
    f=np.array([float(scales.get(k,1)) for k in HD.hedge_id])
    if not np.isfinite(f).all() or (f<0).any() or (f>10).any():raise ValueError('invalid hedge scale')
    rows=HD.copy();rows['scale']=f;rows['overlay_gain']=f*(HD.rate_gain_per_up_1bp_inr_m*bp+HD.fx_gain_per_unit_shift_inr_m*fx);rows['cost']=f*HD.annual_cost_inr_m
    pre=-float(S@dv)*bp+float(S@(pv0*foreign))*fx
    return dict(pre=pre,overlay=rows.overlay_gain.sum(),post=pre+rows.overlay_gain.sum(),cost=rows.cost.sum(),rows=rows.to_dict('records'))

def simulation(paths=20000,seed=5302,correlation=None):
    N=int(paths); simrng=np.random.default_rng(int(seed)); corr=np.array([[1,.25,.4],[.25,1,.55],[.4,.55,1]]) if correlation is None else np.asarray(correlation,float)
    if corr.shape!=(3,3) or not np.isfinite(corr).all() or not np.allclose(corr,corr.T) or not np.allclose(np.diag(corr),1) or np.any(np.abs(corr)>1):raise ValueError("invalid correlation")
    if not 1000<=N<=50000 or int(seed)<0:raise ValueError("invalid paths or seed")
    try:chol=np.linalg.cholesky(corr)
    except np.linalg.LinAlgError:raise ValueError("correlation must be positive definite")
    z=simrng.standard_normal((N,12,3))@chol.T
    rr=np.zeros((N,12)); runoff=np.zeros_like(rr); funding=np.zeros_like(rr); cash=np.zeros_like(rr)
    rate=np.zeros(N); min_surv=np.full(N,12); alive=np.ones(N,dtype=bool); cashprev=np.full(N,base['hqla_inr_m']); cumulative=np.zeros(N)
    # stay static exposure, earnings includes scenario runoff replacement monthly; liquidity uses no replenishment, monthly net uses base net + additional incremental stresses; use capped 12 months
    sens=float(S@(B*beta*np.maximum(0,1-K/12))); depbal=B[nmd|term].sum(); wholesale_bal=B[wholesale].sum()
    for m in range(12):
     rate=rate+.8*(-rate)/12+.012/np.sqrt(12)*z[:,m,0]; rr[:,m]=rate
     runoff[:,m]=np.clip(.012+.008*z[:,m,1]+.2*np.maximum(rate,0),0,.10)
     funding[:,m]=np.maximum(0,.003+.002*z[:,m,2]+.4*np.maximum(rate,0))
     cumulative+=runoff[:,m]*depbal
     cashprev-=base['net_outflow_inr_m']+runoff[:,m]*depbal
     cash[:,m]=cashprev; breached=alive&(cashprev<0);min_surv[breached]=m;alive[breached]=False
    simnii=NII+np.mean(rr,axis=1)*sens-np.sum(runoff*depbal*funding/12,axis=1)
    simeve=EVE-float(S@dv)*rr[:,-1]*10000+.5*float(S@(pv0*conv))*rr[:,-1]**2
    data=dict(terminal_rate_shift=rr[:,-1],nii_inr_m=simnii,eve_inr_m=simeve,survival_months_capped_12=min_surv)
    stats=[];hist={}
    for k,v in data.items():
        q=np.quantile(v,[.01,.05,.5,.95,.99]);stats.append(dict(metric=k,mean=v.mean(),p01=q[0],p05=q[1],median=q[2],p95=q[3],p99=q[4]))
        counts,edges=np.histogram(v,bins=40);hist[k]=dict(counts=counts,edges=edges)
    return dict(paths=N,seed=int(seed),summary=stats,hist=hist,survival=[dict(month=m,probability_surviving=np.mean(min_surv>=m)) for m in range(1,13)])
