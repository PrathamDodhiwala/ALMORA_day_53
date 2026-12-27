"""Deterministic ALM and stochastic reference. Run from any directory; writes CSVs beside script."""
from pathlib import Path
import numpy as np, pandas as pd, json, math
P=Path(__file__).resolve().parent
rng=np.random.default_rng(5301); date=pd.Timestamp('2026-12-23')
def save(name, rows):
 d=rows if isinstance(rows,pd.DataFrame) else pd.DataFrame(rows); d.to_csv(P/(name+'.csv'),index=False,float_format='%.12g'); return d
curve=pd.read_csv(P/'source/tenor_curve.csv')
fx=pd.read_csv(P/'source/forexia_currency_master.csv').set_index('currency').inr_per_unit
loan=pd.read_csv(P/'source/structura_loan_pool.csv')
# Amounts INR million, cohort rather than actual individual bank positions
# group, balance, coupon, contractual months list, reset months, beta, LCR haircut, RSF/ASF
spec=[
('A','Cash and central bank',700,0,[0,0,0,0],0,0,0,0),
('A','Government securities',2000,.066,[6,24,60,96],120,0,.03,.05),
('A','Corporate bonds',600,.084,[12,36,60,84],120,0,1,.85),
('A','Retail loans',2500,.094,[24,36,60,84],3,.8,1,.85),
('A','Corporate loans',2200,.093,[12,24,48,72],3,1,1,.85),
('A','SME loans',1100,.118,[12,24,36,60],6,.85,1,.85),
('A','Interbank placements',800,.066,[1,3,6,12],1,1,1,.50),
('A','Derivative assets',100,0,[1,3,6,12],120,0,1,1),
('L','Current accounts',1500,0,[0,0,0,0],0,0,1,.90),
('L','Savings accounts',2100,.035,[0,0,0,0],1,.35,1,.95),
('L','Fixed deposits',3000,.067,[3,6,12,24],120,0,1,.90),
('L','Wholesale funding',950,.074,[1,3,6,12],1,1,1,.50),
('L','Interbank borrowings',600,.068,[1,3,6,12],1,1,1,0),
('L','Bonds issued',850,.078,[12,36,60,84],120,0,1,1),
('L','Derivative liabilities',100,0,[1,3,6,12],120,0,1,0),
('E','Shareholders equity',900,0,[0],120,0,1,1)]
rows=[]
for side,g,total,rate,months,reset,beta,hair,w in spec:
 n=len(months); shares=np.array([.20,.25,.25,.30]) if n==4 else np.array([1.])
 for j,m in enumerate(months):
  id=f'P{len(rows)+1:03}'; nmd=g in ('Current accounts','Savings accounts')
  stable=nmd and j>=1
  # NMD principal allocated to representative behavioural maturity, not an estimated survival curve
  life=([1,18,30,48][j] if nmd else m)
  cpr=.08 if g=='Retail loans' else .05 if g in ('SME loans','Corporate loans') else 0
  # effective maturity proxy for expected prepayment (explicitly not amortising loan model)
  beh=max(1,round(life*(1-cpr))) if life else 0
  r=rate+(j-1.5)*.002 if rate else 0
  pd0=lgd=0; parent=''
  if g in ('Corporate loans','SME loans'):
   q=loan[loan.loan_type.eq('Corporate loan' if g=='Corporate loans' else 'SME loan')].iloc[j]
   pd0=float(q.annual_pd); lgd=float(q.lgd); parent=q.loan_id
   r=float(q.annual_effective_rate); cpr=float(q.annual_cpr); beh=max(1,round(m*(1-cpr)))
  if g=='Retail loans': pd0=.025; lgd=.35
  curr='USD' if g in ('Corporate loans','Wholesale funding','Interbank placements','Derivative assets','Derivative liabilities') and j==0 else 'INR'
  rate_reset=min(reset,m) if not nmd and side!='E' else reset
  if nmd: out=.05 if stable else .10
  elif side=='L': out=1 if m<=1 else 0
  else: out=0
  if nmd: w=.95 if stable else .90
  if g=='Fixed deposits': w=1 if m>=12 else .90
  if g in ('Wholesale funding','Interbank borrowings'): w=1 if m>=12 else .5 if m>=6 else 0
  if g=='Bonds issued': w=1 if m>=12 else .5
  if g=='Interbank placements': w=.10 if m<6 else .50 if m<12 else 1
  # government and cash only HQLA; haircut illustrative
  amount=float(total*shares[j])
  rows.append(dict(position_id=id,side=side,category=g,counterparty=f'Synthetic {g} cohort {j+1}',currency=curr,fx_inr=float(fx[curr]),balance_inr_m=amount,balance_native_m=amount/fx[curr],annual_coupon=r,contract_months=m,behaviour_months=beh,reset_months=rate_reset,beta=beta,stable=int(stable),annual_cpr=cpr,pd=pd0,lgd=lgd,hqla_haircut=hair,stable_funding_weight=w,lcr_runoff=out,source_loan_id=parent,contract_date=(date+pd.DateOffset(months=m)).date().isoformat(),repricing_date=(date+pd.DateOffset(months=rate_reset)).date().isoformat(),behaviour_date=(date+pd.DateOffset(months=beh)).date().isoformat(),source='synthetic cohort'))
D=save('position_master',rows)
# ensure balance; 10,000 assets and 9,100 liabilities + 900 equity? compute and set equity residual explicitly.
A=D[D.side=='A'].balance_inr_m.sum(); L=D[D.side=='L'].balance_inr_m.sum(); D.loc[D.side=='E','balance_inr_m']=A-L; D.loc[D.side=='E','balance_native_m']=A-L
assert A>L; D=save('position_master',D)
save('asset_inventory',D[D.side=='A']); save('liability_inventory',D[D.side!='A']); BS=save('bank_balance_sheet',D.groupby(['side','category'],sort=False).balance_inr_m.sum().reset_index())
S=D.side.map({'A':1,'L':-1,'E':0}).to_numpy(); B=D.balance_inr_m.to_numpy(); R=D.annual_coupon.to_numpy(); T=D.behaviour_months.to_numpy(); C=D.contract_months.to_numpy(); K=D.reset_months.to_numpy(); beta=D.beta.to_numpy(); h=D.hqla_haircut.to_numpy(); w=D.stable_funding_weight.to_numpy(); out=D.lcr_runoff.to_numpy()
asset=S==1; liab=S==-1; eq=D.side.eq('E').to_numpy(); nmd=D.category.isin(['Current accounts','Savings accounts']).to_numpy(); gov=D.category.eq('Government securities').to_numpy(); corp=D.category.eq('Corporate bonds').to_numpy(); lending=D.category.str.endswith('loans').to_numpy(); term=D.category.eq('Fixed deposits').to_numpy(); wholesale=D.category.isin(['Wholesale funding','Interbank borrowings']).to_numpy(); foreign=D.currency.ne('INR').to_numpy(); earning=asset&(R>0)
# rate grid as in TENOR; USD curve flat from FOREXIA, INR extrapolation flat at endpoints.
months=np.arange(1,121); t=months/12
y=np.interp(t,curve.maturity_years,curve.continuous_spot_rate)
rates=np.where(foreign[:,None],float(pd.read_csv(P/'source/forexia_currency_master.csv').set_index('currency').loc['USD','rate_1y']),y)
save('yield_curves',[dict(currency=c,maturity_month=m,spot_rate=(y[i] if c=='INR' else .042),source='TENOR linear spot interpolation' if c=='INR' else 'FOREXIA flat 1Y assumption') for c in ['INR','USD'] for i,m in enumerate(months)])
# cash flows: month-end interest, bullet principal at effective maturity; zero month overnight represented at t=0 in valuation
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
CF=save('behavioural_cashflows',[dict(position_id=D.position_id[i],side=D.side[i],month=m,opening_principal_inr_m=B[i],principal_inr_m=baseP[i,j],interest_inr_m=baseI[i,j],spot_rate=rates[i,j],pv_inr_m=basePV[i,j]) for i in range(len(D)) if not eq[i] for j,m in enumerate(months) if m<=T[i]]+[dict(position_id=D.position_id[i],side=D.side[i],month=0,opening_principal_inr_m=B[i],principal_inr_m=B[i],interest_inr_m=0,spot_rate=0,pv_inr_m=B[i]) for i in range(len(D)) if T[i]==0 and not eq[i]])
V=save('expected_valuation_sensitivity',pd.DataFrame(dict(position_id=D.position_id,base_pv_inr_m=pv0,pv_up_1bp=pvup,pv_down_1bp=pvdn,dv01_inr_m=dv,effective_modified_duration=dur,convexity=conv,yearly_interest_inr_m=B*R,asf_inr_m=B*w*(liab|eq),rsf_inr_m=B*w*asset,hqla_inr_m=B*(1-h)*asset)))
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
G=save('maturity_profiles',gaps(C,'contractual')+gaps(T,'behavioural'))
RP=save('repricing_profiles',gaps(K,'repricing'))
# scenarios: decimal rate shifts at short/long, deposit runoff add, wholesale nonroll add, cpr multiplier, deposit beta extra, hqla depletion share, credit spread shock, fx change, credit loss rate
sc=[
('Base',0,0,0,0,1,0,0,0,0,0),
('Parallel up',.02,.02,0,0,1,0,0,0,0,0),
('Parallel down',-.02,-.02,0,0,1,0,0,0,0,0),
('Steepening',-.01,.015,0,0,1,0,0,0,0,0),
('Flattening',.015,-.01,0,0,1,0,0,0,0,0),
('Short-rate shock',.025,0,0,0,1,0,0,0,0,0),
('Long-rate shock',0,.025,0,0,1,0,0,0,0,0),
('Deposit runoff',0,0,.20,0,1,0,0,0,0,0),
('Wholesale disruption',0,0,0,.65,1,0,0,0,0,0),
('Accelerated prepayments',-.005,-.005,0,0,3,0,0,0,0,0),
('Deposit repricing pressure',.01,.01,0,0,1,.35,0,0,0,0),
('Government bond deterioration',.01,.02,0,0,1,0,.15,0,0,0),
('Corporate credit deterioration',0,0,0,0,1,0,0,.025,0,.025),
('FX shock',0,0,0,0,1,0,0,0,.15,0),
('Liquidity buffer depletion',0,0,0,0,1,0,.40,0,0,0),
('Bank-specific stress',.01,.01,.15,.4,1, .2,.15,.01,.05,.01),
('Market-wide liquidity stress',.015,.025,.10,.50,1, .2,.20,.015,.10,.015),
('Combined adverse',.025,.035,.25,.75,2,.35,.30,.03,.15,.035)]
cols=['scenario','short_shift','long_shift','deposit_runoff_add','wholesale_runoff_add','cpr_multiplier','deposit_beta_add','hqla_depletion','credit_spread_shift','fx_shift','credit_loss_rate']
SC=save('liquidity_scenarios',pd.DataFrame(sc,columns=cols))
# discounted whole monthly projected cash flows. INR curve shocks applied to both currencies as illustrative simultaneous same shock.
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
ss=[]; dd=[]; daily=[]
for s in sc:
 a,b,c=evaluate(s);ss.append(a);dd+=b;daily+=c
ST=pd.DataFrame(ss); ST['delta_eve_inr_m']=ST.eve_inr_m-EVE;ST['delta_nii_inr_m']=ST.nii_12m_inr_m-NII; ST=save('expected_stress_results',ST)
SD=save('stress_position_detail',dd); DL=save('daily_liquidity',daily)
# Liquidity base inputs extracted per position
base=ss[0]; asf=float(V.asf_inr_m.sum());rsf=float(V.rsf_inr_m.sum())
assert abs(base['eve_inr_m']-EVE)<1e-8 and abs(base['nii_12m_inr_m']-NII)<1e-8
# History and forecast: synthetic constant composition scaling grows towards snapshot, then 0.5% monthly; funding and assets scale in balance including equity
hist=[]; deps=[]
for i in range(36):
 d=date+pd.DateOffset(months=i-23); scale=(1.005)**(i-23); global_shift=0 if i>=23 else .003*math.sin((i-23)/5)
 a=A*scale; l=L*scale;e=(A-L)*scale; ea=EA*scale
 ii=float(np.sum(B[asset]*(R[asset]+beta[asset]*global_shift))*scale/12);ie=float(np.sum(B[liab]*(R[liab]+beta[liab]*global_shift))*scale/12)
 hist.append(dict(month=d.strftime('%Y-%m'),series='synthetic history' if i<24 else 'forecast',scale=scale,assets_inr_m=a,liabilities_inr_m=l,equity_inr_m=e,earning_assets_inr_m=ea,interest_income_inr_m=ii,interest_expense_inr_m=ie,nii_inr_m=ii-ie,nim_annualised=(ii-ie)*12/ea,cost_of_funds=ie*12/l,yield_on_earning_assets=ii*12/ea))
 for g in ['Current accounts','Savings accounts','Fixed deposits']:
  bal=float(D.loc[D.category==g,'balance_inr_m'].sum()*scale); deps.append(dict(month=d.strftime('%Y-%m'),series='synthetic history' if i<24 else 'forecast',category=g,balance_inr_m=bal))
H=save('historical_financial_performance',hist); DEP=save('deposit_history',deps)
FTP=.064; LP=.004
F=save('segment_ftp',pd.DataFrame([dict(category=g,side=side,balance_inr_m=B[D.category.eq(g)].sum(),annual_interest_inr_m=(B*R)[D.category.eq(g)].sum(),transfer_rate=FTP+LP if side=='A' else FTP,contribution_inr_m=(1 if side=='A' else -1)*((B*R)[D.category.eq(g)].sum()-B[D.category.eq(g)].sum()*(FTP+LP if side=='A' else FTP)),expected_credit_loss_inr_m=float((B*D.pd*D.lgd)[D.category.eq(g)].sum())) for side,g,*_ in spec if side!='E']))
# hedge examples fixed-rate pay/receive float approximation; swaps use annuity from curve (positive pay-fixed shift P&L); FRA and futures linear; FX forward and currency swap linear spot sensitivity. No existing derivative balances double-counted.
ann=float(np.sum(np.exp(-np.interp(np.arange(.5,5.01,.5),curve.maturity_years,curve.continuous_spot_rate)*np.arange(.5,5.01,.5))*.5))
hedges=[('IRS pay fixed',600,ann*.0001,0,1.2),('FRA pay fixed',200,.5*.0001,0,.15),('Short rate futures',150,.25*.0001,0,.08),('Short bond futures',250,4.5*.0001,0,.2),('Currency swap pay USD',150,0,-1,.4),('FX forward sell USD',100,0,-1,.15)]
HD=save('treasury_positions',[dict(hedge_id=f'H{i+1:02}',instrument=n,notional_inr_m=no,rate_gain_per_up_1bp_inr_m=no*d,fx_gain_per_unit_shift_inr_m=no*f,annual_cost_inr_m=c,source='illustrative overlay; SWAPEX/FOREXIA conventions') for i,(n,no,d,f,c) in enumerate(hedges)])
HDs=save('expected_hedge_results',[dict(shock_bp=bp,fx_shift=xx,prehedge_change_inr_m=-float(S@dv)*bp+float(S@(pv0*foreign))*xx,overlay_gain_inr_m=HD.rate_gain_per_up_1bp_inr_m.sum()*bp+HD.fx_gain_per_unit_shift_inr_m.sum()*xx,posthedge_change_inr_m=-float(S@dv)*bp+float(S@(pv0*foreign))*xx+HD.rate_gain_per_up_1bp_inr_m.sum()*bp+HD.fx_gain_per_unit_shift_inr_m.sum()*xx,annual_cost_inr_m=HD.annual_cost_inr_m.sum()) for bp,xx in [(100,0),(-100,0),(200,.15),(-200,-.15),(0,.1)]])
# simulation: 20k correlated paths, monthly normal shocks for OU rate, logit removal proxy for deposit runoff, funding spread and liquidity. 
N=20000; simrng=np.random.default_rng(5302); corr=np.array([[1,.25,.4],[.25,1,.55],[.4,.55,1]])
chol=np.linalg.cholesky(corr); z=simrng.standard_normal((N,12,3))@chol.T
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
SIM=save('simulation_paths',pd.DataFrame(dict(path_id=np.arange(1,N+1),terminal_rate_shift=rr[:,-1],cumulative_deposit_withdrawal_proxy_inr_m=cumulative,mean_funding_spread=funding.mean(1),nii_inr_m=simnii,eve_inr_m=simeve,survival_months_capped_12=min_surv)))
Q=save('simulation_summary',[dict(metric=k,mean=float(SIM[k].mean()),p01=float(SIM[k].quantile(.01)),p05=float(SIM[k].quantile(.05)),median=float(SIM[k].median()),p95=float(SIM[k].quantile(.95)),p99=float(SIM[k].quantile(.99))) for k in ['terminal_rate_shift','nii_inr_m','eve_inr_m','survival_months_capped_12']])
save('simulation_survival',[dict(month=m,probability_surviving=float(np.mean(min_surv>=m))) for m in range(1,13)])
# reference tests per position, scenario and explicit boundaries. Expected from separate transparent scalar expressions / exported results; application fields blank.
tests=[]
def test(group,inputs,formula,expected,tol=1e-7,error=''):
 tests.append(dict(test_id=f'ALM{len(tests)+1:04}',category=group,inputs=json.dumps(inputs,separators=(',',':')),formula=formula,expected=expected,tolerance=tol,expected_error=error,application_actual='',application_status=''))
for i,row in D.iterrows():
 id=row.position_id; vals={'position_id':id,'balance':B[i],'coupon':R[i],'months':int(T[i]),'side':row.side}
 test('FX conversion',{**vals,'native':row.balance_native_m,'fx':row.fx_inr},'native * FX',B[i])
 test('Annual interest',vals,'balance * rate',B[i]*R[i])
 test('Principal cash flows',vals,'sum principal, excluding equity',B[i] if not eq[i] else 0)
 test('HQLA',{**vals,'haircut':h[i]},'asset balance * (1-haircut)',V.hqla_inr_m[i])
 test('ASF',{**vals,'weight':w[i]},'funding/equity balance * ASF weight',V.asf_inr_m[i])
 test('RSF',{**vals,'weight':w[i]},'asset balance * RSF weight',V.rsf_inr_m[i])
 test('PV',vals,'sum discounted CF using base curve; equity excluded',pv0[i])
 test('DV01',vals,'(PV(-1bp)-PV(+1bp))/2',dv[i])
 test('Duration',vals,'DV01/(PV*0.0001); 0 if excluded',dur[i])
 test('Convexity',vals,'(PV(-1bp)+PV(+1bp)-2PV)/(PV*1e-8)',conv[i],1e-4)
for a in ss:
 for k,f in [('eve_inr_m','sum signed scenario PV'),('nii_12m_inr_m','signed annual interest - replacement premium'),('lcr','HQLA / capped net outflows'),('nsfr','ASF / RSF'),('survival_days_capped_90','first deficit day minus 1 or 90'),('liquidity_buffer_30d_inr_m','HQLA - net outflow')]:
  test(k,{'scenario':a['scenario']},f,a[k])
test('Balance sheet',{'assets':A,'liabs':L,'equity':float(B[eq].sum())},'A-L-E',0)
for gross,inf in [(100,90),(100,25),(100,75),(0,0),(1,10)]:
 test('Inflow cap',{'gross':gross,'inflow':inf},'gross - min(inflow,0.75*gross)',gross-min(inf,.75*gross))
for bad in [{'balance':-1},{'haircut':1.1},{'beta':-0.1},{'month':-1},{'currency':'XYZ'},{'runoff':1.01},{'fx':0},{'duplicate_id':'P001'},{'correlation':1.2},{'missing_rate':None}]:
 test('Invalid input',bad,'reject invalid or missing input',None,0,'VALIDATION_ERROR')
test('Zero LCR denominator',{'HQLA':100,'net_outflow':0},'undefined ratio',None,0,'UNDEFINED_RATIO')
test('Zero RSF',{'ASF':100,'RSF':0},'undefined ratio',None,0,'UNDEFINED_RATIO')
VAL=save('validation_cases',tests)
metrics=dict(assets=A,liabilities=L,equity=float(B[eq].sum()),EVE=EVE,NII=NII,NIM=NII/EA,EA=EA,DV01=float(S@dv),asset_duration=float(np.sum(pv0[asset]*dur[asset])/pv0[asset].sum()),liability_duration=float(np.sum(pv0[liab]*dur[liab])/pv0[liab].sum()),LCR=base['lcr'],NSFR=base['nsfr'],HQLA=base['hqla_inr_m'],survival=base['survival_days_capped_90'],cases=len(VAL),positions=len(D))
(P/'metrics.json').write_text(json.dumps(metrics,indent=2))
assert abs(A-L-B[eq].sum())<1e-9
assert np.max(np.abs(CF.groupby('position_id').principal_inr_m.sum().reindex(D[~eq].position_id).to_numpy()-B[~eq]))<1e-7
assert np.max(np.abs(DL.opening_buffer_inr_m-DL.net_daily_outflow_inr_m-DL.closing_buffer_inr_m))<1e-7
print(metrics); print(ST[['scenario','delta_eve_inr_m','delta_nii_inr_m','lcr','nsfr']].to_string(index=False));print('reference checks: balance, principal, cash reconciliation passed')
# Additional analytical views and explicit behavioural schedules
contractP,contractI=flows(C,R[:,None])
save('contractual_cashflows',[dict(position_id=D.position_id[i],side=D.side[i],month=int(m),principal_inr_m=float(contractP[i,j]),interest_inr_m=float(contractI[i,j])) for i in range(len(D)) if not eq[i] for j,m in enumerate(months) if m<=C[i]]+[dict(position_id=D.position_id[i],side=D.side[i],month=0,principal_inr_m=B[i],interest_inr_m=0) for i in range(len(D)) if C[i]==0 and not eq[i]])
beh=[]
for i in np.flatnonzero(nmd|term|lending):
 # separate alternative exponential runoff educational schedule; does not feed bullet EVE.
 decay=.12 if nmd[i] and D.stable[i] else .55 if nmd[i] else .04 if term[i] else D.annual_cpr[i]
 mdr=1-(1-decay)**(1/12); rem=B[i]
 for m in range(1,61):
  draw=rem*mdr if nmd[i] or m<C[i] else rem if m==C[i] else 0
  migration=draw*.2 if nmd[i] else 0
  beh.append(dict(position_id=D.position_id[i],month=m,annual_decay=decay,monthly_decay=mdr,opening_inr_m=rem,runoff_inr_m=draw,migration_to_term_inr_m=migration,external_runoff_inr_m=draw-migration,closing_inr_m=rem-draw))
  rem-=draw
BE=save('behavioural_decay',beh)
con=[]
for key in ['category','counterparty','currency']:
 for g,b in D[D.side=='L'].groupby(key).balance_inr_m.sum().items():
  con.append(dict(group_type=key,group=g,balance_inr_m=b,share=b/L))
CO=save('funding_concentration',con)
# profile-derived duration gap measured on PV, positive fixed-CF duration = loss on up shock
maturity_asset=float(np.sum(B[asset]*T[asset]/12)/A);maturity_liab=float(np.sum(B[liab]*T[liab]/12)/L)
metrics.update(pv_assets=float(pv0[asset].sum()),pv_liabilities=float(pv0[liab].sum()),duration_gap=metrics['asset_duration']-metrics['liability_duration']*pv0[liab].sum()/pv0[asset].sum(),weighted_asset_maturity=maturity_asset,weighted_liability_maturity=maturity_liab,asset_repricing_1y=float(B[asset&(K<=12)].sum()),liability_repricing_1y=float(B[liab&(K<=12)].sum()),funding_hhi=float(np.sum(CO[CO.group_type=='counterparty'].share**2)),funding_cost=float((B*R)[liab].sum()/L),asset_yield=float((B*R)[asset].sum()/EA),ftp_net=float(F.contribution_inr_m.sum()),ftp_risk_adjusted=float((F.contribution_inr_m-F.expected_credit_loss_inr_m).sum()))
(P/'metrics.json').write_text(json.dumps(metrics,indent=2))
save('expected_bank_metrics',[dict(metric=k,value=v) for k,v in metrics.items()])
# isolated 1bp curve sensitivity at six key-rate knots; piecewise linear weight functions sum to unity.
knots=np.array([.25,1,2,5,10,30]); ks=[]
for j,k in enumerate(knots):
 bump=np.interp(t,knots,np.eye(len(knots))[j])*.0001
 plus=((baseP+baseI)*np.exp(-(rates+bump)*t)).sum(1)+B*(T==0)*(~eq)
 minus=((baseP+baseI)*np.exp(-(rates-bump)*t)).sum(1)+B*(T==0)*(~eq)
 ks.append(dict(tenor_years=k,asset_dv01_inr_m=float(((minus-plus)/2)[asset].sum()),liability_dv01_inr_m=float(((minus-plus)/2)[liab].sum()),eve_dv01_inr_m=float(S@((minus-plus)/2))))
save('key_rate_sensitivity',ks)
print('additional views:',len(BE),len(CO),metrics['duration_gap'])
