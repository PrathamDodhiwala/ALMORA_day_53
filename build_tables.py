import pandas as pd,json,numpy as np
from pathlib import Path
P=Path(__file__).resolve().parent
def rd(n):return pd.read_csv(P/(n+'.csv')).fillna('')
def mat(d):return [list(d.columns)]+d.values.tolist()
D=rd('position_master'); V=rd('expected_valuation_sensitivity'); M=json.loads((P/'metrics.json').read_text()); S=rd('expected_stress_results')
tabs={}
def tab(name,rows,kind='reference'):tabs[name]={'kind':kind,'rows':rows}
def csv(name,file,kind='reference'):tab(name,mat(rd(file)),kind)
def letter(n):
 s=''
 while n: n,r=divmod(n-1,26);s=chr(65+r)+s
 return s
# all table headers row5; data rows 6+
def source(name,row,col):return f"'{name}'!{letter(col+2)}{row+6}"
def link(name,row,col):return '='+source(name,row,col)
def rng(name,col,n):return f"'{name}'!${letter(col+2)}$6:${letter(col+2)}${n+5}"
# summary first
tab('Overview', [['Metric','Value','Units'],['Total assets','=SUMIF(Positions!C6:C66,"A",Positions!H6:H66)','INR m'],['Total liabilities','=SUMIF(Positions!C6:C66,"L",Positions!H6:H66)','INR m'],['Equity','=SUMIF(Positions!C6:C66,"E",Positions!H6:H66)','INR m'],['Balance residual','=C6-C7-C8','INR m'],['EVE',"='EVE'!C8",'INR m'],['Annual NII',"='NII'!C8",'INR m'],['NIM',"='Margin'!C8",'decimal'],['Fixed cash-flow DV01',"='DV01'!C8",'INR m per bp'],['LCR',"='LCR'!C9",'ratio'],['NSFR',"='NSFR'!C8",'ratio'],['Stress reference','See Stress results','Python snapshot'],['Source classification','Synthetic','No regulatory compliance conclusion']],'output')
tab('Assumptions',[['Input','Value','Meaning'],['Valuation date','2026-12-23','Synthetic snapshot'],['BP',.0001,'decimal'],['FTP base',.064,'annual rate'],['Liquidity premium',.004,'asset FTP add-on'],['Inflow cap',.75,'share of gross outflows'],['Replacement rate',.074,'annual rate'],['Horizon days',90,'cap'],['Model convention','monthly bullet','rebuild if tenor changes']],'input')
csv('Positions','position_master','input')
# core CF sorted, precomputed row layout and live pricing per coupon and balance
cf=rd('behavioural_cashflows').sort_values(['position_id','month']); y=rd('yield_curves'); ym={(r.currency,int(r.maturity_month)):i for i,r in y.iterrows()}
ids={r.position_id:i for i,r in D.iterrows()}; cfrows=[['Position','Side','Month','Opening INR m','Principal INR m','Interest INR m','Spot rate','PV INR m','PV up 1bp','PV down 1bp']]
cfidx={}
for j,r in enumerate(cf.itertuples(),6):
 i=ids[r.position_id]; p=i+6; cur=D.iloc[i].currency; m=int(r.month);cfidx.setdefault(r.position_id,[]).append(j)
 cfrows.append([r.position_id,r.side,m,f'=Positions!H{p}',f'=IF(D{j}=Positions!M{p},E{j},0)',f'=IF(D{j}=0,0,IF(D{j}<=Positions!M{p},E{j}*Positions!J{p}/12,0))',0 if m==0 else link('Yield curves',ym[cur,m],2),f'=(F{j}+G{j})*EXP(-H{j}*D{j}/12)',f'=(F{j}+G{j})*EXP(-(H{j}+Assumptions!C7)*D{j}/12)',f'=(F{j}+G{j})*EXP(-(H{j}-Assumptions!C7)*D{j}/12)'])
# note col mapping: Positions B=position_id C side D category E counterparty F ccy G FX H balance I native J coupon K contract L behaviour M reset! fix.
for r in cfrows[1:]:
 for q in (4,5):r[q]=r[q].replace('Positions!M','Positions!L')
tab('PV cash flows',cfrows,'build')
pvr=[['Position','Side','Balance INR m','PV INR m','PV up','PV down','DV01','Duration','Convexity','Annual interest','HQLA','ASF','RSF','Effective maturity y','Repricing months','Category','Currency']]
for i,r in D.iterrows():
 j=i+6; seq=cfidx.get(r.position_id,[]); sums=[f"=SUM('PV cash flows'!{c}{seq[0]}:{c}{seq[-1]})" if seq else 0 for c in 'IJK']
 # positions columns: N beta O stable P cpr Q pd R lgd S haircut T weight U runoff
 pvr.append([link('Positions',i,0),link('Positions',i,1),link('Positions',i,6),*sums,f'=(G{j}-F{j})/2',f'=IF(E{j}=0,0,H{j}/(E{j}*Assumptions!C7))',f'=IF(E{j}=0,0,(F{j}+G{j}-2*E{j})/(E{j}*Assumptions!C7^2))',f'=D{j}*Positions!J{j}',f'=IF(C{j}="A",D{j}*(1-Positions!S{j}),0)',f'=IF(C{j}="A",0,D{j}*Positions!T{j})',f'=IF(C{j}="A",D{j}*Positions!T{j},0)',f'=Positions!L{j}/12',f'=Positions!M{j}',link('Positions',i,2),link('Positions',i,4)])
tab('Position analytics',pvr,'build')
def sums(col,side):return f'SUMIF(\'Position analytics\'!C6:C66,"{side}",\'Position analytics\'!{col}6:{col}66)'
def lines(name,rows):tab(name,[['Metric','Value','Units']]+rows,'build')
lines('EVE',[['Asset PV','='+sums('E','A'),'INR m'],['Liability PV','='+sums('E','L'),'INR m'],['EVE','=C6-C7','INR m']])
lines('NII',[['Interest income','='+sums('K','A'),'INR m'],['Interest expense','='+sums('K','L'),'INR m'],['Net interest income','=C6-C7','INR m']])
lines('Margin',[['NII',"='NII'!C8",'INR m'],['Earning assets','=SUMIFS(Positions!H6:H66,Positions!C6:C66,"A",Positions!J6:J66,">0")','INR m'],['NIM','=IFERROR(C6/C7,"n.a.")','decimal'],['Cost of funds',"='NII'!C7/Overview!C7",'decimal'],['Earning asset yield',"='NII'!C6/C7",'decimal']])
lines('DV01',[['Asset DV01','='+sums('H','A'),'INR m/bp'],['Liability DV01','='+sums('H','L'),'INR m/bp'],['EVE DV01','=C6-C7','INR m/bp']])
lines('Duration gap',[['Asset duration','=DV01!C6/(EVE!C6*Assumptions!C7)','years'],['Liability duration','=DV01!C7/(EVE!C7*Assumptions!C7)','years'],['Duration gap','=C6-C7*EVE!C7/EVE!C6','years'],['Asset average maturity','=SUMPRODUCT(\'Position analytics\'!D6:D37,\'Position analytics\'!O6:O37)/Overview!C6','years'],['Liability average maturity','=SUMPRODUCT(\'Position analytics\'!D38:D65,\'Position analytics\'!O38:O65)/Overview!C7','years']])
lines('Convexity',[['Asset PV up','='+sums('F','A'),'INR m'],['Asset PV down','='+sums('G','A'),'INR m'],['Liability PV up','='+sums('F','L'),'INR m'],['Liability PV down','='+sums('G','L'),'INR m'],['EVE curvature','=((C6-C8)+(C7-C9)-2*EVE!C8)/Assumptions!C7^2','INR m per rate squared']])
lines('HQLA',[['HQLA',"=SUM('Position analytics'!L6:L66)",'INR m'],['Cash and central bank','=SUMIF(Positions!D6:D66,"Cash and central bank",Positions!H6:H66)','INR m'],['Government after haircut','=C6-C7','INR m']])
# live base outflow / inflow calculation
liq=[['Position','Side','Gross outflow','Eligible inflow','ASF','RSF']]
for i,r in D.iterrows():
 j=i+6; isloan=int(str(r.category).endswith('loans'))
 liq.append([r.position_id,r.side,f'=IF(C{j}="L",Positions!H{j}*Positions!U{j},0)',f'=IF(AND(C{j}="A",Positions!S{j}=1),Positions!H{j}*(IF(Positions!L{j}<=1,1,0)+Positions!J{j}/12)*{.5 if isloan else 1},0)',f"='Position analytics'!M{j}",f"='Position analytics'!N{j}"])
tab('Liquidity detail',liq,'build')
lines('LCR',[['HQLA',"='HQLA'!C6",'INR m'],['Gross outflow',"=SUM('Liquidity detail'!D6:D66)",'INR m'],['Eligible inflow',"=SUM('Liquidity detail'!E6:E66)",'INR m'],['LCR','=IFERROR(C6/(C7-MIN(C8,C7*Assumptions!C10)),"n.a.")','ratio'],['Net outflow','=C7-MIN(C8,C7*Assumptions!C10)','INR m'],['Liquidity buffer','=C6-C10','INR m']])
lines('NSFR',[['ASF',"=SUM('Liquidity detail'!F6:F66)",'INR m'],['RSF',"=SUM('Liquidity detail'!G6:G66)",'INR m'],['NSFR','=IFERROR(C6/C7,"n.a.")','ratio']])
csv('Balance sheet','bank_balance_sheet')
csv('Yield curves','yield_curves','input')
csv('Contract cash flows','contractual_cashflows')
# three live profile formulas using sumifs against months bounds
for name,col in [('Contract gaps','K'),('Behaviour gaps','L'),('Repricing gaps','M')]:
 rr=[['Bucket','Lower excl','Upper incl','Assets','Liabilities','Gap','Cumulative']]
 for i,(label,lo,hi) in enumerate(zip(['Overnight','2-30 days','1-3 months','3-6 months','6-12 months','1-3 years','3-5 years','>5 years'],[-1,0,1,3,6,12,36,60],[0,1,3,6,12,36,60,1000]),6):
  def f(side):return f'=SUMIFS(Positions!H6:H66,Positions!C6:C66,"{side}",Positions!{col}6:{col}66,">"&C{i},Positions!{col}6:{col}66,"<="&D{i})'
  rr.append([label,lo,hi,f('A'),f('L'),f'=E{i}-F{i}',f'=SUM(G6:G{i})'])
 tab(name,rr,'build')
csv('Key rate sensitivities','key_rate_sensitivity')
csv('Behavioural decay','behavioural_decay')
csv('Funding concentration','funding_concentration')
csv('Deposit history','deposit_history')
hist=rd('historical_financial_performance'); hh=hist[hist.series=='synthetic history'];tab('History',mat(hh))
forecast=[['Month','Scale','Assets','Liabilities','Equity','Earning assets','Income','Expense','NII','NIM','Cost of funds','Asset yield']]
for i,r in hist[hist.series=='forecast'].reset_index(drop=True).iterrows():
 j=i+6;forecast.append([r.month,r.scale,f'=C{j}*Overview!C6',f'=C{j}*Overview!C7',f'=C{j}*Overview!C8',f'=C{j}*Margin!C7',f'=C{j}*NII!C6/12',f'=C{j}*NII!C7/12',f'=H{j}-I{j}',f'=J{j}*12/G{j}',f'=I{j}*12/E{j}',f'=H{j}*12/G{j}'])
tab('Forecast',forecast,'build')
ftp=rd('segment_ftp'); rr=[list(ftp.columns)+['risk_adjusted_contribution']]
for idx,r in ftp.iterrows():
 j=idx+6;rr.append([r.category,r.side,f'=SUMIF(Positions!D6:D66,B{j},Positions!H6:H66)',f'=SUMIF(\'Position analytics\'!Q6:Q66,B{j},\'Position analytics\'!K6:K66)',f'=Assumptions!C8+IF(C{j}="A",Assumptions!C9,0)',f'=IF(C{j}="A",1,-1)*(E{j}-D{j}*F{j})',r.expected_credit_loss_inr_m,f'=G{j}-H{j}'])
tab('FTP',rr,'build')
csv('Scenario inputs','liquidity_scenarios','input')
csv('Stress results','expected_stress_results')
csv('Stress positions','stress_position_detail')
csv('Daily liquidity','daily_liquidity')
csv('Hedge positions','treasury_positions')
csv('Hedge comparison','expected_hedge_results')
csv('Simulation summary','simulation_summary')
csv('Simulation survival','simulation_survival')
tab('Simulation settings',[['Parameter','Value'],['Paths',20000],['Seed',5302],['Monthly steps',12],['Mean reversion',.8],['Annual rate volatility',.012],['Rate-withdrawal correlation',.25],['Rate-funding correlation',.4],['Withdrawal-funding correlation',.55],['Method','OU Euler; clipped normal shocks; local EVE proxy']],'input')
lines('Checks',[['Balance residual','=Overview!C9','INR m'],['PV vs Python reference',f'=EVE!C8-{M["EVE"]:.12f}','INR m'],['NII vs Python reference',f'=NII!C8-{M["NII"]:.12f}','INR m'],['LCR vs Python reference',f'=LCR!C9-{M["LCR"]:.12f}','ratio'],['NSFR vs Python reference',f'=NSFR!C8-{M["NSFR"]:.12f}','ratio'],['Principal reconciliation',"=SUM('PV cash flows'!F6:F"+str(len(cfrows)+4)+")-Overview!C6-Overview!C7",'INR m']])
tab('START.HERE',[['Task','Instruction'],['Source data','Positions and Yield curves are synthetic editable inputs.'],['Model recalculation','Balance, coupons, PV, income, liquidity, gaps and FTP formulas update.'],['Structural edits','Regenerate reference.py and workbook tables if maturity or IDs change.'],['Snapshots','Scenario, decay, hedge and stochastic sheets are Python reference snapshots; rerun code to refresh.'],['Validation','Application outputs remain blank. Run independent implementation against the CSV tests.']])
print(len(tabs),list(tabs))
# actual count 38? 
def clean(x):
 if isinstance(x,np.generic):return x.item()
 raise TypeError(str(type(x)))
(P/'workbook_tables.json').write_text(json.dumps(tabs,default=clean,allow_nan=False))
val=rd('validation_cases');(P/'validation_tables.json').write_text(json.dumps({'Validation cases':{'kind':'reference','rows':mat(val)}},default=clean))
dd=[]
for f in sorted(P.glob('*.csv')):
 d=pd.read_csv(f); 
 for col in d.columns:
  unit='INR million' if 'inr_m' in col else 'decimal ratio/rate' if any(k in col for k in ['rate','share','beta','lgd','pd','haircut','ratio','weight','lcr','nsfr','nim','shift','probability']) else 'month index' if 'month' in col else 'days' if 'day' in col else 'as named'
  dd.append([f.name,col,str(d[col].dtype),unit,'Blank only where not applicable / pending' if d[col].isna().any() else 'Required',col.replace('_',' ')])
(P/'dictionary_tables.json').write_text(json.dumps({'Field dictionary':{'kind':'reference','rows':[['Dataset','Field','Type','Unit','Missing policy','Description']]+dd}}))
