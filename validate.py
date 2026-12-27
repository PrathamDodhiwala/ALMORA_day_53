from engine import *
def execute(c,x):
    if c=='Invalid input':
        k,v=next(iter(x.items()))
        if k=='correlation':simulation(1000,5302,[[1,v,0],[v,1,0],[0,0,1]])
        else:
            d=D.copy()
            key={'balance':'balance_inr_m','haircut':'hqla_haircut','beta':'beta','month':'contract_months','currency':'currency','runoff':'lcr_runoff','fx':'fx_inr','duplicate_id':'position_id','missing_rate':'annual_coupon'}[k]
            d.loc[1,key]=v;validate_positions(d)
        return None
    if c=='Zero LCR denominator':return safe_ratio(x['HQLA'],x['net_outflow'])
    if c=='Zero RSF':return safe_ratio(x['ASF'],x['RSF'])
    if c=='Balance sheet':return A-L-B[eq].sum()
    if c=='Inflow cap':return x['gross']-min(x['inflow'],.75*x['gross'])
    if 'scenario' in x:return deal(x['scenario'])['summary'][c]
    i=int(D.index[D.position_id==x['position_id']][0])
    if c=='FX conversion':return D.balance_native_m[i]*D.fx_inr[i]
    if c=='Principal cash flows':return baseP[i].sum()+B[i]*(T[i]==0)*(not eq[i])
    k={'Annual interest':'yearly_interest_inr_m','HQLA':'hqla_inr_m','ASF':'asf_inr_m','RSF':'rsf_inr_m','PV':'base_pv_inr_m','DV01':'dv01_inr_m','Duration':'effective_modified_duration','Convexity':'convexity'}[c]
    return V[k][i]
@lru_cache
def run():
    rows=[]
    for r in read('validation_cases').itertuples():
        actual=None;ok=False
        try:
            actual=execute(r.category,json.loads(r.inputs))
            ok=(actual is None and r.expected_error=='UNDEFINED_RATIO') or (pd.isna(r.expected_error) and actual is not None and abs(actual-float(r.expected))<=r.tolerance)
        except ValueError:
            actual='VALIDATION_ERROR';ok=r.expected_error=='VALIDATION_ERROR'
        rows.append(dict(test_id=r.test_id,category=r.category,expected=r.expected if pd.isna(r.expected_error) else r.expected_error,actual=actual,tolerance=r.tolerance,status='PASS' if ok else 'FAIL'))
    return pd.DataFrame(rows)
if __name__=='__main__':
    r=run();r.to_csv('validation_results.csv',index=False);print(r.status.value_counts());print(r[r.status=='FAIL'].head(10))
