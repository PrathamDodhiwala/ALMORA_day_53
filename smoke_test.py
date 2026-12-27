"""Test local HTTP interface and reconcile model results against delivered reference tables."""
import json,subprocess,sys,time,urllib.request,urllib.error
from pathlib import Path
from engine import *
p=subprocess.Popen([sys.executable,'app.py','--no-browser','--port','8065'],cwd=Path(__file__).parent,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
url='http://127.0.0.1:8065'
try:
    for _ in range(120):
        try:
            with urllib.request.urlopen(url,timeout=.5) as r:assert b'ALMORA' in r.read()
            break
        except OSError:time.sleep(.25)
    else:raise RuntimeError('Server failed to start')
    def get(path):
        with urllib.request.urlopen(url+path,timeout=120) as r:return r.read()
    def call(op,v):
        req=urllib.request.Request(url+'/api/'+op,data=json.dumps(v).encode(),headers={'Content-Type':'application/json'})
        with urllib.request.urlopen(req,timeout=120) as r:return json.load(r)
    assert b'function overview' in get('/app.js') and b'--orange' in get('/style.css')
    d=json.loads(get('/api/data'));assert len(d['positions'])==61 and len(d['stress'])==18
    assert len(d['validation'])==736 and all(r['status']=='PASS' for r in d['validation'])
    a=call('scenario',{'scenario':'Combined adverse'});assert a['summary']['lcr']<1 and a['summary']['survival_days_capped_90']==19
    b=call('scenario',{'overrides':{'short_shift':.01,'long_shift':.01}});assert b['summary']['eve_inr_m']!=d['metrics']['EVE']
    h=call('hedge',{'bp':100,'scales':{'H01':0}});assert h['post']<d['hedge']['post']
    s=call('simulation',{'paths':1000,'seed':42});assert s['paths']==1000
    for op,params in [('scenario',{'overrides':{'deposit_runoff_add':1.1}}),('simulation',{'paths':1000,'correlation':[[1,.9,.9],[.9,1,-.9],[.9,-.9,1]]})]:
        try:call(op,params)
        except urllib.error.HTTPError as e:assert e.code==422
        else:raise AssertionError('Invalid input accepted')
    print('HTTP smoke tests passed.')
finally:p.terminate();p.wait()
ref=read('expected_stress_results')
results=pd.DataFrame([deal(k)['summary'] for k in SC.scenario])
for col in ref.columns[1:]:np.testing.assert_allclose(results[col],ref[col],atol=1e-7,rtol=1e-9,equal_nan=True)
ref=read('simulation_summary');sim=pd.DataFrame(simulation()['summary'])
for col in ref.columns[1:]:np.testing.assert_allclose(sim[col],ref[col],atol=1e-7,rtol=1e-9)
for col in ['base_pv_inr_m','dv01_inr_m','yearly_interest_inr_m']:
    np.testing.assert_allclose(V[col],read('expected_valuation_sensitivity')[col],atol=1e-7,rtol=1e-9)
print('All 18 stress scenarios, valuation and seeded simulation statistics reconciled.')
