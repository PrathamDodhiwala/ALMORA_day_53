from http.server import SimpleHTTPRequestHandler,ThreadingHTTPServer
from pathlib import Path
import argparse,threading,webbrowser
from engine import *
from validate import run
def clean(x):
    if isinstance(x,dict):return {k:clean(v) for k,v in x.items()}
    if isinstance(x,(list,tuple,np.ndarray)):return [clean(v) for v in x]
    if isinstance(x,np.generic):x=x.item()
    if isinstance(x,float) and not np.isfinite(x):return None
    return x
def rec(x):return x.to_dict('records')
@lru_cache
def data():
    return dict(metrics=aggregate(),positions=rec(D.merge(V,on='position_id')),balance=rec(D.groupby(['side','category'],sort=False).balance_inr_m.sum().reset_index()),gaps=gaps(C,'contractual')+gaps(T,'behavioural')+gaps(K,'repricing'),scenarios=rec(SC),base=deal(),stress=[deal(n)['summary'] for n in SC.scenario],keyrates=key_rates(),curves=rec(read('yield_curves')),history=rec(read('historical_financial_performance')),deposits=rec(read('deposit_history')),decay=rec(read('behavioural_decay')),concentration=rec(read('funding_concentration')),ftp=rec(read('segment_ftp')),hedge=hedge(),simulation=simulation(),validation=rec(run()))
def endpoint(op,p):
    if op=='scenario':return deal(p.get('scenario','Base'),p.get('overrides'))
    if op=='hedge':return hedge(p.get('bp',100),p.get('fx',0),p.get('scales'))
    if op=='simulation':return simulation(p.get('paths',20000),p.get('seed',5302),p.get('correlation'))
    raise ValueError('unknown endpoint')
class Handler(SimpleHTTPRequestHandler):
    def __init__(self,*a,**kw):super().__init__(*a,directory=str(Path(__file__).parent/'web'),**kw)
    def send(self,x,status=200):
        b=json.dumps(clean(x),allow_nan=False).encode();self.send_response(status);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(b)));self.end_headers();self.wfile.write(b)
    def do_GET(self):
        if self.path=='/api/data':
            try:self.send(data())
            except Exception as e:self.send({'error':str(e)},500)
        else:super().do_GET()
    def do_POST(self):
        try:
            n=int(self.headers.get('Content-Length',0))
            if n>1000000:raise ValueError('request too large')
            self.send(endpoint(self.path[5:],json.loads(self.rfile.read(n))))
        except Exception as e:self.send({'error':str(e)},422)
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--port',type=int,default=8050);a.add_argument('--no-browser',action='store_true');p=a.parse_args()
    server=ThreadingHTTPServer(('127.0.0.1',p.port),Handler);url=f'http://127.0.0.1:{p.port}';print('ALMORA — '+url,flush=True)
    if not p.no_browser:threading.Timer(.8,lambda:webbrowser.open(url)).start()
    try:server.serve_forever()
    except KeyboardInterrupt:server.server_close()
