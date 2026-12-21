"""Cross-check compact logging and checkpoint restarts against the sealed short runs."""
from scripts.sail_peer_all17 import *
from tempfile import TemporaryDirectory
def check(a):
    plan=read(ROOT/'plan.json')
    c=next(c for c in plan['cases'] if c['route']==peer.ROUTE and c['day']==DAYS[0] and c['variant']=='nominal')
    with TemporaryDirectory(dir=ROOT) as td:
        root=Path(td)
        part=run_one(c,a,root,stop=30)
        require(part.get('checkpointed') and part['elapsed_s']==150.,'Restart missing')
        result=run_one(c,a,root)
        out=folder(c,a,root)
        old=peer.ROOT/'closedloop'/c['day']/c['variant']/a
        with gzip.open(old/'small route_sail_jepa.json.gz','rt') as f:raw=json.load(f)
        for k in ('terminal','elapsed_s','reached_waypoints','target_waypoints','fallback_count','forecast_active_decisions','minimum_executed_depth_m'):
            require(result[k]==raw['summary'][k],k)
        with np.load(out/'compact.npz') as data:
            diffs={}
            for key,ref in [('states',[x['state'] for x in raw['trace']]),('commands_deg',[x['command_deg'] for x in raw['trace'][:-1]]),('native_roll_integrals',np.load(ROOT/'reuse_native'/c['day']/c['variant']/a/'moments.npy')),('native_peak_roll_deg',np.load(ROOT/'reuse_native'/c['day']/c['variant']/a/'native.npy'))]:
                diffs[key]=float(abs(data[key]-np.array(ref)).max())
                np.testing.assert_allclose(data[key],ref,rtol=0,atol=1.e-10)
        return dict(arm=a,restart_s=150,elapsed_s=result['elapsed_s'],deltas=diffs,ordered_arrivals_s=result['arrival_s'])
if __name__=='__main__':
    plan=design()
    with ProcessPoolExecutor(4) as pool:
        tests=[pool.submit(check,a) for a in TRIO]
        native=read(ROOT/'reuse_native/verified.json')
        require(native['episodes']==63 and native['max_state_abs_error']==0.,'Wrong native ledger')
        for rec in native['records']:
            require(sha(rec['integrals'])==rec['integrals_sha256'] and sha(rec['native'])==rec['native_sha256'] and sha(rec['trace'])==rec['trace_sha256'],rec['native'])
        print('Reused',reuse_small(plan),flush=True)
        passed=[test.result() for test in tests]
    result=dict(cases=passed,plan_sha256=sha(ROOT/'plan.json'),native_ledger_sha256=sha(ROOT/'reuse_native/verified.json'),script=sha(__file__))
    write_json(ROOT/'replication.json',result)
    print(result)
