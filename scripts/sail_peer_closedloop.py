"""Small Route follow-up under held-out weather. Use the existing mission runner in separate output folders."""
import argparse, gzip, json, shutil
from pathlib import Path
from unittest.mock import patch
from concurrent.futures import ProcessPoolExecutor, as_completed
from collections import Counter
import numpy as np
import torch
from scripts.benchmark_greybox_routes import sha, write_json
from scripts import benchmark_sail_jepa_mismatch as sim
from scripts import benchmark_sail_jepa_trim_ablation as trim
from scripts import benchmark_sail_jepa_factorial as zero
from scripts.retrain_sail_jepa_star_variation import load_saved,load_model
from world.sail_jepa import GaussianPrediction
ROOT=Path('runs/sail-peer-20261215')
FINAL=Path('runs/sail-jepa-final-20261210/missions')
ROUTE='current_route/small route.gpx'
DAYS=('2026-11-26','2026-12-01','2026-12-06')
CONDS=('nominal','weather_minus','hydrodynamics')
SEEDS=(42,43,44)
ARMS=['zero']+[f'{a}_seed{s}' for s in SEEDS for a in ('supervised','jepa')]
class MeanOnly:
    def __init__(self,model):
        self.model=model.eval()
        self.config=model.config
    def eval(self): return self
    def encode(self,x): return self.model.encode(x)
    def dynamics(self,z,a): return self.model.dynamics(z,a)
    def physics_distribution(self,prediction):
        m=self.model.physics(prediction.mean)
        return GaussianPrediction(m,torch.zeros_like(m))
def load_refit(path):
    return MeanOnly(load_model(load_saved(path)).eval().requires_grad_(False))
def run(task):
    day,variant,arm=task
    torch.set_num_threads(1)
    out=ROOT/'closedloop'/day/variant/arm
    src=FINAL/variant
    proto=json.loads((src/'protocol.json').read_text())
    model=sim.MODEL if arm=='zero' else ROOT/'training'/arm/'model.pt'
    snapshot=src/'route_snapshot'/ROUTE
    assert sha(snapshot)==proto['routes'][ROUTE]
    stamp=np.datetime64(day+'T00:00:00')
    protocol=dict(start=str(stamp),condition=variant,arm=arm,cap=3600,source_sha=sha(src/'protocol.json'),
                  model=str(model),model_sha256=sha(model),script_sha256=sha(Path(__file__)),route_sha256=sha(snapshot),
                  trim=False,mean_only=arm!='zero',base_solver='GridFirst 20',sensor_seed=proto['sensor_seed'])
    result_path=out/'result.json'
    if result_path.exists():
        assert json.loads((out/'protocol.json').read_text())==protocol
        return json.loads(result_path.read_text())
    (out/'route_snapshot'/ROUTE).parent.mkdir(parents=True,exist_ok=True)
    shutil.copyfile(snapshot,out/'route_snapshot'/ROUTE)
    write_json(out/'protocol.json',protocol)
    job=(ROUTE,'sail_jepa',str(out),str(model),3600,2000,None,variant,proto['sensor_seed'],str(sim.PRIOR_COMPILED))
    runner=zero.run_episode if arm=='zero' else trim.run_episode
    with patch.multiple(sim,START=stamp,load_model=(sim.load_model if arm=='zero' else load_refit)):
        s=runner(job,False)
    tr_path=out/'small route_sail_jepa.json.gz'
    with gzip.open(tr_path,'rt') as f: tr=json.load(f)
    assert s['start_utc']==str(stamp) and s['terminal'] in ('completed','route_time_cap','controller_failure','guidance_failure','shallow_water')
    assert all(not a['heel_trim_applied'] for a in tr['diagnostics'])
    assert tr['trace'][0]['forcing_utc'][:10]==day
    points=np.array(tr['points'])
    arrivals=[]
    for t in tr['trace'][1:]:
        if len(arrivals)<len(points)-1 and np.linalg.norm(np.array(t['state'][:2])-points[len(arrivals)+1])<=40:
            arrivals.append(t['time_s'])
    assert arrivals==[a['time_s'] for a in tr['waypoint_events']] and len(arrivals)==s['reached_waypoints']
    record={**s, 'test_arm':arm, 'arrival_s':arrivals,'trace_sha256':sha(tr_path),
            'peak_sampled_roll_deg':float(max(abs(np.degrees(t['state'][3])) for t in tr['trace'])),
            'prefix':[a['command_deg'] for a in tr['trace'][:15]]}
    write_json(result_path,record)
    return record
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--arms',nargs='+',default=ARMS)
    parser.add_argument('--pilot',action='store_true')
    args=parser.parse_args()
    jobs=[(d,v,a) for d in DAYS for v in CONDS for a in args.arms]
    if args.pilot:jobs=jobs[:1]
    result=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(run,task) for task in jobs]):
            y=fut.result()
            result.append(y)
            print(len(result),y['test_arm'],y['start_utc'],y['variant'],y['terminal'],y['elapsed_s'],y['reached_waypoints'],round(y['wall_seconds'],2),flush=True)
    if len(jobs)==63:
        for d in DAYS:
            for v in CONDS:
                recs=[x for x in result if x['start_utc'].startswith(d) and x['variant']==v]
                assert len(recs)==len(ARMS)
                for x in recs: np.testing.assert_allclose(x['prefix'],recs[0]['prefix'],rtol=0,atol=1e-8)
        write_json(ROOT/'closedloop'/'verified.json',sorted(result,key=lambda r:(r['start_utc'],r['variant'],r['test_arm'])))
if __name__=='__main__': main()
