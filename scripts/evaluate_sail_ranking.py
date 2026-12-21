"""Common-state command ranking and matched 20 s continuous control probes.
Run after collect_sail_ranking and train_sail_supervised_control. All inputs are local trusted caches.
"""
from pathlib import Path
import argparse, json, os, gzip, time
from functools import lru_cache
from concurrent.futures import ProcessPoolExecutor, as_completed
import numpy as np
import torch
from scripts.sail_peer_closedloop import ROOT, ARMS, load_refit
from scripts.benchmark_sail_jepa_nmpc import MODEL,load_model
from scripts.collect_sail_ranking import Replay, digest, eq3
from world.sail_jepa_nmpc_final import make_final_kernel,FinalForecastCostConfig
from world.sail_jepa_nmpc_revised import forecast_action_scores,fit_local_objective,quadratic_basis
CFG=FinalForecastCostConfig()
EPS=1.e-6
MODELS=['zero','released']+ARMS[1:]
def paired(x,y,mask=None):
    """Equal credit for predicted ties; discard unresolved true contrasts."""
    i,j=np.triu_indices(len(y),1)
    use=abs(y[i]-y[j])>EPS
    if mask is not None: use&=mask
    i,j=i[use],j[use]
    if not len(i):return None
    d=x[i]-x[j]
    return float(np.mean(np.where(abs(d)<=EPS,0.5,(d*(y[i]-y[j])>0).astype(float))))
def ranks(x,y,phys):
    i,j=np.triu_indices(len(y),1)
    k=int(np.argmin(x))
    return dict(concordance=paired(x,y),near=paired(x,y,abs(phys[i]-phys[j])<.24),
        regret=float(y[k]-min(y)),top=int(y[k]-min(y)<=EPS),idx=k)
@lru_cache(maxsize=1)
def shared(arms):
    torch.set_num_threads(1)
    models={a:load_model(MODEL) if a=='released' else load_refit(ROOT/'training'/a/'model.pt')
        for a in arms if a!='zero'}
    return make_final_kernel(),Replay(),models
@torch.inference_mode()
def score(c,model):
    obs=c['observation']
    v=c['valid']
    raw,progress,risk=forecast_action_scores(model,model.encode(obs),c['commands'][v],c['direction'],CFG,observation=obs)
    assert np.isfinite(raw).all() and np.isfinite(risk).all()
    values=np.zeros(9);values[v]=raw
    coeff,error,details=fit_local_objective(values,CFG.cost_limit,coordinates=c['coordinates'],variant='revised',
                    flap_regularization=CFG.flap_regularization,valid=v,return_details=True)
    enabled=bool(error<=CFG.local_fit_limit and np.max(np.abs(coeff))>=1e-7)
    if not enabled: coeff=np.zeros(6)
    assert np.abs(coeff).sum()<=.120000001
    return coeff,dict(active=enabled,fit_error=error,raw=raw.tolist(),progress_hat=progress.tolist())
def analyze(c,arms):
    kernel,replay,models=shared(arms)
    path_safe=replay.path_safe(c)
    inputs=tuple(c[k] for k in ('state','forcing','anchor','direction','previous'))
    bounds=(c['lower'],c['upper'])
    candidates=c['commands']
    valid=c['valid'];ii=np.flatnonzero(valid)
    grid=tuple(c[k] for k in ('predicted_paths','physical_cost','valid','grid_rejections'))
    base=c['physical_cost'][valid]; truth=c['realized_cost'][valid]
    safe=~c['unsafe'][valid]
    assert np.isfinite(truth[safe]).all()
    B=quadratic_basis(c['coordinates'][valid])
    entry=dict(route=c['route'],variant=c['variant'],index=c['index'],elapsed_s=float(c['elapsed_s']),
        idx=ii.tolist(),physical=base.tolist(),realized=[float(t) if ok else None for t,ok in zip(truth,safe)],
        commands_deg=np.rad2deg(candidates[valid]).tolist(),coords=c['coordinates'][valid].tolist(),
        progress_m=[float(t) if ok else None for t,ok in zip(c['progress_m'][valid],safe)],
        peak_roll_deg=c['peak_roll_deg'][valid].tolist(),results={})
    cache={}
    for arm in arms:
        coeff,d=score(c,models[arm]) if arm!='zero' else (np.zeros(6),dict(active=False))
        q=B@coeff
        x=base+q
        d['coeff']=coeff.tolist()
        d['grid_unsafe']=bool(not safe[x.argmin()])
        d['loss_hat']=x.tolist()
        if safe.all():
            d['grid']=ranks(x,truth,base)
            if arm!='zero':
                d['raw_grid']=ranks(np.array(d['raw']),truth,base)
                d['fit_grid']=ranks(q,truth,base)
                d['raw_progress']=paired(-np.array(d['progress_hat']),-c['progress_m'][valid])
            k=d['grid']['idx']
            d['grid'].update(progress=float(c['progress_m'][ii[k]]),roll=float(c['peak_roll_deg'][ii[k]]))
        cmd,path=kernel.choose(*inputs,coeff,path_safe=path_safe,command_bounds=bounds,
            grid_commands=candidates,screened_grid=grid,refine_grid=c['adaptive'])
        diag=kernel.last_diagnostics
        assert np.isfinite(cmd).all() and path_safe(path[:2].T)
        np.testing.assert_allclose(float(diag['physical_cost']),eq3(path.T,cmd,c['previous'],c['anchor'],c['direction']),rtol=0,atol=1e-8)
        if cmd.tobytes() not in cache:
            cache[cmd.tobytes()]=replay.evaluate(c,cmd)
        r=cache[cmd.tobytes()]
        d['solve']=dict(command_deg=np.rad2deg(cmd).tolist(),fallback=bool(diag['fallback']),status=diag['status'],
            unsafe=bool(r['unsafe']),cost=float(r['realized_cost']) if not r['unsafe'] else None,
            progress=float(r['progress_m']) if not r['unsafe'] else None,roll=float(r['peak_roll_deg']),
            min_depth=float(r['minimum_depth_m']))
        entry['results'][arm]=d
    return entry
def evaluate(job):
    file,out,arms,signature=job
    target=out/(file.stem+'.json')
    if target.exists():
        r=json.loads(target.read_text())
        if r['signature']!=signature or r['input']!=digest(file):raise ValueError('Stale experiment file '+str(target))
        return len(r['rows'])
    data=torch.load(file,weights_only=False,map_location='cpu')
    if isinstance(data,dict):data=data['cases']
    records=[analyze(c,arms) for c in data]
    temp=target.with_suffix('.tmp')
    temp.write_text(json.dumps(dict(signature=signature,input=digest(file),rows=records),allow_nan=False))
    temp.replace(target)
    return len(records)
def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    name='pilot' if args.pilot else 'cases'
    out=ROOT/'ranking'/('pilot' if args.pilot else 'parts')
    out.mkdir(parents=True,exist_ok=True)
    arms=tuple(MODELS[:4] if args.pilot else MODELS)
    manifest=json.loads((ROOT/'cases'/f'{name}.json').read_text())
    src=[Path(__file__),Path('scripts/collect_sail_ranking.py'), Path('scripts/sail_peer_closedloop.py'),
         Path('world/sail_jepa_nmpc_revised.py'),Path('world/sail_jepa_nmpc_kernel_grid_first.py'),MODEL,
         *[ROOT/'training'/arm/'model.pt' for arm in arms[2:]]]
    signature={str(file):digest(file) for file in src}
    if not args.pilot:
        assert digest(ROOT/'cases'/'cases.pt')==manifest['snapshot_sha256']
        assert manifest['script_sha256']==signature['scripts/collect_sail_ranking.py']
    inputs=[Path(r['file']) for r in manifest['manifests']]
    total=0;begin=time.perf_counter()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for fut in as_completed([pool.submit(evaluate,(f,out,arms,signature)) for f in inputs]):
            total+=fut.result()
            print(f'{total}/{manifest["records"]} states in {time.perf_counter()-begin:.1f} s',flush=True)
    assert total==manifest['records']
    rows=[row for f in inputs for row in json.loads((out/(f.stem+'.json')).read_text())['rows']]
    assert len({(r['variant'],r['route'],r['index']) for r in rows})==total
    assert sum(len(r['idx']) for r in rows)==manifest['eligible_commands']
    with gzip.open(out.parent/f'{name}-ranks.json.gz','wt') as f:json.dump(dict(signature=signature,rows=rows),f,allow_nan=False)
if __name__=='__main__':main()
