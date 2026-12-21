"""Paired closed-loop extension of the Small Route controls. Never edit the original runs."""
from __future__ import annotations

import os
for name in ('OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[name]='1'
import argparse,fcntl,gzip,hashlib,json,pickle,shutil,sys,time,traceback
from dataclasses import asdict
from concurrent.futures import ProcessPoolExecutor, wait, FIRST_COMPLETED
from datetime import datetime,timezone
from pathlib import Path
from unittest.mock import patch
import subprocess
import numpy as np
import torch
from scripts import sail_peer_closedloop as peer
from scripts.sail_peer_roll_intervals import native_moments
from scripts.sail_peer_closedloop import sim, zero, trim, load_refit, ARMS, DAYS, CONDS, FINAL
from scripts.benchmark_greybox_routes import write_json
from world.sail_jepa_nmpc_final import final_configuration

ROOT=Path('runs/sail-peer-all17-20261215')
FULL='2026-11-19'
DUE='2026-12-06T23:00:00'
TRIO=['zero','jepa_seed42','supervised_seed42']
SOURCE=Path(__file__).relative_to(Path.cwd()) if Path(__file__).is_absolute() else Path(__file__)
def sha(f):
    with open(f,'rb') as src: return hashlib.file_digest(src,'sha256').hexdigest()
def read(p): return json.loads(Path(p).read_text())
def now(): return datetime.now(timezone.utc).isoformat(timespec='seconds')
def require(val,msg):
    if not val: raise ValueError(msg)
def write_once(path,data):
    if path.exists(): require(read(path)==data,f'Frozen input differs at {path}')
    else: write_json(path,data)

def model(arm):
    return sim.MODEL if arm=='zero' else peer.ROOT/'training'/arm/'model.pt'

def design():
    ROOT.mkdir(exist_ok=True,parents=True)
    env=read(ROOT/'coverage/native_coverage.json')
    require(env['archive_end_utc']==DUE and str(sim.ENVIRONMENT_END)==DUE,'Weather horizon changed')
    sources=[SOURCE,Path('scripts/sail_peer_roll_intervals.py'),Path('scripts/reconstruct_sail_peer_native.py'),Path(peer.__file__),Path(zero.__file__),Path(trim.__file__),
             Path('scripts/retrain_sail_jepa_star_variation.py'),Path('scripts/train_sail_supervised_control.py')]
    sources={str(p.resolve().relative_to(Path.cwd())):sha(p) for p in sources}
    protocols={v:read(FINAL/v/'protocol.json') for v in CONDS}
    base=protocols['nominal']
    hashes={}
    differences={}
    for v,p in protocols.items():
        require(p['variant']==v and p['sensor_seed']==base['sensor_seed'] and p['routes']==base['routes'],'Scenario mismatch')
        for k in ['dt_s','radius_m','minimum_depth_m','plant','guidance','safety','environment_files_sha256','compiled']:
            require(base[k]==p[k],k)
        for group in ('sources','compiled','environment_files_sha256'):
            for path,h in p[group].items():
                if path not in hashes: hashes[path]=sha(path)
                if hashes[path]!=h:
                    # One rebuild manifest contains a different source path. Check its actual binary list.
                    require(group=='compiled' and Path(path).name=='sail_calibrated_build.json',f'Input changed: {path}')
                    build=read(path)
                    for artifact,digest in build['artifacts'].items():
                        q=Path(path).parent/artifact
                        require(sha(q)==digest==p['compiled'][str(q)],str(q))
                    differences[path]=dict(archived=h,current=hashes[path],reason='Build metadata only. Solver, reference and rollout binaries match the archived digests.')
    trained=read(peer.ROOT/'training/training_verification.json')['runs']
    models={}
    for a in ARMS:
        h=sha(model(a))
        expected=base['model']['sha256'] if a=='zero' else trained[a.replace('_seed','_')]['sha256']
        require(h==expected,a)
        models[a]=dict(path=str(model(a)),sha256=h)
    routes={}
    for r,h in base['routes'].items():
        cap=int(base['baseline'][r]['route_time_cap_s'])
        require(all(sha(FINAL/v/'route_snapshot'/r)==h and protocols[v]['baseline'][r]['route_time_cap_s']==cap for v in CONDS),r)
        m=env['routes'][r]
        require(m['gpx_sha256']==h and cap==m['original_route_cap_s'],r)
        routes[r]=dict(sha256=h,targets=m['targets'],cap_s=cap,nominal_reference_seconds=m['nominal_reference_seconds'])
    require(len(routes)==17 and sum(r['targets'] for r in routes.values())==124,'Unexpected inventory')
    cases=[]
    for d in [FULL,*DAYS]:
        available=int((np.datetime64(DUE)-np.datetime64(d+'T00:00:00'))/np.timedelta64(1,'s'))
        for v in (['nominal'] if d==FULL else CONDS):
            for r,rt in routes.items():
                normal_cap=3600 if d!=FULL and r==peer.ROUTE else rt['cap_s']
                cases.append(dict(day=d,route=r,variant=v,arms=ARMS,cap_s=min(available,normal_cap),
                        archive_limited=normal_cap>available,original_cap_s=normal_cap,
                        cohort='full_window' if d==FULL else 'held_dates'))
    require(len(cases)==170 and sum(len(c['arms']) for c in cases)==1190,'Wrong design')
    plan=dict(days=[FULL,*DAYS],variants=list(CONDS),arms=ARMS,routes=routes,cases=cases,archive_end_utc=DUE,
        models=models,sensor_seed=base['sensor_seed'],expected=1190,dt_s=5.,radius_m=40.,trim=False,ais=False,
        start_hour_utc=0,forecast_dispersion_for_refits=False,probe=final_configuration(),source_hashes=sources,
        protocols={v:sha(FINAL/v/'protocol.json') for v in CONDS},verified_legacy_inputs=hashes,
        observed_build_metadata_differences=differences,
        controls='Physical reference zeros accepted coefficients after the gates. Same GridFirst 20 and identical physical fallback. Refits use conditional means. Heel trim and AIS disabled.',
        reuse=dict(ledger_sha256=sha(peer.ROOT/'closedloop/verified.json'),count=63),
        comparison='The full window overlaps training. Held dates use their own weather windows. Repeated seeds are paired within scenarios. Completion and arrival counts include unresolved episodes. Never pool elapsed time to a stop with completed passage times.')
    write_once(ROOT/'plan.json',json.loads(json.dumps(plan)))
    return plan

def folder(case,a,root=ROOT):return root/'episodes'/case['day']/case['variant']/Path(case['route']).stem/a
def episode_protocol(plan,c,a):
    return dict(case=c,test_arm=a,route_sha256=plan['routes'][c['route']]['sha256'],plan_sha256=sha(ROOT/'plan.json'),
                start_utc=c['day']+'T00:00:00',model=plan['models'][a],sensor_seed=plan['sensor_seed'],
                trim=False,ais=False,mean_only=a!='zero',zero_learned_cost=a=='zero',ipopt_active_max_iter=20)

def commit_trace(out,c,a,record,native=None,reused=None,moments=None):
    rows,diags,events=record['trace'],record['diagnostics'],record['waypoint_events']
    s=dict(record['summary'])
    proto=read(out/'protocol.json')
    require((s['start_utc'],s['route'],s['variant'],s['route_time_cap_s'],s['route_sha256'],s['sensor_seed'])==
        (proto['start_utc'],c['route'],c['variant'],c['cap_s'],proto['route_sha256'],proto['sensor_seed']),'Episode identity')
    require(len(rows)==len(diags)+1==s['decisions']+1,'Bad time series')
    require(all(d['heel_trim_applied'] is False and d['heel_trim_enabled'] is False for d in diags),'Heel trim enabled')
    require(all(not d.get('forecast_active') or d.get('ipopt_iteration_budget')==20 for d in diags),'Solver changed')
    if a=='zero':
        require(all(not d.get('forecast_active') or (d.get('learned_cost')==0 and d.get('forecast_cost')==0) for d in diags),'Nonzero control cost')
    states=np.asarray([r['state'] for r in rows],float)
    t=np.asarray([r['time_s'] for r in rows],float)
    points=np.asarray(record['points'],float)
    roll=np.rad2deg(states[:,3])
    depths=np.array([r['minimum_substep_depth_m'] for r in rows[:-1]],float)
    commands=np.asarray([r['command_deg'] for r in rows[:-1]],float).reshape(-1,2)
    if native is None:native=np.array([r['native_peak_roll_deg'] for r in rows[:-1]],float)
    if moments is None:moments=np.array([r['native_moments'] for r in rows[:-1]],float).reshape(-1,3)
    require(moments.shape==(len(diags),3) and np.isfinite(moments).all() and (moments>=0).all() and (moments[:,1]<=np.diff(t)+1e-8).all(),'Invalid native integrals')
    require(t[0]==0 and t[-1]==s['elapsed_s']<=c['cap_s'] and np.isfinite(states).all(),'Invalid state')
    require(native.shape==(len(diags),) and np.all(native>=abs(roll[1:])-1e-8),'Invalid native roll')
    require(np.isfinite(commands).all() and (abs(commands)<=15.00001).all(),'Invalid commands')
    done=s['terminal']=='completed'
    require(np.all(np.diff(t[:-1] if s['terminal']=='shallow_water' else t)==5),'Unexpected cycle length')
    arrivals=[]
    idx=1
    for target in points[1:]:
        hit=np.flatnonzero(np.linalg.norm(states[idx:,:2]-target,axis=1)<=40)
        if not len(hit):break
        i=idx+int(hit[0])
        if i==len(t)-1 and s['terminal']=='shallow_water':break
        arrivals.append(float(t[i]));idx=i+1
    require(arrivals==[x['time_s'] for x in events] and len(arrivals)==s['reached_waypoints'] and
            (len(arrivals)==len(points)-1)==done and len(points)==s['target_waypoints']+1,'Ordered waypoint mismatch')
    require(not done or arrivals[-1]==t[-1],'Inconsistent terminal time')
    if s['terminal']=='route_time_cap' and c['archive_limited']:
        require(t[-1]==c['cap_s'],'Unexpected window end')
        s['terminal']='archive_censored'
    require(s['terminal'] in ('completed','route_time_cap','archive_censored','controller_failure','guidance_failure','shallow_water','environment_unavailable','plant_failure'),s['terminal'])
    p=out/'compact.npz'
    with (out/'compact.tmp').open('wb') as f:
        np.savez_compressed(f,times_s=t,states=states,roll_deg=roll,xy_m=states[:,:2],points_m=points,commands_deg=commands,
           origin=np.array(record['origin']),native_peak_roll_deg=native,native_roll_integrals=moments,min_depth_m=depths,
           active=np.array([bool(d.get('forecast_active')) for d in diags]),fallback=np.array([bool(d.get('fallback_reason') or d.get('fallback')) for d in diags]),
           iterations=np.array([int(d.get('iterations') or 0) for d in diags],np.int16))
    (out/'compact.tmp').replace(p)
    result={**s,'test_arm':a,'arrival_s':arrivals,'compact_sha256':sha(p),'waypoint_names':record['names'],
            'peak_sampled_roll_deg':float(abs(roll).max()),'peak_native_roll_deg':float(native.max(initial=abs(roll[0]))),
            'cohort':c['cohort'],'archive_limited':c['archive_limited'],'prefix':commands[:15].tolist(),
            'reused':bool(reused),'original_trace_sha256':reused,'episode_protocol_sha256':sha(out/'protocol.json'),
            'plan_sha256':proto['plan_sha256'],'verified_utc':now()}
    write_json(out/'result.json',result)
    return result

def reuse_small(plan):
    verified=read(peer.ROOT/'closedloop/verified.json')
    require(len(verified)==63 and sha(peer.ROOT/'closedloop/verified.json')==plan['reuse']['ledger_sha256'],'Small Route ledger')
    cases={(c['day'],c['variant']):c for c in plan['cases'] if c['route']==peer.ROUTE and c['cohort']=='held_dates'}
    for old in verified:
        d=old['start_utc'][:10];v=old['variant'];a=old['test_arm'];c=cases[d,v]
        src=peer.ROOT/'closedloop'/d/v/a
        out=folder(c,a);out.mkdir(parents=True,exist_ok=True)
        write_once(out/'protocol.json',episode_protocol(plan,c,a))
        if (out/'result.json').exists():continue
        p=read(src/'protocol.json')
        require(p==dict(start=d+'T00:00:00',condition=v,arm=a,cap=3600,source_sha=plan['protocols'][v],
                model=str(model(a)),model_sha256=plan['models'][a]['sha256'],script_sha256=sha(peer.__file__),
                route_sha256=plan['routes'][peer.ROUTE]['sha256'],trim=False,mean_only=a!='zero',base_solver='GridFirst 20',sensor_seed=plan['sensor_seed']),str(src))
        tr=src/'small route_sail_jepa.json.gz'
        require(sha(tr)==old['trace_sha256'] and old['protocol_sha256']==sha(src/'protocol.json'),str(tr))
        with gzip.open(tr,'rt') as f:raw=json.load(f)
        native=np.load(ROOT/'reuse_native'/d/v/a/'native.npy',allow_pickle=False)
        moments=np.load(ROOT/'reuse_native'/d/v/a/'moments.npy',allow_pickle=False)
        new=commit_trace(out,c,a,raw,native,old['trace_sha256'],moments)
        require(all(old[k]==new[k] for k in ('terminal','arrival_s','elapsed_s','prefix','reached_waypoints')),str(tr))
    return len(verified)

class LocalCheckpoints:
    """Trusted, local, atomic restart snapshots. Only the serialization format differs."""
    set_num_threads=staticmethod(torch.set_num_threads)
    @staticmethod
    def save(obj,path):
        with open(path,'wb') as f: pickle.dump(obj,f,protocol=5)
    @staticmethod
    def load(path,**kwargs):
        with open(path,'rb') as f: return pickle.load(f)

def run_one(case,a,root=ROOT,stop=None,every=4000):
    plan=read(ROOT/'plan.json')
    out=folder(case,a,root);out.mkdir(parents=True,exist_ok=True)
    r=case['route'];v=case['variant'];src=FINAL/v
    path=out/'result.json'
    protocol=episode_protocol(plan,case,a)
    write_once(out/'protocol.json',protocol)
    if path.exists():
        result=read(path)
        require(result['compact_sha256']==sha(out/'compact.npz') and result['episode_protocol_sha256']==sha(out/'protocol.json'),str(path))
        return result
    snapshot=out/'route_snapshot'/r
    snapshot.parent.mkdir(exist_ok=True,parents=True)
    if not snapshot.exists():shutil.copyfile(src/'route_snapshot'/r,snapshot)
    require(sha(snapshot)==protocol['route_sha256'] and sha(model(a))==protocol['model']['sha256'],'Input changed')
    require(sha(src/'protocol.json')==plan['protocols'][v] and sha(SOURCE)==plan['source_hashes'][str(SOURCE)],'Protocol or runner changed')
    job=(r,'sail_jepa',str(out),str(model(a)),case['cap_s'],every,stop,v,plan['sensor_seed'],str(sim.PRIOR_COMPILED))
    stamp=np.datetime64(protocol['start_utc'])
    native_peak=0.
    current_steps=[]
    orig_depths,orig_episode=sim.trace_depths,sim.episode
    def lean_depths(bathy,states):
        nonlocal native_peak,current_steps
        values=orig_depths(bathy,states)
        bad=np.flatnonzero(values<2)
        n=int(bad[0])+1 if len(bad) else len(states)
        current_steps=states[:n]
        native_peak=max(abs(x.heel) for x in current_steps)
        return values
    def lean_row(x,env,command,leg,elapsed,points,lengths,directions,info):
        offset=x[:2]-points[leg]
        return dict(state=x.tolist(),time_s=elapsed,command_deg=np.degrees(command).tolist(),
            progress_m=float(lengths[:leg].sum()+np.clip(offset@directions[leg],0,lengths[leg])),
            distance_to_waypoint_m=float(np.linalg.norm(x[:2]-points[leg+1])),native_peak_roll_deg=native_peak,
            native_moments=native_moments(np.degrees(x[3]),current_steps))
    def lean_episode(job):
        class Lean(sim.ForecastIntegratedNMPC):
            def choose(self,*args,**kwargs):
                selection=super().choose(*args,**kwargs)
                diag=self.last_diagnostics
                self.last_diagnostics={k:diag.get(k) for k in ('forecast_active','forecast_reason','fallback_reason','fallback',
                    'iterations','heel_trim_applied','heel_trim_enabled','learned_cost','forecast_cost','ipopt_iteration_budget')}
                return selection
        with patch.object(sim,'ForecastIntegratedNMPC',Lean):
            return orig_episode(job)
    def progress(_path,data):
        write_json(out/'progress.json',{**data,'test_arm':a,'updated_utc':now(),'start_utc':str(stamp),'cap_s':case['cap_s']})
    def finish(_path,record):commit_trace(out,case,a,record)
    progress(None,dict(route=r,variant=v,simulated_seconds=0,target_waypoints=plan['routes'][r]['targets'],reached_waypoints=0))
    with patch.multiple(sim,START=stamp,torch=LocalCheckpoints,episode=lean_episode,trace_depths=lean_depths,
         trace_row=lean_row,observed_trace=lambda *x:None,atomic_trace=finish,write_json=progress,
         load_model=(sim.load_model if a=='zero' else load_refit)):
        result=(zero.run_episode if a=='zero' else trim.run_episode)(job,False)
    if result.get('checkpointed'):return result
    return read(path)

if __name__=='__main__' and '--prepare-only' in sys.argv:
    design()
    print('Design ready',flush=True)
