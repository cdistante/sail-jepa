"""Generate paired, closed-loop tack targets for the frozen SAIL-JEPA v2 histories.

From the project root run python -m scripts.prepare_tack_pairs --workers 3.
Only outputs under the new tack-pairs/data directory are written. No policy
or physical parameters are fitted and no future archive queries are made.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import lru_cache
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
import time
from unittest.mock import patch

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key]='1'

import numpy as np
import torch

from scripts import prepare_sail_v2 as data
from scripts.benchmark_sail_jepa_mismatch import REFERENCE
from world.casadi_6dof import forcing_vector
from world.exact_shooting import ExactShootingNMPC
from world.plant_mismatch import PlantMismatch


PARENT=Path('runs/sail-v2-20261219/study/data')
OUT=Path('runs/sail-v2-20261219/tack-pairs/data')
ANGLE_SEED=671921
HORIZONS=(90,300,600)
CHOICES=np.array([(i,j) for i in range(3) for j in range(3)])
OFFSETS=np.arange(50,151,10)


def check(ok, text):
    if not ok: raise ValueError(text)


def read(path):
    return json.loads(path.read_text())


class IssueState(Exception):
    """Stop the generator exactly when its first truth label is requested."""


def issue(task,record):
    split,route,day,tick,_,_,_,seed=task
    gid=f'{split}_{route}_{day}_{tick:05d}_{seed}'
    check(gid==record['group_id'] and seed==record['seed'], 'Parent identity mismatch')
    to_vector=data.state_vector
    def capture(boat,origin):
        x=to_vector(boat,origin)
        check(x.shape==(14,) and hashlib.sha256(x.tobytes()).hexdigest()==record['state_sha256'],
              'Parent issue-state fingerprint mismatch in '+gid)
        raise IssueState(boat)
    # This alias is local to the generator in a child process. The public
    # measurement and forecast functions keep their own unchanged aliases.
    with patch.object(data,'state_vector',capture):
        try:
            data.sample(task,len(record['rejected']))
        except IssueState as hit:
            return hit.args[0]
    raise RuntimeError('No issue state recovered')


@lru_cache(maxsize=1)
def nominal():
    control=ExactShootingNMPC(REFERENCE/'compiled')
    return control,control.rollout.map(18)


def choose_pair(x,previous,direction,forcing):
    """Issue a command for each branch, using only two 14-D public states.

    Follow PolarGuidance.refresh's 3x3 bounded shooting rule, with an anchor
    reset to the measured position at each stage. The plant is never reset.
    """
    control,rollout=nominal()
    check(not x[[2,8,12]].any() and not forcing[4:10].any(),'Hidden phase or vertical state')
    previous[1]=x[13]
    lo=np.maximum(control.lower[:,None],previous-control.slew[:,None])
    hi=np.minimum(control.upper[:,None],previous+control.slew[:,None])
    values=np.stack([lo,np.clip(previous,lo,hi),hi])
    commands=np.stack([values[CHOICES[:,0],0,:].T,values[CHOICES[:,1],1,:].T],axis=0).reshape(2,18)
    pars=np.vstack([x,np.broadcast_to(forcing[:,None],(14,2)),x[:2],direction,previous])
    paths,costs=rollout(commands,np.repeat(pars,9,axis=1))
    paths=np.asarray(paths).reshape(14,2,9,5)
    costs=np.asarray(costs).reshape(2,9)
    ok=np.isfinite(paths).all(axis=(0,3)) & np.isfinite(costs)
    ok &= np.max(abs(paths[3:5]),axis=(0,3)) <= np.pi/3
    winners=np.argmin(np.where(ok,costs,np.inf),axis=1)
    command=commands.reshape(2,2,9)[:,np.arange(2),winners].copy()
    check(np.all((lo-1e-10<=command)&(command<=hi+1e-10)),'Actuator or slew bound')
    return command,ok.any(axis=1)


def run_pair(job):
    task,record,angle=job
    boat=issue(task,record)
    origin=data.ROUTES[task[1]][0]
    now=np.datetime64(record['now'])
    public=data.latest_valid_observation(data.WORLD,boat,now)
    fields=data.BUILDER.wind,data.BUILDER.current,data.BUILDER.waves
    valid_times=np.array([data.latest_epoch(f,now) for f in fields])
    check(np.array_equal(valid_times,np.asarray(record['forcing_valid_utc'],dtype='datetime64[ns]'))
          and np.all(valid_times<=now),'Weather epoch mismatch')
    wind_from=np.deg2rad(public.wind.direction)%(2*np.pi)
    heading=(wind_from+np.deg2rad([-angle,angle]))%(2*np.pi)
    directions=np.array([np.cos(heading),np.sin(heading)])
    model,_=nominal()
    forcing=forcing_vector(public,model.parameters,origin[0])
    forcing[4:10]=0.
    # Only the simulator receives the truth coefficients and perturbed forcing.
    variant=PlantMismatch(**record['mismatch'])
    truth=data.plant_forcing(public,variant)
    plant=data.build_truth_plant(data.demo_plant_parameters(),variant)
    x0=data.measured_vector(boat,origin)
    states=[boat,boat]
    previous=np.tile(np.deg2rad([boat.rudder,boat.flap])[:,None],(1,2))
    valid=np.ones(2,dtype=bool)
    reason=['valid','valid']
    displacement=np.zeros((2,3,2))
    min_depth=np.full(2,float(public.seabed.depth))
    max_attitude=np.full(2,max(abs(boat.heel),abs(boat.pitch)))
    tracking=np.zeros((2,3))
    processed=np.zeros(2,dtype=int)
    for elapsed in range(5,601,5):
        if not valid.any():break
        x=np.column_stack([data.measured_vector(b,origin) for b in states])
        commands,feasible=choose_pair(x,previous,directions,forcing)
        for j in range(2):
            if not valid[j]:continue
            if not feasible[j]:
                valid[j]=False
                reason[j]='no_feasible_nominal_command'
                continue
            action=data.BoatAction(*np.rad2deg(commands[:,j]))
            try:
                native=plant.step_trace(states[j],action,truth,5.)
                depths=data.trace_depths(data.WORLD.bathymetry,native)
            except (ArithmeticError,ValueError) as exc:
                valid[j]=False
                reason[j]='integration_or_chart_error: '+str(exc)
                continue
            check(len(native)==100 and len(depths)==100,'Incomplete 20 Hz plant trace')
            attitude=np.array([(s.heel,s.pitch) for s in native])
            if not np.isfinite(depths).all() or not np.isfinite(attitude).all():
                valid[j]=False
                reason[j]='nonfinite_trace'
                continue
            min_depth[j]=min(min_depth[j],float(depths.min()))
            max_attitude[j]=max(max_attitude[j],float(abs(attitude).max()))
            if min_depth[j]<2. or max_attitude[j]>60.:
                valid[j]=False
                reason[j]='shallow' if min_depth[j]<2. else 'attitude'
                continue
            end=data.measured_vector(native[-1],origin)
            if not np.isfinite(end).all():
                valid[j]=False
                reason[j]='nonfinite_endpoint'
                continue
            states[j]=native[-1]
            processed[j]=elapsed
            if elapsed in HORIZONS:
                k=HORIZONS.index(elapsed)
                displacement[j,k]=end[:2]-x0[:2]
                tracking[j,k]=abs(np.degrees((end[5]-heading[j]+np.pi)%(2*np.pi)-np.pi))
        previous=commands
    # Never select for positive progress, commanded side, turn completion or
    # alignment. Only hard physical checks determine each separate mask.
    displacement[~valid]=0.
    arrays=dict(group_id=record['group_id'],heading_rad=heading,wind_from_rad=wind_from,
                wind_ne=[public.wind.v,public.wind.u],current_ne=[public.current.v,public.current.u],
                yaw_rad=x0[5]%(2*np.pi),displacement_m=displacement,valid=valid)
    arrays={k:np.asarray(v,dtype=np.float32) if np.asarray(v).dtype.kind=='f' else np.asarray(v)
            for k,v in arrays.items()}
    for k,v in arrays.items():
        check(v.dtype.kind!='f' or np.isfinite(v).all(),'Invalid '+k)
    receipt=dict(group_id=record['group_id'],state_sha256=record['state_sha256'],day=record['day'],
                 route=record['route'],scenario=record['variant'],angle_deg=int(angle),reason=reason,
                 last_safe_s=processed.tolist(),min_depth_m=min_depth.tolist(),max_abs_attitude_deg=max_attitude.tolist(),
                 heading_error_deg=[e.tolist() if ok else None for e,ok in zip(tracking,valid)])
    return arrays,receipt


def main(workers):
    original=read(PARENT/'plan.json')
    manifest=read(PARENT/'manifest.json')
    check(manifest['plan_sha256']==data.digest(PARENT/'plan.json'),'Original protocol changed')
    check(all(data.digest(k)==v for k,v in original['signatures'].items()),'Generator changed')
    cases=data.cases(original['seed'],original['train_per_route_day'],original['held_per_day'])
    rng=np.random.default_rng(ANGLE_SEED)
    # One independent permutation per consecutive block of eleven. This
    # assignment depends only on row order, never on any scenario or outcome.
    stream=iter(np.concatenate([rng.permutation(OFFSETS) for _ in range(142)]))
    jobs={}
    for split in data.SPLITS:
        block=manifest['splits'][split]
        file=PARENT/f'{split}.npz'
        check(data.digest(file)==block['sha256'],'Changed parent split')
        with np.load(file,allow_pickle=False) as raw:
            check(raw['group_id'].tolist()==[r['group_id'] for r in block['records']], 'Group order mismatch')
        jobs[split]=[(t,r,int(next(stream))) for t,r in zip(cases[split],block['records'],strict=True)]
    check(sum(map(len,jobs.values()))==1560,'Expected 1,560 groups')
    data.ROUTES={}
    for name,item in original['source'].items():
        check(data.digest(item['path'])==item['sha256'],'Changed GPX')
        gp=data.Route.load_gpx(item['path'])
        ll=np.array([(p.latitude,p.longitude) for p in gp.waypoints])
        data.ROUTES[name]=ll[0],(ll-ll[0])*[data.M,data.M*np.cos(np.deg2rad(ll[0,0]))]
    src=[Path(__file__),Path('world/exact_shooting.py'),Path('world/compiled_shooting.py'),
         Path('world/polar_guidance.py'),Path('world/casadi_6dof.py'),Path('scripts/benchmark_jepa_dynamics.py'),
         *(REFERENCE/'compiled').glob('nominal_*.so')]
    plan=dict(parent=str(PARENT),parent_manifest_sha256=data.digest(PARENT/'manifest.json'),
              parent_plan_sha256=manifest['plan_sha256'],source_sha256={str(p):data.digest(p) for p in src},
              parent_npz_sha256={s:v['sha256'] for s,v in manifest['splits'].items()},
              angle_seed=ANGLE_SEED,offset_grid_deg=OFFSETS.tolist(),
              assignment='Balanced shuffled 11-angle blocks in parent row order. No scenario, route goal or outcome used.',
              horizon_s=list(HORIZONS),heading_order='Wind-from plus [-angle,+angle], global radians clockwise from north.',
              units='Current and wind are public [north,east] m/s. Displacement is relative [north,east] m from issue.',
              control='20 s nominal Fossen 3x3 grid every 5 s with 15 deg bounds and 7.5/5 deg slew. '
              'The common heading objective resets its anchor to the current measured position. No IPOPT or learned cost.',
              forcing='Public latest valid issue-time fields held. The nominal controller zeros vertical state, '
              'wave phase and oscillatory excitation. The plant retains its original perturbed forcing and state. '
              'Archive validity does not establish operational issue or reception time.',
              masks='Any failed 5 s prediction, nonfinite trajectory, depth below 2 m or pitch/heel over 60 degrees '
              'invalidates that branch. Invalid displacements are zero-filled. Always use valid. '
              'No exclusion based on tracking quality, progress, waypoint success or realized tack.',
              scope='Opposite commanded headings. Actual heading and tack depend on the response of the simulated boat.')
    OUT.mkdir(parents=True,exist_ok=True)
    if (OUT/'plan.json').exists():
        check(read(OUT/'plan.json')==plan,'Refusing to overwrite an existing design')
    else:
        data.save(OUT/'plan.json',plan)
    receipt=read(OUT/'manifest.json') if (OUT/'manifest.json').exists() else dict(
        plan_sha256=data.digest(OUT/'plan.json'),splits={})
    check(receipt['plan_sha256']==data.digest(OUT/'plan.json'),'Changed design')
    data.WORLD=data.marine_replay_world('all-routes-20261206',start_time='2026-11-19T00:00:00',end_time='2026-12-06T23:00:00')
    data.BUILDER=data.SailJEPAObservationBuilder(data.WORLD)
    start=time.monotonic()
    try:
        with ProcessPoolExecutor(max_workers=workers,mp_context=multiprocessing.get_context('fork')) as pool:
            for split in data.SPLITS:
                path=OUT/f'{split}.npz'
                if split in receipt['splits']:
                    check(data.digest(path)==receipt['splits'][split]['sha256'],'Changed completed output')
                    continue
                check(not path.exists(),'Output already exists without a receipt')
                samples=[];records=[]
                for i,(arrays,meta) in enumerate(pool.map(run_pair,jobs[split]),1):
                    check(arrays['group_id'].item()==jobs[split][i-1][1]['group_id'],'Order mismatch')
                    samples.append(arrays)
                    records.append(meta)
                    if i in (3,12) or i%60==0 or i==len(jobs[split]):
                        print(split,i,'/',len(jobs[split]),round(time.monotonic()-start,1),'s elapsed',flush=True)
                batch={k:np.stack([item[k] for item in samples]) for k in samples[0]}
                check(batch['valid'].shape==(len(samples),2) and batch['displacement_m'].shape==(len(samples),2,3,2),
                      'Unexpected branch dimensions')
                temp=path.with_suffix('.part')
                with temp.open('wb') as f:np.savez_compressed(f,**batch)
                temp.replace(path)
                receipt['splits'][split]=dict(sha256=data.digest(path),groups=len(samples),
                    matched_state_hashes=len(records),shape={k:list(x.shape) for k,x in batch.items()},
                    valid_branches=int(batch['valid'].sum()),valid_pairs=int(batch['valid'].all(1).sum()),
                    by_angle_deg=dict(Counter(str(row['angle_deg']) for row in records)),
                    status=dict(Counter(reason for r in records for reason in r['reason'])),records=records)
                data.save(OUT/'manifest.json',receipt)
                print('Committed',path,receipt['splits'][split]['status'],flush=True)
    finally:
        data.WORLD.close()


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--workers',type=int,choices=(1,2,3),default=3)
    args=parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    main(args.workers)
