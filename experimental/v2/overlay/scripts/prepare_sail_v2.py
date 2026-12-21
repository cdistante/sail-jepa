"""Generate new, route- and date-disjoint branched Fossen cases for the v2 pilot.

Run from the project root using .venv-6dof-cuda/bin/python -m scripts.prepare_sail_v2
with OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1. The original matrix is read-only.
"""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict,replace
import hashlib,json,multiprocessing,time
from pathlib import Path
import numpy as np
import torch
from scripts.benchmark_jepa_dynamics import trace_depths
from scripts.collect_sail_ranking import eq3,MAXIMUM,SLEW
from scripts.prepare_sail_jepa_star_archive_days import DAYS
from scripts.sail_v2_data import (latest_valid_observation, latest_epoch, measured_vector,
                                  phase_blind_nominal,telemetry_history,causal_packet)
from scripts.train_greybox_demo import demo_plant_parameters
from world._geo import METRES_PER_DEGREE_LATITUDE as M
from world.adajepa_wind_replay import marine_replay_world
from world.boat import BoatAction
from world.casadi_6dof import state_vector
from world.fossen_6dof import BoatState6DOF
from world.plant_mismatch import PlantMismatch, SCENARIOS, build_truth_plant, plant_forcing
from world.sail_jepa_data import SailJEPAObservationBuilder, ROUTE_SPLIT,physics_features,route_features
from world.sail_v2_online import simulate_imu
from world.scenario import Route

DEST=Path("runs/sail-v2-20261219/data")
FROZEN=Path('runs/sail-jepa-final-20261210/missions/nominal')
HIST=Path('runs/sail-peer-20261215/cases')
SPLITS=('train','validation','test')
NAMES=('nominal','weather_minus','hydrodynamics')
WORLD=BUILDER=ROUTES=None
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def save(path,data):
    temp=path.with_suffix('.tmp')
    temp.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
    temp.replace(path)

def cases(seed,train_count=4,held_count=12):
    result={}
    for s,split in enumerate(SPLITS):
        all_rows=[]
        routes=ROUTE_SPLIT[split]
        n=train_count if not s else held_count
        for d,day in enumerate(DAYS[split]):
            for j in range(len(routes)*n):
                route=routes[j%len(routes)]
                ix=j//len(routes)
                # Independent 75 s spin-ups + up to 900 s of future labels on the same UTC day.
                tick=4*3600+int(j*15*3600//(len(routes)*n))
                horizon=300*(1+(j+d)%3)
                current_seed=int(np.random.SeedSequence([seed,s,d,j]).generate_state(1)[0])
                all_rows.append((split,route,day,tick,ix,d,horizon,current_seed))
        result[split]=all_rows
    return result

def mismatch(split,index,rng):
    if split=='test':
        name=NAMES[index%3]
        return name,SCENARIOS[name]
    if split=='validation':
        return 'dev_'+str(index%3),(
            PlantMismatch(gm_multiplier=.94,roll_kp_multiplier=1.06),
            PlantMismatch(wind_intensity_multiplier=.88,wind_direction_offset_deg=8.),
            PlantMismatch(quadratic_surge_multiplier=1.10,quadratic_sway_multiplier=1.08))[index%3]
    # Continuous, combined perturbations exclude every held scenario as an exact tuple.
    return 'random_train',PlantMismatch(
        quadratic_surge_multiplier=rng.uniform(1.02,1.18),quadratic_sway_multiplier=rng.uniform(1.01,1.14),
        roll_kp_multiplier=rng.uniform(.89,1.11),gm_multiplier=rng.uniform(.89,1.11),
        lift_coefficient_multiplier=rng.uniform(.88,1.02),wind_intensity_multiplier=rng.uniform(.83,1.17),
        wind_direction_offset_deg=rng.uniform(-13.,13.))

def commands(previous):
    lo=np.maximum(-MAXIMUM,previous-SLEW)
    hi=np.minimum(MAXIMUM,previous+SLEW)
    mid=(hi+lo)/2.
    half=(hi-lo)/2.
    interior=mid+half*np.clip((previous-mid)/half,-.65,.65)
    return np.array([[r,f] for r in (lo[0],interior[0],hi[0]) for f in (lo[1],interior[1],hi[1])])

class Unsafe(Exception):pass

def actuate(boat,heading,flap,jitter=0.):
    error=(heading-boat.heading+180)%360-180
    desired=np.array([-.45*error+7.*np.rad2deg(boat.yaw_rate)+jitter,flap])
    prev=np.array([boat.rudder,boat.flap])
    return BoatAction(*np.clip(prev+np.clip(desired-prev,[-7.5,-5.],[7.5,5.]),-15.,15.))

def sample(task,attempt):
    split,name,day,tick,ix,day_id,horizon,seed=task
    origin,points=ROUTES[name]
    rng=np.random.default_rng(np.random.SeedSequence([seed,attempt]))
    # Ensure held variants and horizons are not confounded.
    label,variant=mismatch(split,ix+2*day_id,rng)
    leg=(day_id*5+ix+attempt*3)%(len(points)-1)
    start,goal=points[leg:leg+2]
    segment=goal-start
    bearing=np.degrees(np.arctan2(segment[1],segment[0]))%360.
    position=start+segment*rng.uniform(.12,.75)
    lat,lon=origin+position/[M,M*np.cos(np.deg2rad(origin[0]))]
    speed=rng.uniform(.3,1.9)
    boat=BoatState6DOF(lat,lon,(bearing+rng.uniform(-36,36))%360.,speed,
                      surge_speed=speed,wave_phase_rad=rng.uniform(0.,2*np.pi))
    plant=build_truth_plant(demo_plant_parameters(),variant)
    now=np.datetime64(day+'T00:00:00')+np.timedelta64(tick,'s')
    def advance(b,action,forcing):
        steps=plant.step_trace(b,action,forcing,5.)
        depths=trace_depths(WORLD.bathymetry,steps)
        if len(steps)!=100 or not np.isfinite(depths).all() or depths.min()<2.:
            raise Unsafe('shallow substep')
        if any(max(abs(s.pitch),abs(s.heel))>60. for s in steps):raise Unsafe('attitude')
        return steps
    history=[];measured=[];native=[boat]
    turn=rng.uniform(-25.,25.)
    flap=float(rng.choice([-1,1])*rng.uniform(7.,15.))
    for k in range(16):
        t=now-np.timedelta64((15-k)*5,'s')
        env=latest_valid_observation(WORLD,boat,t)
        if env.seabed.depth<2.:raise Unsafe('shallow site')
        truth=plant_forcing(env,variant)
        history.append(boat);measured.append(truth)
        if k<15:
            cmd=actuate(boat,bearing+turn*np.sin(np.pi*k/14),flap,rng.uniform(-3.,3.))
            native.extend(advance(boat,cmd,truth))
            boat=native[-1]
    obs=measured_vector(boat,origin)
    anchor=obs[:2]
    prev=np.deg2rad([boat.rudder,boat.flap])
    grid=commands(prev)
    direction=(goal-anchor)/np.linalg.norm(goal-anchor)
    maps=causal_packet(BUILDER,history,measured,origin,now)
    imu=simulate_imu(native,seed=seed).window(75.)
    if imu is None or imu.shape!=(150,6):raise ValueError('Incomplete IMU')
    telem=maps["telemetry"]
    try:nominal,ncost=phase_blind_nominal(obs,origin,env,grid,prev,direction)
    except ValueError as exc:
        if str(exc)=="Rejected nominal candidate":raise Unsafe(str(exc)) from exc
        raise
    # From here onwards, values are labels or metadata only. Hold the same public
    # bulletin for all six-DOF branches and the tactical continuation.
    nominal_anchor=state_vector(boat,origin)
    targets=[];cost=[];future=[]
    for a in grid:
        branch=boat;rollout=[];action=BoatAction(*np.rad2deg(a))
        for _ in range(4):
            branch=advance(branch,action,truth)[-1]
            rollout.append(branch)
        states=np.vstack([nominal_anchor,*[state_vector(b,origin) for b in rollout]])
        targets.append(physics_features(states[1:],anchor))
        future.append(telemetry_history(history[4:]+rollout,measured[4:]+[truth]*4,origin,anchor))
        cost.append(eq3(states,a,prev,anchor,direction))
    # Closed-loop heading-hold demonstration, no clairvoyant weather or branch selection.
    b=boat;end=[b];valid=True
    for _ in range(horizon//5):
        h=np.radians(b.heading)
        cross_wind=env.wind.u*np.cos(h)-env.wind.v*np.sin(h)
        # Wing trim uses the public wind estimate. The hidden plant coefficients never enter this policy.
        cmd=actuate(b,bearing,13.*np.sign(cross_wind))
        try:b=advance(b,cmd,truth)[-1]
        except Unsafe:
            valid=False;break
        end.append(b)
    if valid:
        y=state_vector(b,origin)
        subgoal=np.array([*((y[:2]-anchor)/1000.),np.sin(y[5]),np.cos(y[5]),b.speed])
        future_tactical=telemetry_history(end[-16:],[truth]*16,origin)
    else:
        subgoal=np.zeros(5);future_tactical=np.zeros_like(telem)
    group=f'{split}_{name}_{day}_{tick:05d}_{seed}'
    obs_times=[latest_epoch(f,now) for f in (BUILDER.wind,BUILDER.current,BUILDER.waves)]
    if not all(np.datetime64(day)<=t<=now for t in obs_times):raise ValueError('Cross-date input or lookahead')
    arrays=dict(telemetry=telem,weather=maps['weather'],bathymetry=maps['bathymetry'],imu=imu,
                commands=grid,nominal=nominal,target=targets,nominal_cost=ncost,cost=cost,
                direction=direction,previous=prev,cross0=0.,route_context=route_features(anchor,start,goal),
                future_telemetry=future,tactical_subgoal=subgoal,tactical_horizon_s=float(horizon),
                tactical_future_telemetry=future_tactical,tactical_valid=valid,group_id=group,
                route=name,day=day,variant=label,utc=str(now),leg=leg+1)
    arrays={k:np.asarray(x,dtype=np.float32) if np.asarray(x).dtype.kind=='f' else np.asarray(x) for k,x in arrays.items()}
    for k,x in arrays.items():
        if x.dtype.kind=='f' and not np.isfinite(x).all():raise ValueError('Non-finite '+k)
    return arrays,dict(group_id=group,seed=seed,leg=leg+1,route=name,day=day,now=str(now),variant=label,
          forcing_valid_utc=list(map(str,obs_times)),mismatch=asdict(variant),
          latlon=[boat.latitude,boat.longitude],tactical_valid=valid,tactical_horizon_s=horizon,
          state_sha256=hashlib.sha256(nominal_anchor.tobytes()).hexdigest())

def run_task(task):
    skipped=[]
    for attempt in range(40):
        try:
            a,r=sample(task,attempt)
            r['rejected']=skipped
            return a,r
        except Unsafe as e:skipped.append(str(e))
        except ValueError as e:
            if not any(w in str(e) for w in ('nearest','Missing','outside','wet','coastal','water')):raise
            skipped.append(str(e))
    raise RuntimeError(f"No valid sample {task}: {skipped}")

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--out',type=Path,default=DEST)
    parser.add_argument('--seed',type=int,default=19861219)
    parser.add_argument('--workers',type=int,choices=[1,2],default=2)
    parser.add_argument('--train-per-cell',type=int,default=4)
    parser.add_argument('--held-per-date',type=int,default=12)
    args=parser.parse_args()
    torch.set_num_threads(1)
    global WORLD,BUILDER,ROUTES
    args.out.mkdir(exist_ok=True,parents=True)
    jobs=cases(args.seed,args.train_per_cell,args.held_per_date)
    routes={};ROUTES={}
    source=json.loads((FROZEN/'protocol.json').read_text())
    for gp,h in source['routes'].items():
        name=Path(gp).stem
        if not any(name in ROUTE_SPLIT[k] for k in SPLITS):continue
        path=FROZEN/'route_snapshot'/gp
        if digest(path)!=h:raise RuntimeError('GPX mismatch')
        node=Route.load_gpx(path)
        coords=np.array([(p.latitude,p.longitude) for p in node.waypoints])
        ROUTES[name]=(coords[0],(coords-coords[0])*[M,M*np.cos(np.deg2rad(coords[0,0]))])
        routes[name]=dict(path=str(path),sha256=h)
    if len(ROUTES)!=7:raise ValueError('Expected 5 training routes and 1 + 1 geographic holdouts')
    if any(set(ROUTE_SPLIT[a])&set(ROUTE_SPLIT[b]) or set(DAYS[a])&set(DAYS[b]) for a in SPLITS for b in SPLITS if a!=b):
        raise ValueError('Overlap in routes or dates')
    # Only the historical state vectors are fingerprinted for a denylist. The
    # old branch outcomes, commands and predictions never determine the samples.
    rank=json.loads((HIST/'cases.json').read_text())
    if digest(HIST/'cases.pt')!=rank['snapshot_sha256']:raise ValueError('Historical cases changed')
    denied={hashlib.sha256(np.asarray(c['state'],dtype=float).tobytes()).hexdigest() for c in torch.load(HIST/'cases.pt',map_location='cpu',weights_only=False)}
    if rank['records']!=408:raise ValueError('Unexpected ranking archive')
    plan=dict(seed=args.seed,train_per_route_day=args.train_per_cell,held_per_day=args.held_per_date,dates=DAYS,
        routes=ROUTE_SPLIT,source=routes,groups={k:len(v) for k,v in jobs.items()},historical_rank_fingerprint=rank['snapshot_sha256'],
        model_inputs='telemetry, weather, bathymetry, imu, commands, nominal, nominal_cost, previous, direction, cross0, route_context and requested tactical horizon. All future fields, realized cost, group and variant metadata are excluded from predictor inputs.',
        imu='10 Hz, 150 rows, NED down acceleration, 100 ms delay, roll/pitch/az/p/q/r in SI, backward differences only.',
        low_rate='16 simulated sensor proxy rows at 5 s. Vertical position, vertical body speed and hidden wave phase are masked. Other low-rate channels are idealized.',
        nominal='Compiled calibrated NMPC screen_commands. Mean wave drag retained. No oscillatory excitation or true phase, no perturbation coefficients.',
        forcing='Latest valid time by product held for local and tactical rollouts. No assertion about unknown historical marine issue times. No future meteorological information.',
        valid_scope='Independent local Fossen branches from newly sampled GPX points. Not uninterrupted routes or sea trials. Tactical rollout follows a fixed leg bearing under frozen forcing. All members of each group share one context and one plant.',
        masks='All 9 low-level commands must be feasible and safe in 20 s. Unsafe tactical continuations are masked. Rejected whole groups are logged.',
        split_criteria='Training on 5 routes and 12 dates with independent continuous mismatches. Distinct validation and test dates and route IDs. The two held stars may share sea area with other routes. No claim of geographical region independence.',
        signatures={str(p):digest(p) for p in [Path(__file__),Path('scripts/sail_v2_data.py'),Path('world/sail_v2_online.py'),Path('world/fossen_6dof.py'),Path('world/sail_jepa_data.py'),Path('scripts/collect_sail_ranking.py'),Path('world/sail_jepa_nmpc_kernel_revised.py'),
                        Path('world/plant_mismatch.py'),Path('scripts/train_greybox_demo.py'),
                        Path('runs/sail-jepa-nmpc-20261209/compiled/sail_calibrated_rollout.so'),
                        Path('runs/sail-jepa-nmpc-20261209/compiled/sail_calibrated_solver.so'),Path('data/marine/all_routes_20261119_20261206/manifest.json')]})
    if any((args.out/(s+'.npz')).exists() for s in SPLITS):raise FileExistsError('Refusing to overwrite previous splits')
    save(args.out/'plan.json',plan)
    WORLD=marine_replay_world('all-routes-20261206',start_time='2026-11-19T00:00:00',end_time='2026-12-06T23:00:00')
    BUILDER=SailJEPAObservationBuilder(WORLD)
    began=time.monotonic(); hashes=set();variants={};manifest={'plan_sha256':digest(args.out/'plan.json'),'splits':{}}
    try:
        with ProcessPoolExecutor(max_workers=args.workers,mp_context=multiprocessing.get_context('fork')) as pool:
            for split in SPLITS:
                samples=[];records=[];variants[split]=set()
                for i,(arrays,meta) in enumerate(pool.map(run_task,jobs[split]),1):
                    h=meta['state_sha256']
                    if h in denied or h in hashes:raise ValueError('State collision')
                    hashes.add(h);variants[split].add(json.dumps(meta['mismatch'],sort_keys=True))
                    samples.append(arrays);records.append(meta)
                    if i%10==0 or i==len(jobs[split]) or i==1:
                        print(split,i,'/',len(jobs[split]),round(time.monotonic()-began,1),'s',flush=True)
                if any(variants[split]&variants[other] for other in variants if other!=split):raise ValueError('Repeated variant')
                batch={k:np.stack([item[k] for item in samples]) for k in samples[0]}
                if len(set(batch['group_id']))!=len(records):raise ValueError('Duplicate group')
                path=args.out/f'{split}.npz'
                with path.with_suffix('.part').open('wb') as f:np.savez_compressed(f,**batch)
                path.with_suffix('.part').replace(path)
                manifest['splits'][split]=dict(sha256=digest(path),shape={k:list(x.shape) for k,x in batch.items()},
                     groups=len(samples),tactical_valid=int(batch['tactical_valid'].sum()),variant_counts=dict(Counter(str(x) for x in batch['variant'])),
                     rejected_groups=sum(len(r['rejected']) for r in records),historical_state_collisions=0,records=records)
                save(args.out/'manifest.json',manifest)
    finally:WORLD.close()

if __name__=='__main__':main()
