"""Counterfactual weather windows on the SAME archived star training track.

These are physically integrated local 160 s windows, not newly completed
full-star missions and not real measurements. No evaluation-route state is used.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
import json
from pathlib import Path
import numpy as np
from scripts.benchmark_greybox_routes import sha, write_json
from scripts.train_greybox_demo import demo_plant_parameters
from world import BoatAction, Current, Wave, Wind, WorldObservation
from world._geo import METRES_PER_DEGREE_LATITUDE as M
from world.casadi_6dof import state_vector, forcing_vector, substep_function
from world.fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics
from world.jepa_method_control import environment_vector
from world.jepa_dynamics import damping_basis
from world.scenario import Route

ROOT = Path('runs/jepa-dynamics-weather-20261208')
SOURCE = Path('runs/jepa-routes-20261208/data/train_offshore_train_spokes_nmpc_nominal.npz')
ROUTE = Path('experiments/routes/offshore_train_spokes.gpx')
# Within/near the archived training track envelope, with held-out combinations.
SCENARIOS = dict(train=[(1.5,0,.4,4,.03,90),(3,45,.7,5,.1,180),
    (5,90,.9,6,.2,270),(8,135,1.3,6.5,.3,0),(12,180,1.8,7,.2,90),
    (4,225,.6,5,.15,180),(7,270,1.1,6,.25,270),(10,315,1.6,7,.1,0)],
    validation=[(2.5,22.5,.55,4.5,.08,135),(9,202.5,1.5,6.5,.28,315)],
    test=[(6,112.5,1.,5.5,.18,45),(11,292.5,1.9,7,.32,225)])


def boat_from_vector(x, origin):
    return BoatState6DOF(origin[0]+x[0]/M, origin[1]+x[1]/(M*np.cos(np.radians(origin[0]))),
        np.degrees(x[5])%360, float(np.hypot(x[6], x[7])), heel=np.degrees(x[3]),
        flap=np.degrees(x[13]), surge_speed=x[6], sway_speed=x[7], yaw_rate=x[11],
        heave_m=x[2], pitch=np.degrees(x[4]), heave_speed=x[8], roll_rate=x[9],
        pitch_rate=x[10], wave_phase_rad=x[12])


def environment(boat, values, time=0.):
    speed, direction, height, period, current, current_direction = values
    direction = np.radians(direction)
    cd = np.radians(current_direction)
    return WorldObservation(np.datetime64('2026-11-19')+np.timedelta64(round(time*1000), 'ms'), boat,
        Wind(-speed*np.sin(direction), -speed*np.cos(direction), speed, np.degrees(direction)%360),
        Wave(height, np.degrees(direction)%360, period),
        Current(current*np.sin(cd), current*np.cos(cd), current, np.degrees(cd)%360, 0), None, None, None, ())


def make_case(job):
    split, case, values, count, unaugmented = job
    tag = f'{split}_{"archive" if unaugmented else "diverse"}_{case:02d}'
    target = ROOT/'data'/f'{tag}.npz'
    if target.exists():
        return dict(path=str(target), sha256=sha(target), split=split, case=case, unaugmented=unaugmented, windows=count)
    data = np.load(SOURCE)
    route = Route.load_gpx(ROUTE); origin = route.departure.latitude, route.departure.longitude
    plant = Fossen6DOFSaildroneDynamics(demo_plant_parameters())
    nominal = Fossen6DOFSaildroneDynamics()
    _, feature_fn = substep_function()
    inertia = np.array(nominal.parameters.effective_inertia)
    # Whole nonoverlapping 165 s blocks; source blocks are disjoint by split.
    starts = np.arange(0, len(data['states'])-33, 40)
    mask = np.arange(len(starts))%4
    starts = starts[mask < 2] if split == 'train' else starts[mask == (2 if split == 'validation' else 3)]
    rng = np.random.default_rng(9000+case+(0 if split=='train' else 100 if split=='validation' else 200))
    chosen = starts[np.linspace(0,len(starts)-1,count,dtype=int)]
    ss, ee, aa, ff, yy, bb = [], [], [], [], [], []
    for start in chosen:
        boat = boat_from_vector(data['states'][start].astype(float), origin)
        states, envs, actions, features, labels, bases = [], [], [], [], [], []
        for k in range(33):
            if unaugmented:
                e = data['env'][start+k]
                speed = float(np.hypot(*e[:2])*10)
                direction = np.degrees(np.arctan2(-e[0], -e[1]))%360
                env = environment(boat, (speed,direction,e[4]*2,e[5]*10,np.hypot(*e[2:4]),np.degrees(np.arctan2(e[2],e[3]))%360), k*5)
                env = replace(env, wave=Wave(e[4]*2, np.degrees(np.arctan2(e[6],e[7]))%360, e[5]*10))
            else:
                s,d,h,p,c,cd = values
                # Smooth within-window gusts and veering, no future input to encoder.
                phase = (start*5+k*5)/600
                env = environment(boat,(s*(1+.08*np.sin(phase)),d+8*np.sin(phase*.7),h,p,c,cd),k*5)
            x = state_vector(boat, origin)
            a = np.clip(data['actions'][start+k]*15 + rng.uniform(-1,1,2), -15, 15)
            if k:
                a = np.clip(a, np.degrees(actions[-1])-np.array([7.5,5]), np.degrees(actions[-1])+np.array([7.5,5]))
            action = BoatAction(*a)
            f = np.asarray(feature_fn(x, np.radians(a), forcing_vector(env,nominal.parameters,origin[0]))).ravel()
            actual = state_vector(plant.step(boat,action,env,.05),origin)[6:12]
            predicted = state_vector(nominal.step(boat,action,env,.05),origin)[6:12]
            y = inertia*(actual-predicted)/.05
            states.append(x); envs.append(environment_vector(env)); actions.append(np.radians(a))
            features.append(f); labels.append(y[[0,1,5]]); bases.append(damping_basis(f))
            if k < 32: boat = plant.step(boat,action,env,5.)
        ss.append(states); ee.append(envs); aa.append(np.array(actions)/np.radians(15))
        ff.append(features); yy.append(labels); bb.append(bases)
    target.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(target, states=np.array(ss,dtype=np.float32), env=np.array(ee,dtype=np.float32),
        actions=np.array(aa,dtype=np.float32), features=ff, residual_loads=yy, basis=bb, source_starts=chosen)
    return dict(path=str(target),sha256=sha(target),split=split,case=case,unaugmented=unaugmented,windows=count)


def main():
    p=argparse.ArgumentParser();p.add_argument('--workers',type=int,default=8);p.add_argument('--windows',type=int,default=64);args=p.parse_args()
    ROOT.mkdir(parents=True,exist_ok=True)
    jobs=[(split,i,v,args.windows,False) for split,values in SCENARIOS.items() for i,v in enumerate(values)]
    jobs += [('train',i,v,args.windows,True) for i,v in enumerate(SCENARIOS['train'])]
    results=[]
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        for f in as_completed([pool.submit(make_case,j) for j in jobs]):
            result=f.result();results.append(result);print(result,flush=True)
    write_json(ROOT/'data/manifest.json',dict(kind='counterfactual_star_weather_windows',dt_s=5,frames=33,
        synthetic=True,real_measurements=False,full_star_missions=False,source=str(SOURCE),source_sha256=sha(SOURCE),
        route=str(ROUTE),route_sha256=sha(ROUTE),scenarios=SCENARIOS,sources=sorted(results,key=lambda r:r['path']),
        split_policy='Disjoint source blocks and held-out weather combinations; same star geography. No mission evaluation routes used for fitting.',
        label_source='Difference of actual and nominal independent Python Fossen one-substep velocities at the observed state; privileged, noise-free simulator labels.',
        limitations='Short off-policy 160 s physical windows initialized along the complete archived star track. Replayed/dithered teacher actions; not completed star routes in each weather. Finite-depth wave effects omitted in training windows.'))


if __name__=='__main__':main()
