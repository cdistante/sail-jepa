"""Paired, time-limited synthetic-water replays of every project GPX route.

No charts, archived weather, AIS, or obstacle-clearance claims are made here.
The independent Python plant is identical across arms; only predictions vary.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import platform
import shutil
from time import perf_counter

import numpy as np

from scripts.train_greybox_demo import demo_plant_parameters
from world import BoatAction, Current, Wave, Wind, WorldObservation
from world._geo import METRES_PER_DEGREE_LATITUDE
from world.casadi_6dof import forcing_vector, state_vector, substep_function
from world.casadi_nmpc import CasadiNMPC
from world.fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics
from world.scenario import Route

ARMS = ('mpc_grid', 'nmpc_nominal', 'nmpc_kan')
DT = 5.


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix+'.tmp')
    tmp.write_text(json.dumps(value, indent=2, allow_nan=False)+'\n')
    tmp.replace(path)


def inventory():
    return sorted([*Path('current_route').glob('*.gpx'), *Path('experiments/routes').rglob('*.gpx')])


def observation(state, elapsed):
    # One disclosed synthetic weather history shared by all routes and arms.
    # Slow time variation is unknown beyond each sampled, held prediction.
    wn = 3.+.4*np.sin(elapsed/160)
    we = 5.+.5*np.cos(elapsed/200)
    cn, ce = .07+.02*np.sin(elapsed/180), .10
    return WorldObservation(np.datetime64('2026-11-22T12:00:00')+np.timedelta64(round(elapsed*1000), 'ms'), state,
                            Wind(we, wn, np.hypot(we, wn), np.degrees(np.arctan2(-we, -wn))%360),
                            Wave(.5+.1*np.sin(elapsed/140), 65., 6.),
                            Current(ce, cn, np.hypot(ce, cn), np.degrees(np.arctan2(ce, cn)), 0.),
                            None, None, None, ())


def episode(job):
    import casadi as ca
    route_path, arm, duration, model_dir, output = job
    began = perf_counter()
    route = Route.load_gpx(route_path)
    origin = (route.departure.latitude, route.departure.longitude)
    points = np.array([[(w.latitude-origin[0])*METRES_PER_DEGREE_LATITUDE,
                        (w.longitude-origin[1])*METRES_PER_DEGREE_LATITUDE*np.cos(np.radians(origin[0]))]
                       for w in route.waypoints])
    legs = np.diff(points, axis=0)
    lengths = np.linalg.norm(legs, axis=1)
    if np.any(lengths < 1e-6):
        raise ValueError(f'Coincident consecutive waypoints in {route_path}')
    direction = legs[0]/lengths[0]
    heading = np.degrees(np.arctan2(direction[1], direction[0]))%360
    state = BoatState6DOF(*origin, heading, .4, surge_speed=.4)
    residual = ca.Function.load(str(Path(model_dir)/'equations/kan_residual.casadi')) if arm == 'nmpc_kan' else None
    mpc = CasadiNMPC(residual=residual)
    plant = Fossen6DOFSaildroneDynamics(demo_plant_parameters())
    _, features = substep_function()
    with np.load(Path(model_dir)/'spline_kan.npz') as data:
        domain_lo, domain_hi = data['lower'], data['upper']
    trace, leg, elapsed, terminal = [], 0, 0., 'time_limit'
    previous = np.zeros(2)
    diagnostics = []
    while elapsed < duration-1e-9:
        x = state_vector(state, origin)
        direction = legs[leg]/lengths[leg]
        along = float((x[:2]-points[leg]) @ direction)
        cte = float(np.linalg.norm(x[:2]-(points[leg]+np.clip(along, 0, lengths[leg])*direction)))
        progress = float(lengths[:leg].sum()+np.clip(along, 0, lengths[leg]))
        env = observation(state, elapsed)
        force = forcing_vector(env, mpc.parameters, origin[0])
        previous[1] = x[13]
        try:
            action, predicted = mpc.choose(x, force, points[leg], direction, previous,
                                           mode='grid' if arm == 'mpc_grid' else 'nmpc')
        except (RuntimeError, ValueError) as error:
            terminal = 'controller_failure'
            diagnostics.append(dict(error=str(error)))
            break
        diag = dict(mpc.last_diagnostics)
        diagnostic_features = np.asarray(features(x, action, force)).ravel()
        outside = (diagnostic_features < domain_lo) | (diagnostic_features > domain_hi)
        diag['outside_training_box'] = bool(outside.any())
        diag['outside_velocity_box'] = bool(outside[[0, 1, 5]].any())
        diag['actuator_violation'] = bool(np.any(action < mpc.lower-1e-7) or np.any(action > mpc.upper+1e-7)
                                           or np.any(abs(action-previous) > mpc.slew+1e-7))
        applied = BoatAction(*np.degrees(action))
        try:
            next_state = plant.step(state, applied, env, DT)
            nx = state_vector(next_state, origin)
            if not np.isfinite(nx).all():
                raise ValueError('Non-finite plant state')
        except (ArithmeticError, ValueError) as error:
            terminal = 'plant_failure'
            diag['error'] = str(error)
            diagnostics.append(diag)
            break
        difference = predicted[:, 1]-nx
        difference[[5, 12]] = (difference[[5, 12]]+np.pi)%(2*np.pi)-np.pi
        diag['one_step_velocity_error'] = difference[6:12].tolist()
        diagnostics.append(diag)
        trace.append(dict(time_s=elapsed, state=x.tolist(), cte_m=cte, progress_m=progress,
                          leg=leg, command_deg=np.degrees(action).tolist()))
        state, previous, elapsed = next_state, action.copy(), elapsed+DT
        # A waypoint is reached by the executed state, never by a prediction.
        if np.linalg.norm(nx[:2]-points[leg+1]) <= 40:
            if leg == len(legs)-1:
                terminal = 'completed'
                break
            leg += 1
    x = state_vector(state, origin)
    direction = legs[leg]/lengths[leg]
    along = float((x[:2]-points[leg]) @ direction)
    progress = float(lengths[:leg].sum()+np.clip(along, 0, lengths[leg]))
    cte = float(np.linalg.norm(x[:2]-(points[leg]+np.clip(along, 0, lengths[leg])*direction)))
    trace.append(dict(time_s=elapsed, state=x.tolist(), cte_m=cte, progress_m=progress, leg=leg,
                      command_deg=np.degrees(previous).tolist()))
    valid = [d for d in diagnostics if 'seconds' in d]
    times = np.array([d['seconds'] for d in valid])
    vel_error = np.array([d['one_step_velocity_error'] for d in valid if 'one_step_velocity_error' in d])
    summary = dict(route=str(route_path), arm=arm, route_length_m=float(lengths.sum()),
                   elapsed_s=elapsed, terminal=terminal, progress_m=progress,
                   route_fraction=progress/float(lengths.sum()), reached_waypoints=leg+int(terminal == 'completed'),
                   target_waypoints=len(legs), cross_track_rmse_m=float(np.sqrt(np.mean([r['cte_m']**2 for r in trace]))),
                   peak_roll_deg=float(np.degrees(max(abs(r['state'][3]) for r in trace))),
                   decisions=len(valid), fallback_count=sum(d['fallback'] for d in valid),
                   deadline_misses=int(np.sum(times > DT)), actuator_violations=sum(d['actuator_violation'] for d in valid),
                   outside_training_box=sum(d['outside_training_box'] for d in valid),
                   outside_velocity_box=sum(d['outside_velocity_box'] for d in valid),
                   latency_p50_ms=float(np.median(times)*1000) if len(times) else None,
                   latency_p95_ms=float(np.percentile(times, 95)*1000) if len(times) else None,
                   velocity_prediction_rmse=np.sqrt(np.mean(vel_error**2, axis=0)).tolist() if len(vel_error) else None,
                   wall_seconds=perf_counter()-began)
    path = Path(output)/(Path(route_path).stem+'_'+arm+'.json.gz')
    with gzip.open(path.with_suffix('.tmp'), 'wt') as stream:
        json.dump(dict(summary=summary, points=points.tolist(), origin=origin, trace=trace, diagnostics=diagnostics),
                  stream, allow_nan=False)
    path.with_suffix('.tmp').replace(path)
    return summary


def main():
    import casadi as ca
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--model-dir', type=Path, required=True)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--duration', type=float, default=600.)
    parser.add_argument('--workers', type=int, default=1)
    parser.add_argument('--routes', nargs='+', help='Optional route stems; default every GPX')
    parser.add_argument('--resume', action='store_true')
    args = parser.parse_args()
    if args.duration < DT or args.duration % DT or args.workers < 1:
        parser.error('Use a positive multiple of 5 s and at least one worker')
    routes = [p for p in inventory() if args.routes is None or p.stem in args.routes]
    if not routes or (args.routes and set(args.routes)-{p.stem for p in routes}):
        parser.error('Unknown/empty route selection')
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    sources = [Path(p) for p in ('world/fossen.py', 'world/fossen_6dof.py', 'world/kan_residual.py',
                                 'world/kan_symbolic.py', 'world/casadi_6dof.py', 'world/casadi_nmpc.py',
                                 'scripts/train_kan_6dof.py', 'scripts/train_greybox_demo.py',
                                 'scripts/benchmark_greybox_routes.py', 'config.py')]
    protocol = dict(kind='synthetic_parameter_mismatch_navigation', real_measurements=False,
                    environment='Uniform synthetic open water; no bathymetry, coast, AIS or obstacle constraints.',
                    scope='First requested seconds of each route, or arrival. Time limit does not mean route completed.',
                    arms=ARMS, dt_s=DT, horizon_s=20, stages=4, command='One held rudder/flap pair, replanned every 5 s',
                    objective='Shared local-line cost for all arms; this grid baseline is specific to this benchmark.',
                    hessian='IPOPT limited-memory; exact CasADi Jacobians. Residual Hessian export available.',
                    duration_s=args.duration, workers=args.workers,
                    timing='Measured under concurrent load' if args.workers > 1 else 'Serial CPU wall time',
                    python=platform.python_version(), casadi=ca.__version__,
                    route_sha256={str(p): sha(p) for p in routes}, source_sha256={str(p): sha(p) for p in sources},
                    model_sha256={str(p): sha(p) for p in args.model_dir.rglob('*') if p.is_file()},
                    plant_parameters=asdict(demo_plant_parameters()))
    protocol = json.loads(json.dumps(protocol))
    if (out/'protocol.json').exists():
        if not args.resume or json.loads((out/'protocol.json').read_text()) != protocol:
            raise SystemExit('Existing protocol differs or --resume missing. Choose a fresh directory.')
    else:
        write_json(out/'protocol.json', protocol)
        for path in sources:
            snapshot = out/'source_snapshot'/path
            snapshot.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(path, snapshot)
    jobs, results = [], []
    for path in routes:
        for arm in ARMS:
            target = out/(path.stem+'_'+arm+'.json.gz')
            if args.resume and target.exists():
                with gzip.open(target, 'rt') as stream:
                    results.append(json.load(stream)['summary'])
            else:
                jobs.append((str(path), arm, args.duration, str(args.model_dir), str(out)))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(episode, job): job for job in jobs}
        for future in as_completed(futures):
            result = future.result()
            results.append(result)
            results.sort(key=lambda r: (r['route'], r['arm']))
            write_json(out/'comparison.json', dict(complete=len(results) == len(routes)*len(ARMS),
                                                  expected=len(routes)*len(ARMS), episodes=results))
            print(f"[{len(results)}/{len(routes)*len(ARMS)}] {Path(result['route']).stem}/{result['arm']}: "
                  f"{result['terminal']}, {result['progress_m']:.1f} m, CTE {result['cross_track_rmse_m']:.1f} m, "
                  f"fallback {result['fallback_count']}/{result['decisions']}", flush=True)


if __name__ == '__main__':
    main()
