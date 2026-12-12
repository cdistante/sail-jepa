"""Retrained JEPA methods and fresh NMPC on the frozen corrected-route benchmark.

Keep the previous Fossen plant and sailing guide; retrain the learned proposals.
Sample updated environmental products at the executed location and time.
Stop and report shallow-water encounters rather than sailing through land.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, replace
import gzip
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np

from scripts.benchmark_greybox_routes import DT, inventory, sha, write_json
from scripts.train_greybox_demo import demo_plant_parameters
from world import BoatAction
from world._geo import METRES_PER_DEGREE_LATITUDE as M
from world.casadi_6dof import forcing_vector, state_vector
from world.exact_shooting import ExactShootingNMPC as CompiledShootingNMPC
from world.sailing_guidance import sailing_distance
from world.coverage_guidance import MarineCoverageBoundary
from world.persistent_coastal_guidance import PersistentCoastalGuidance as SailingGuidance
from world.prediction_envelope import nominal_sea_state_recovery
from world.prediction_feasibility import choose_with_recovery
from world.prediction_trust import nominal_coastal_recovery, prediction_model
from world.fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics
from world.scenario import Route
from world.adajepa_shooting import parameter_hash
from world.adajepa_shooting import AdaJEPAShootingNMPC
from world.adajepa_wind_replay import marine_replay_world
from world.jepa_method_control import learning_state, restore_learning_state
from world.jepa_route_control import RouteMethodController as MethodController, RetrainedLegacyController
from scripts.prepare_jepa_route_data import ROOT
import torch

ARMS = ('nmpc_nominal', 'flat_jepa', 'h_jepa', 'levjepa', 'lewam')
CHECKPOINT = 'data/models/adajepa_guide_spatial/baseline_20260814.pt'
KAN_MODEL = 'runs/greybox-kan-20261201/model/equations/kan_residual.casadi' 
START = np.datetime64('2026-11-19T00:00:00')
ENVIRONMENT_END = np.datetime64('2026-12-06T23:00:00')
ARCHIVE_MANIFEST = Path('data/marine/all_routes_20261119_20261206/manifest.json')


def archive_for_route(route):
    return 'taranto-smoc-20261206' if Path(route).name == 'Taranto.gpx' else 'all-routes-20261206'


def trace_depths(bathymetry, states):
    grid = bathymetry._dataset
    lat = np.array([s.latitude for s in states])
    lon = np.array([s.longitude for s in states])
    rows = np.floor((lat-grid.bounds.bottom)/bathymetry.dy).astype(int)
    cols = np.floor((lon-grid.bounds.left)/bathymetry.dx).astype(int)
    if ((rows < 0) | (rows >= grid.height) | (cols < 0) | (cols >= grid.width)).any():
        raise ValueError('Executed trajectory left the bathymetry grid')
    return -bathymetry.values[rows, cols]


def write_gzip(path, value):
    temporary = path.with_suffix('.tmp')
    with gzip.open(temporary, 'wt') as stream:
        json.dump(value, stream, allow_nan=False, separators=(',', ':'))
    temporary.replace(path)


def episode(job):
    route_path, arm, compiled_dir, output, stall_seconds, max_seconds, resume, checkpoint_every, stop_after_steps = job
    began = perf_counter()
    route = Route.load_gpx(Path(output)/'route_snapshot'/route_path)
    origin = (route.departure.latitude, route.departure.longitude)
    points = np.array([[(w.latitude-origin[0])*M, (w.longitude-origin[1])*M*np.cos(np.radians(origin[0]))]
                       for w in route.waypoints])
    legs = np.diff(points, axis=0)
    lengths = np.linalg.norm(legs, axis=1)
    if np.any(lengths < 1e-6):
        raise ValueError('Consecutive duplicate waypoints')
    nominal_duration = max(86400., float(np.ceil(lengths.sum()/.08/DT)*DT))
    limit = min(nominal_duration, max_seconds) if max_seconds else nominal_duration
    direction = legs[0]/lengths[0]
    state = BoatState6DOF(*origin, np.degrees(np.arctan2(direction[1], direction[0]))%360, .4, surge_speed=.4)
    jepa, hybrid = arm != 'nmpc_nominal', False
    integration = json.loads((Path(output)/'protocol.json').read_text())['integration']
    controller_type = MethodController if integration == 'guarded' else RetrainedLegacyController
    controller = controller_type(compiled_dir, arm) if jepa else CompiledShootingNMPC(compiled_dir)
    guidance_model = CompiledShootingNMPC(compiled_dir, hybrid=False)
    archive = archive_for_route(route_path)
    if START+np.timedelta64(round(limit), 's') > ENVIRONMENT_END:
        raise ValueError('Route-scaled cap exceeds archived forcing; choose an earlier launch or more data')
    world = marine_replay_world(archive, start_time=START, end_time=START+np.timedelta64(round(limit), 's'), route=route)
    def observation(boat, seconds):
        return world.observe(boat, START+np.timedelta64(round(seconds*1000), 'ms'))
    plant = Fossen6DOFSaildroneDynamics(demo_plant_parameters())
    out = Path(output)
    stem = Path(route_path).stem+'_'+arm
    checkpoint = out/(stem+'.checkpoint.pt')
    protocol_digest = sha(out/'protocol.json')
    identity = dict(route=route_path, arm=arm, compiled_dir=compiled_dir, stall_seconds=stall_seconds, max_seconds=max_seconds, protocol_sha256=protocol_digest)
    completed_wall = 0.
    resumed_at = None
    progress_path = out/(stem+'.progress.json')
    trace, diagnostics, events = [], [], []
    guidance = SailingGuidance()
    guidance_info = {}
    leg, elapsed, previous, last_advance = 0, 0., np.zeros(2), 0.
    watchdog_wind = float(np.radians(observation(state, 0).wind.direction))
    best_distance = sailing_distance(points[0], points[1], watchdog_wind)
    terminal, error = 'route_time_cap', None
    min_depth = observation(state, 0).seabed.depth

    if resume and checkpoint.exists():
        saved = torch.load(checkpoint, map_location='cpu', weights_only=False)
        if saved['identity'] != identity:
            raise ValueError('Episode checkpoint does not match the frozen protocol')
        state = BoatState6DOF(**saved['state'])
        guidance = SailingGuidance(**saved['guidance'])
        trace, diagnostics, events = saved['trace'], saved['diagnostics'], saved['events']
        guidance_info = saved['guidance_info']
        leg, elapsed = saved['leg'], saved['elapsed']
        previous = np.array(saved['previous'])
        best_distance, last_advance = saved['best_distance'], saved['last_advance']
        watchdog_wind = saved['watchdog_wind']
        completed_wall = saved['wall_seconds']
        if jepa:
            restore_learning_state(controller, saved['learning'])
        torch.set_rng_state(saved['torch_rng'])
        np.random.set_state(saved['numpy_rng'])
        resumed_at = elapsed
        min_depth = saved['min_depth_m']
    starting_steps = len(trace)
    env = observation(state, elapsed)

    def save_checkpoint():
        saved = dict(identity=identity, state=asdict(state), guidance=asdict(guidance),
            trace=trace, diagnostics=diagnostics, events=events, guidance_info=guidance_info,
            leg=leg, elapsed=elapsed, previous=previous, best_distance=best_distance,
            last_advance=last_advance, watchdog_wind=watchdog_wind,
            learning=learning_state(controller) if jepa else None, torch_rng=torch.get_rng_state(),
            numpy_rng=np.random.get_state(), wall_seconds=completed_wall+perf_counter()-began, min_depth_m=min_depth)
        temporary = checkpoint.with_suffix('.tmp')
        torch.save(saved, temporary)
        temporary.replace(checkpoint)

    def row(command):
        x = state_vector(state, origin)
        d = legs[leg]/lengths[leg]
        along = float((x[:2]-points[leg]) @ d)
        clamped = np.clip(along, 0, lengths[leg])
        return dict(guidance=guidance_info.copy(),
                    forcing_utc=str(env.time), wind=asdict(env.wind), wave=asdict(env.wave), current=asdict(env.current),
                    sailing_distance_m=sailing_distance(x[:2], points[leg+1], watchdog_wind),
                    watchdog_wind_from_rad=watchdog_wind, time_s=elapsed, state=x.tolist(), leg=leg, command_deg=np.degrees(command).tolist(),
                    cte_m=float(np.linalg.norm(x[:2]-(points[leg]+clamped*d))),
                    progress_m=float(lengths[:leg].sum()+clamped),
                    distance_to_waypoint_m=float(np.linalg.norm(x[:2]-points[leg+1])))

    def save_progress():
        current = row(previous)
        info = dict(route=route_path, arm=arm, simulated_seconds=elapsed, route_limit_s=limit,
                    reached_waypoints=len(events), target_waypoints=len(legs), active_waypoint=leg+1,
                    distance_to_waypoint_m=current['distance_to_waypoint_m'], progress_m=current['progress_m'],
                    wall_seconds=completed_wall+perf_counter()-began, state=asdict(state))
        write_json(progress_path, info)

    # Native unsafe cells become rectangles in the local N/E chart. Query
    # their edges, not just their centres, when screening long sailing legs.
    from scipy.spatial import cKDTree
    grid = world.bathymetry._dataset
    unsafe_rows,unsafe_cols = np.nonzero(world.bathymetry.values > -2.)
    unsafe_centres = np.column_stack([
        (grid.bounds.bottom+(unsafe_rows+.5)*world.bathymetry.dy-origin[0])*M,
        (grid.bounds.left+(unsafe_cols+.5)*world.bathymetry.dx-origin[1])*M*np.cos(np.radians(origin[0]))])
    chart_tree = cKDTree(unsafe_centres)
    half_cell = np.array([world.bathymetry.dy*M,world.bathymetry.dx*M*np.cos(np.radians(origin[0]))])/2.
    def clearance(positions):
        _,indices = chart_tree.query(np.atleast_2d(positions),k=min(8,len(unsafe_centres)))
        cells = unsafe_centres[indices]
        offsets = np.maximum(np.abs(np.atleast_2d(positions)[:,None,:]-cells)-half_cell,0.)
        return np.linalg.norm(offsets,axis=-1).min(axis=1)
    def coast(position):
        _,indices = chart_tree.query(position,k=min(8,len(unsafe_centres)))
        cells = unsafe_centres[indices]
        offsets = position-np.clip(position,cells-half_cell,cells+half_cell)
        lengths = np.linalg.norm(offsets,axis=1)
        index = int(np.argmin(lengths))
        normal = offsets[index]/lengths[index] if lengths[index]>1.e-9 else (position-cells[index])/max(np.linalg.norm(position-cells[index]),1.e-9)
        return float(lengths[index]),normal
    coverage = MarineCoverageBoundary(world,origin)
    waypoint_clearance = clearance(points)
    def safe_course(position, velocity, *, recovery=False):
        speed = float(np.linalg.norm(velocity))
        horizon = 600. if recovery else max(600.,300./max(speed,.01))
        horizon = min(horizon, max(100.,np.linalg.norm(points[leg+1]-position))/max(speed,.01))
        positions = position+np.linspace(0.,horizon,13)[:,None]*velocity
        lat = origin[0]+positions[:,0]/M
        lon = origin[1]+positions[:,1]/(M*np.cos(np.radians(origin[0])))
        rows = np.floor((lat-grid.bounds.bottom)/world.bathymetry.dy).astype(int)
        cols = np.floor((lon-grid.bounds.left)/world.bathymetry.dx).astype(int)
        if ((rows<0)|(rows>=grid.height)|(cols<0)|(cols>=grid.width)).any():
            return False
        if np.any(-world.bathymetry.values[rows,cols]<2.):
            return False
        distances = clearance(positions)
        margin = max(20.,min(75. if recovery else 200.,float(waypoint_clearance[leg+1])-40.))
        if distances[0] < margin:
            return bool(distances[1:].min()>=distances[0]-1. and distances[-1]>distances[0])
        return bool(distances.min()>=margin)

    while elapsed < limit-1e-9:
        x = state_vector(state, origin)
        try:
            env = observation(state, elapsed)
        except ValueError as exc:
            terminal, error = 'environment_unavailable', str(exc)
            break
        if env.seabed.depth < 2.:
            terminal, error = 'shallow_water', 'Executed state reached a GEBCO cell shallower than 2 m'
            break
        previous[1] = x[13]
        cycle_began = perf_counter()
        try:
            anchor, reference, guidance_info = guidance.reference(
                x, points[leg], points[leg+1], np.radians(env.wind.direction), elapsed, leg,
                controller=guidance_model, forcing=forcing_vector(env, guidance_model.parameters, origin[0]),
                safe_course=safe_course, recovery_course=lambda p,v:safe_course(p,v,recovery=True), coast=coast, coverage=coverage)
        except ValueError as exc:
            terminal, error = 'guidance_failure', str(exc)
            break
        guidance_seconds = perf_counter()-cycle_began
        if jepa:
            active_goal = route.waypoints[leg+1]
            if guidance_info.get('coastal_recovery') or guidance_info.get('coverage_recovery'):
                temporary = guidance_info['temporary_target_ne_m']
                active_goal = replace(active_goal,latitude=origin[0]+temporary[0]/M,
                    longitude=origin[1]+temporary[1]/(M*np.cos(np.radians(origin[0]))))
            controller.observe(state, env, active_goal)
            controller.navigation = dict(guidance=guidance_info.copy(), clearance=clearance)
        try:
            coastal_nominal = nominal_coastal_recovery(hybrid,guidance_info.get('coastal_recovery',False) or guidance_info.get('coverage_recovery',False),env.wind.speed)
            sea_nominal = nominal_sea_state_recovery(hybrid,env.wave.height if env.wave else 0.)
            coverage_nominal = bool(hybrid and guidance_info.get('coverage_model_recovery',False))
            use_nominal = coastal_nominal or sea_nominal or coverage_nominal
            with prediction_model(controller,guidance_model,use_nominal=use_nominal):
                command, predicted = choose_with_recovery(controller,guidance_model,x, forcing_vector(env, controller.parameters, origin[0]),
                                                        anchor, reference, previous,
                                                        mode='grid' if arm == 'mpc_grid' else 'nmpc',hybrid=hybrid and not use_nominal)
            assert np.all(abs(command-previous) <= controller.slew+1e-7)
            assert np.all(command >= controller.lower-1e-7) and np.all(command <= controller.upper+1e-7)
        except (RuntimeError, ValueError, AssertionError) as exc:
            terminal, error = 'controller_failure', str(exc)
            break
        trace.append(row(command))
        diag = dict(controller.last_diagnostics, guidance_seconds=guidance_seconds, persistent_coastal_reference=guidance_info.get('persistent_coastal_reference',False), nominal_coastal_recovery=coastal_nominal, nominal_sea_state_recovery=sea_nominal, nominal_coverage_recovery=coverage_nominal, prediction_mode='nominal_feasibility_recovery' if controller.last_diagnostics.get('nominal_feasibility_recovery',False) else ('nominal_coverage_recovery' if coverage_nominal else ('nominal_sea_state_recovery' if sea_nominal else ('nominal_coastal_recovery' if coastal_nominal else ('kan' if hybrid else 'nominal')))))
        try:
            substeps = plant.step_trace(state, BoatAction(*np.degrees(command)), env, DT)
            depths = trace_depths(world.bathymetry, substeps)
            if not np.isfinite(depths).all():
                raise ValueError('Missing GEBCO elevation on executed trajectory')
            unsafe = np.flatnonzero(depths < 2.)
            if len(unsafe):
                index = int(unsafe[0])
                min_depth = min(min_depth, float(depths[:index+1].min()))
                state = substeps[index]
                elapsed += (index+1)*DT/len(substeps)
                previous = command.copy()
                terminal, error = 'shallow_water', f'Executed substep reached GEBCO water depth {depths[index]:.1f} m'
                diag.update(jepa_active=jepa, jepa_override=diag.get('jepa_override', False), learning_seconds=0., adaptation=None,
                            controller_cycle_seconds=diag['seconds'])
                diagnostics.append(diag)
                break
            min_depth = min(min_depth, float(depths.min()))
            next_state = substeps[-1]
            nx = state_vector(next_state, origin)
            if not np.isfinite(nx).all():
                raise ValueError('Non-finite plant state')
        except (ArithmeticError, ValueError) as exc:
            trace.pop()
            terminal, error = 'plant_failure', str(exc)
            break
        if jepa:
            try:
                next_env = observation(next_state, elapsed+DT)
                diag.update(controller.learn(next_state, next_env, command))
            except ValueError as exc:
                state, previous, elapsed = next_state, command.copy(), elapsed+DT
                terminal, error = 'environment_unavailable', str(exc)
                diag.update(learning_seconds=0., adaptation=None, controller_cycle_seconds=diag['seconds'])
                diagnostics.append(diag)
                break
        else:
            diag.update(jepa_active=False, jepa_override=False, learning_seconds=0., adaptation=None)
        diag['controller_cycle_seconds'] = diag['seconds']+diag['learning_seconds']+guidance_seconds
        diagnostics.append(diag)
        state, previous, elapsed = next_state, command.copy(), elapsed+DT
        distance = float(np.linalg.norm(nx[:2]-points[leg+1]))
        effort_distance = sailing_distance(nx[:2], points[leg+1], watchdog_wind)
        if distance <= 40.:
            events.append(dict(time_s=elapsed, waypoint_index=leg+1, name=route.waypoints[leg+1].name,
                               distance_m=distance, state=nx.tolist()))
            if leg == len(legs)-1:
                terminal = 'completed'
                break
            leg += 1
            try:
                watchdog_wind = float(np.radians(observation(state, elapsed).wind.direction))
            except ValueError as exc:
                terminal, error = 'environment_unavailable', str(exc)
                break
            best_distance, last_advance = sailing_distance(nx[:2], points[leg+1], watchdog_wind), elapsed
        elif effort_distance < best_distance-5.:
            best_distance, last_advance = effort_distance, elapsed
        elif elapsed-last_advance >= stall_seconds:
            # A stall is a recovery trigger, not a false mission completion.
            # Keep integrating the physical boat through adverse weather.
            guidance.last_refresh = -1.e9
            guidance.last_switch = -1.e9
            diag['stall_recovery'] = True
            last_advance = elapsed
        if len(trace) % 100 == 0:
            save_progress()
        if checkpoint_every and len(trace) % checkpoint_every == 0:
            save_checkpoint()
        if stop_after_steps and len(trace)-starting_steps >= stop_after_steps:
            save_checkpoint()
            save_progress()
            world.close()
            return dict(route=route_path, arm=arm, checkpointed=True, elapsed_s=elapsed)
    trace.append(row(previous))
    times = np.array([d['seconds'] for d in diagnostics])
    summary = dict(route=route_path, arm=arm, terminal=terminal, error=error,
                   elapsed_s=elapsed, route_time_cap_s=limit, stall_window_s=stall_seconds,
                   route_length_m=float(lengths.sum()), progress_m=trace[-1]['progress_m'],
                   reached_waypoints=len(events), target_waypoints=len(legs),
                   final_active_waypoint=leg+1, final_distance_to_waypoint_m=trace[-1]['distance_to_waypoint_m'],
                   cross_track_rmse_m=float(np.sqrt(np.mean([r['cte_m']**2 for r in trace]))),
                   peak_heave_m=max(abs(r['state'][2]) for r in trace),
                   peak_roll_deg=float(np.degrees(max(abs(r['state'][3]) for r in trace))),
                   peak_pitch_deg=float(np.degrees(max(abs(r['state'][4]) for r in trace))),
                   tack_switches=guidance.switches, decisions=len(diagnostics), fallback_count=sum(d['fallback'] for d in diagnostics),
                   decision_p50_ms=float(np.median(times)*1000) if len(times) else None,
                   decision_p95_ms=float(np.percentile(times, 95)*1000) if len(times) else None,
                   deadline_misses=int(np.sum(times > DT)), wall_seconds=completed_wall+perf_counter()-began)
    cycles = np.array([d['controller_cycle_seconds'] for d in diagnostics])
    errors = [d['prequential_latent_mse'] for d in diagnostics if 'prequential_latent_mse' in d]
    updates = [d['adaptation'] for d in diagnostics if d['adaptation'] is not None]
    summary.update(jepa_overrides=sum(d['jepa_override'] for d in diagnostics),
                   adaptation_updates=sum(u['accepted'] for u in updates),
                   adaptation_rejections=sum(not u['accepted'] for u in updates),
                   prequential_latent_mse=float(np.mean(errors)) if errors else None,
                   cycle_p50_ms=float(np.median(cycles)*1000) if len(cycles) else None,
                   cycle_p95_ms=float(np.percentile(cycles,95)*1000) if len(cycles) else None,
                   cycle_deadline_misses=int(np.sum(cycles > DT)),
                   pretrained_parameter_hash=controller.initial_hash if jepa else None,
                   final_parameter_hash=parameter_hash(controller.model) if jepa else None)
    summary.update(persistent_coastal_decisions=sum(d.get('persistent_coastal_reference',False) for d in diagnostics), nominal_coverage_recovery_decisions=sum(d.get('nominal_coverage_recovery',False) for d in diagnostics), nominal_sea_state_recovery_decisions=sum(d.get('nominal_sea_state_recovery',False) for d in diagnostics), nominal_feasibility_recovery_decisions=sum(d.get('nominal_feasibility_recovery',False) for d in diagnostics), nominal_recovery_decisions=sum(d.get('nominal_coastal_recovery',False) for d in diagnostics), resumed_from_seconds=resumed_at, prediction_model='Fossen plus frozen KAN residual' if hybrid else 'Nominal Fossen',
                   kan_residual_sha256=sha(Path(KAN_MODEL)) if hybrid else None, archive=archive,
                   start_utc=str(START), end_utc=str(START+np.timedelta64(round(elapsed*1000), 'ms')),
                   minimum_executed_depth_m=min_depth, route_sha256=sha(Path(output)/'route_snapshot'/route_path), protocol_sha256=protocol_digest,
                   route_fraction=float(min(1.,trace[-1]['progress_m']/lengths.sum())))
    write_gzip(out/(stem+'.json.gz'), dict(summary=summary, points=points.tolist(), origin=origin,
               names=[w.name for w in route.waypoints], trace=trace, diagnostics=diagnostics, waypoint_events=events))
    write_json(progress_path, dict(summary, finished=True))
    if checkpoint.exists():
        checkpoint.unlink()
    world.close()
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--compiled-dir', type=Path, default=Path('runs/guidance-recovery-20261206/compiled'))
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=4)
    parser.add_argument('--routes', nargs='+')
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=ARMS)
    parser.add_argument('--integration', choices=('guarded','legacy'), default='guarded')
    parser.add_argument('--max-seconds', type=float)
    parser.add_argument('--resume', action='store_true')
    parser.add_argument('--checkpoint-every', type=int, default=1000)
    parser.add_argument('--stop-after-steps', type=int)
    args = parser.parse_args()
    routes = [p for p in inventory() if args.routes is None or p.stem in args.routes]
    if not routes or args.workers < 1:
        parser.error('Invalid routes or worker count')
    routes.sort(key=lambda p: Route.load_gpx(p).total_distance_metres)
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    registry_path = Path('runs/guidance-recovery-20261206/comparison_final.json')
    registry = json.loads(registry_path.read_text())['registry']
    base = next(r for r in registry if Path(r['route']).stem == 'costiera' and r['arm'] == 'nmpc_nominal')
    previous = json.loads(Path(base['protocol_path']).read_text())
    # Inherit the physical/data contract, with explicit replacement of the learners.
    inherited = {key:previous[key] for key in ('plant', 'environment', 'environment_files_sha256', 'guidance',
                 'safety', 'duration', 'dt_s', 'radius_m', 'start_utc', 'available_end_utc', 'solver')}
    source_paths = set(previous['sources'])
    source_paths.update(['scripts/benchmark_jepa_methods.py', 'world/jepa_methods.py', 'world/jepa_method_control.py',
                         'scripts/prepare_jepa_methods_data.py', 'scripts/train_jepa_methods.py',
                         'scripts/prepare_jepa_route_data.py', 'scripts/train_jepa_routes.py',
                         'scripts/benchmark_jepa_routes.py', 'world/jepa_route_methods.py', 'world/jepa_route_control.py'])
    model_paths = [ROOT/'models'/arm/'model.pt' for arm in args.arms if arm != 'nmpc_nominal']
    protocol = dict(kind='multiroute_jepa_comparison_v2', integration=args.integration, **inherited,
                    baseline_registry=dict(path=str(registry_path), sha256=sha(registry_path)),
                    data_manifest=dict(path=str(ROOT/'data/manifest.json'), sha256=sha(ROOT/'data/manifest.json')),
                    arms=list(args.arms), max_seconds=args.max_seconds, stall_seconds=21600.,
                    prediction=('Nominal Fossen for every arm. Learned proposals only outside recovery/weak wind/rough sea/low surge/coastal margin; 2 degree trust region; require physical cost improvement >=1e-4, nondecreasing predicted progress and chart clearance. No online updates.' if args.integration=='guarded' else 'Ablation: retrained weights with the original synthetic translated goal and physical cost <=NMPC+2 gate, without candidate chart constraints. Original MethodController.choose is reused exactly. No online updates.'),
                    learned_planner=dict(horizon_s=40, control_s=5, candidates=4, gradient_steps=8,
                        h_jepa='Two levels, stride2, learned 4D macro-actions, 2nd/98th percentile bounds, top-down first-state subgoal; 8 iterations per level.',
                        lewam='K2 C4 history at stride2, 8 Euler flow steps, 2 gradient-refinement steps, proximal weight0.01; execute first5s for common cadence.',
                        levjepa='Frozen video encoder plus separately trained action-conditioned latent predictor; 16-frame history. No camera data.',
                        target=('Two causal nominal 20s rollouts provide a physically consistent 40s goal clip, retaining speed and leeway. No future observations.' if args.integration=='guarded' else 'Original translated synthetic goal, copying current speed and repeating the frame.')),
                    seed=42, sources={p:sha(Path(p)) for p in sorted(source_paths)},
                    routes={str(p):sha(p) for p in routes}, models={str(p):sha(p) for p in model_paths+([ROOT/'models/h_jepa/macro_prior.pt'] if 'h_jepa' in args.arms else [])},
                    compiled={str(p):sha(p) for p in args.compiled_dir.glob('*') if p.suffix in ('.so', '.json')})
    if (out/'protocol.json').exists():
        if not args.resume or json.loads((out/'protocol.json').read_text()) != protocol:
            raise SystemExit('Protocol changed; use a new output directory')
    else:
        for group in ('sources', 'compiled'):
            for filename, digest in previous[group].items():
                if sha(Path(filename)) != digest:
                    raise ValueError('Previous physical benchmark changed: '+filename)
        for path, digest in protocol['environment_files_sha256'].items():
            if sha(Path(path)) != digest:
                raise ValueError('Historical environmental file changed: '+path)
        manifest = json.loads(Path(protocol['data_manifest']['path']).read_text())
        for source in manifest['sources']:
            if sha(Path(source['output'])) != source['output_sha256']:
                raise ValueError('Training data changed: '+source['output'])
        for model_path in model_paths:
            metadata = torch.load(model_path, map_location='cpu', weights_only=False)
            if metadata['source_sha256'] != sha(Path('world/jepa_methods.py')):
                raise ValueError('Model source changed since training')
            if (metadata['route_source_sha256'] != sha(Path('world/jepa_route_methods.py'))
                    or metadata['trainer_sha256'] != sha(Path('scripts/train_jepa_routes.py'))
                    or metadata['manifest_sha256'] != sha(ROOT/'data/manifest.json')):
                raise ValueError('Multi-route training provenance changed')
        write_json(out/'protocol.json', protocol)
        for filename in source_paths:
            dest = out/'source_snapshot'/filename
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(filename, dest)
        for route in routes:
            old = next(r for r in registry if r['route'] == str(route))
            if sha(route) != old['summary']['route_sha256']:
                raise ValueError('Route changed since previous comparison')
            dest = out/'route_snapshot'/route
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(route, dest)
    results, jobs = [], []
    for route in routes:
        if sha(out/'route_snapshot'/route) != protocol['routes'][str(route)]:
            raise ValueError('Route snapshot changed')
        for arm in args.arms:
            path = out/(route.stem+'_'+arm+'.json.gz')
            if args.resume and path.exists():
                with gzip.open(path, 'rt') as stream:
                    result = json.load(stream)
                if result['summary']['protocol_sha256'] != sha(out/'protocol.json'):
                    raise ValueError('Existing result belongs to another protocol')
                results.append(result['summary'])
            else:
                jobs.append((str(route), arm, str(args.compiled_dir), str(out), 21600., args.max_seconds,
                             args.resume, args.checkpoint_every, args.stop_after_steps))
    expected = len(routes)*len(args.arms)
    write_json(out/'comparison.json', dict(complete=len(results) == expected, expected=expected, episodes=results))
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = [pool.submit(episode, job) for job in jobs]
        for future in as_completed(futures):
            result = future.result()
            if not result.get('checkpointed'):
                results.append(result)
                write_json(out/'comparison.json', dict(complete=len(results) == expected, expected=expected, episodes=results))
            print(json.dumps(result), flush=True)


if __name__ == '__main__':
    main()

