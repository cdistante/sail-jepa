"""Paired, phase-blind, closed-loop v2 pilots on Small Route and Offshore Final Star.

Run from the project root using python -m scripts.pilot_sail_v2 --root STUDY.
A shortened --cap-s run is always stored separately. Restarting rechecks and
reuses complete, intact episodes and reruns interrupted episodes from t=0.
"""
from __future__ import annotations

import argparse
from collections import Counter, deque
from concurrent.futures import ProcessPoolExecutor, as_completed
import csv
from dataclasses import asdict
import fcntl
import json
import os
from pathlib import Path
from time import perf_counter

for key in ('OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'OPENBLAS_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch

from scripts import benchmark_sail_jepa_mismatch as sim
from scripts.benchmark_greybox_routes import sha, write_json
from scripts.benchmark_jepa_dynamics import ARCHIVE_MANIFEST
from scripts.sail_peer_roll_intervals import native_moments
from scripts.sail_v2_data import causal_packet, latest_valid_observation, measured_vector
from scripts.train_sail_v2 import inputs, load_model
from world.sail_jepa_data import route_features
from world.sail_jepa_nmpc_kernel import DEFAULT_COMPILED
from world.sail_v2_nmpc import V2NMPC, calibrate_tactical
from world.sail_v2_online import IMUBuffer, TacticalGuidance

DAYS = ('2026-11-26', '2026-12-01', '2026-12-06')
SCENARIOS = ('nominal', 'weather_minus', 'hydrodynamics')
ARMS = ('physical', 'supervised', 'jepa', 'jepa_adaptive', 'jepa_tactical')
ROUTE = 'current_route/small route.gpx'
OFFSHORE = 'experiments/routes/offshore_final_spokes.gpx'
SNAPSHOT = Path('runs/sail-jepa-final-20261210/missions/nominal')
GPX = SNAPSHOT / 'route_snapshot' / ROUTE
CAP = 3600
RECOVERY = ('coastal_recovery', 'coverage_recovery', 'coverage_model_recovery', 'clearance_recovery')


def checkpoint(root, variant):
    return root / 'training' / f'{variant}_42' / 'best.pt'


def imu_seed(day, scenario):
    return 42 + DAYS.index(day) * len(SCENARIOS) + SCENARIOS.index(scenario)


def protocol(root, cap, route_file=ROUTE):
    gpx = SNAPSHOT / 'route_snapshot' / route_file
    if route_file not in (ROUTE,OFFSHORE) or sha(gpx) != json.loads((SNAPSHOT/'protocol.json').read_text())['routes'][route_file]:
        raise ValueError('Frozen route snapshot changed')
    for variant in ('jepa','supervised'):
        fit = json.loads((checkpoint(root,variant).parent/'fit.json').read_text())
        if fit['trained_sha256'] != sha(checkpoint(root,variant)):
            raise ValueError('Missing or changed seed 42 checkpoint')
    if (sim.DT, sim.RADIUS) != (5., 40.):
        raise ValueError('Unexpected integration or waypoint settings')
    sources = [
        Path(__file__), Path('scripts/sail_v2_data.py'), Path('scripts/train_sail_v2.py'),
        Path('scripts/benchmark_sail_jepa_mismatch.py'), Path('scripts/sail_peer_roll_intervals.py'),
        *(Path(f'world/{name}.py') for name in (
            'sail_v2_nmpc', 'sail_v2_online', 'sail_jepa_v2', 'sail_jepa_data',
            'sail_jepa_nmpc_kernel_grid_first', 'sail_jepa_nmpc_revised',
            'plant_mismatch', 'fossen_6dof', 'persistent_coastal_guidance', 'adajepa_wind_replay')),
        *sorted(DEFAULT_COMPILED.glob('sail_calibrated_*.so')),
        *sorted((sim.REFERENCE/'compiled').glob('nominal_*.so')),
    ]
    return dict(
        route=route_file, route_sha256=sha(gpx),
        scope='First hour only' if route_file==OFFSHORE else 'Short route with one-hour cap', days=list(DAYS), arms=list(ARMS),
        scenarios={s: asdict(sim.SCENARIOS[s]) for s in SCENARIOS},
        start_utc='00:00:00', cap_s=cap, smoke=cap < CAP, radius_m=40, control_s=5,
        substep_s=.05, depth_floor_m=2., trim=False, max_iter=20, beta_l1_bound=.12,
        predictor='Calibrated NMPC, oscillatory forcing and hidden vertical state masked',
        weather='Latest available valid timestamp per field. Issue timestamps are unavailable.',
        training_seed=42, imu_seeds={d: {s: imu_seed(d,s) for s in SCENARIOS} for d in DAYS},
        calibration='Validation only, 300 / 600 / 900 s, best empirical directional hit rate',
        archive=sim.archive_for_route(route_file), archive_manifest_sha256=sha(ARCHIVE_MANIFEST),
        validation_sha256=sha(root/'data'/'validation.npz'),
        checkpoint_sha256={v: sha(checkpoint(root,v)) for v in ('jepa','supervised')},
        source_sha256={str(p.relative_to(Path.cwd()) if p.is_absolute() else p): sha(p) for p in sources},
    )


def controller_for(root, arm):
    model = None if arm == 'physical' else load_model(checkpoint(root, 'supervised' if arm == 'supervised' else 'jepa'))
    calibration = None
    if arm == 'jepa_tactical':
        calibration = calibrate_tactical(model, inputs(root/'data', 'validation', 'cpu'))
    controller = V2NMPC(model, adapt=arm in ('jepa_adaptive','jepa_tactical'), tactical_calibration=calibration)
    if controller.kernel.max_iter != 20:
        raise ValueError('Solver iteration budget changed')
    return controller, calibration


def check_command(command, previous, kernel, diag):
    if (not np.isfinite(command).all() or np.any(command < kernel.lower - 1e-7)
            or np.any(command > kernel.upper + 1e-7)
            or np.any(np.abs(command - previous) > kernel.slew + 1e-7)):
        raise ValueError('Actuator or slew limit violation')
    if not 0 <= diag['beta_l1'] <= .12 + 1e-12:
        raise ValueError('Unbounded learned cost')


def navigate(root, day, scenario, arm, cap, route, world):
    start = np.datetime64(day+'T00:00:00')
    origin = np.array([route.departure.latitude, route.departure.longitude])
    scale = sim.M * np.array([1., np.cos(np.radians(origin[0]))])
    points = (np.array([(p.latitude, p.longitude) for p in route.waypoints]) - origin) * scale
    heading = np.degrees(np.arctan2(*(points[1]-points[0])[::-1])) % 360.
    state = sim.BoatState6DOF(*origin, float(heading), .4, surge_speed=.4)
    previous = np.zeros(2)
    variant = sim.SCENARIOS[scenario]
    plant = sim.build_truth_plant(sim.demo_plant_parameters(), variant)
    chart = sim.ChartSafety(world.bathymetry, origin, scale)
    margins = chart.clearance(points)
    coverage = sim.MarineCoverageBoundary(world, origin)
    guide = TacticalGuidance()
    guidance_model = sim.ExactShootingNMPC(sim.REFERENCE/'compiled')
    controller, calibration = controller_for(root, arm)
    builder = sim.SailJEPAObservationBuilder(world)
    boats, sensors, imu = deque(maxlen=16), deque(maxlen=16), IMUBuffer()
    noise = np.random.default_rng(imu_seed(day, scenario))
    rows, events, rolls = [], [], [state.heel]
    states = [sim.state_vector(state, origin)]
    elapsed, leg = 0., 0
    status, error = 'route_time_cap', None
    minimum = float(world.bathymetry.sample(*origin).depth)
    while elapsed < cap:
        now = start + np.timedelta64(int(elapsed), 's')
        target, margin = points[leg+1], margins[leg+1]
        try:
            forecast = latest_valid_observation(world, state, now)
            truth = sim.plant_forcing(forecast, variant)
        except ValueError as exc:
            status, error = 'environment_unavailable', str(exc)
            break
        if forecast.seabed.depth < 2.:
            status, error = 'shallow_water', 'Initial depth below 2 m'
            break
        start_cycle = perf_counter()
        # The truth forcing contributes to the telemetry only via simulated
        # sensor channels. The map and both physical predictors use the archive.
        boats.append(forecast.boat)
        sensors.append(truth)
        x = measured_vector(forecast.boat, origin)
        previous[1] = x[13]
        forcing = sim.forcing_vector(forecast, guidance_model.parameters, origin[0])
        forcing[4:10] = 0.
        packet = causal_packet(builder, boats, sensors, origin, now) if len(boats) == 16 else None
        hint = controller.prepare(packet, imu.window(elapsed), route_features(x[:2], points[leg], target), elapsed)
        try:
            anchor, direction, info = guide.reference(
                x, points[leg], target, np.radians(forecast.wind.direction), elapsed, leg,
                controller=guidance_model, forcing=forcing, coast=chart.coast, coverage=coverage,
                safe_course=lambda p, v: chart.safe_course(p, v, target, margin),
                recovery_course=lambda p, v: chart.safe_course(p, v, target, margin, recovery=True),
                tactical=hint, depth_m=forecast.seabed.depth, path_safe=chart.path_safe)
        except (RuntimeError, ValueError) as exc:
            status, error = 'guidance_failure', str(exc)
            break
        clearance = float(info.get('coverage_model_margin_m', info.get('coverage_margin_m', np.inf)))
        constrained = bool(info.get('coverage_recovery') or clearance < 500.)

        def path_safe(positions):
            return chart.path_safe(positions) and (not constrained or bool(np.min(coverage.query(positions)[0]) >= 0.))

        try:
            coastal = info.get('coastal_clearance_m')
            command, _ = controller.choose(
                x, forcing, anchor, direction, previous, path_safe=path_safe, depth_m=forecast.seabed.depth,
                coastal_clearance_m=chart.coast(x[:2])[0] if coastal is None else coastal,
                recovery=any(info.get(k) for k in RECOVERY))
            diag = controller.last_diagnostics
            check_command(command, previous, controller.kernel, diag)
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            status, error = 'controller_failure', str(exc)
            break
        cycle_ms = 1000.*(perf_counter()-start_cycle)
        action = sim.BoatAction(*np.degrees(command))
        try:
            native = plant.step_trace(state, action, truth, sim.DT)
            depths = sim.trace_depths(world.bathymetry, native)
            if len(native) != 100 or not np.isfinite(depths).all():
                raise ValueError('Incomplete native 20 Hz depth trace')
            unsafe = np.flatnonzero(depths < 2.)
            n = int(unsafe[0])+1 if len(unsafe) else len(native)
            executed = native[:n]
            nxt = sim.state_vector(executed[-1], origin)
            if not np.isfinite(nxt).all():
                raise ValueError('Non-finite executed state')
        except (ArithmeticError, ValueError) as exc:
            status, error = 'plant_failure', str(exc)
            break
        after = perf_counter()
        update = {}
        if not len(unsafe):
            imu.extend_states([state, *native], start_s=elapsed, rng=noise)
            update = controller.commit(command)
            if update.get('updated') and update.get('issued_s') != elapsed-20.:
                raise ValueError('Non-causal context update')
        update_ms = 1000.*(perf_counter()-after)
        depth = float(depths[:n].min())
        minimum = min(minimum, depth)
        sq, above, excess = native_moments(state.heel, executed)
        end = elapsed + .05*n
        distance = float(np.linalg.norm(nxt[:2] - target))
        rows.append(dict(
            start_s=elapsed, end_s=end, target_index=leg+1, distance_m=distance, min_depth_m=depth,
            measured=x, command_deg=np.degrees(command), direction=direction.copy(),
            decision_ms=cycle_ms, update_ms=update_ms, roll_sq_deg2_s=sq, above10_s=above,
            excess10_deg_s=excess, beta_l1=diag['beta_l1'], coefficients=diag['coefficients'],
            forecast_active=diag['forecast_active'], forecast_reason=diag['forecast_reason'],
            tactical_hint=hint is not None, tactical_active=info['tactical_active'],
            tactical_horizon_s=0. if hint is None else float(hint.horizon_s),
            tactical_confidence=0. if hint is None else float(hint.confidence),
            tactical_reason=info['tactical_reason'], tack_switches=guide.switches,
            fallback=diag['fallback'], iterations=diag['iterations'], solver_status=str(diag['ipopt_return_status']),
            updated=update.get('updated',False), update_mode=update.get('mode') or '',
            issued_s=-1. if update.get('issued_s') is None else update['issued_s'],
            update_reason=update.get('reason','disabled'), rollbacks=update.get('rollbacks',0),
            correction_norm=update.get('correction_norm',0.)))
        rolls.extend(b.heel for b in executed)
        states.append(nxt)
        elapsed, state, previous = end, executed[-1], command.copy()
        if len(unsafe):
            status, error = 'shallow_water', f'Executed depth {depth:.3f} m'
            break
        if distance <= sim.RADIUS:
            leg += 1
            events.append(dict(index=leg, name=route.waypoints[leg].name, time_s=elapsed, distance_m=distance))
            if leg == len(points)-1:
                status = 'completed'
                break

    trace = {key: np.asarray([r[key] for r in rows]) for key in rows[0]} if rows else {}
    trace.update(states=np.asarray(states), roll_native_deg=np.asarray(rolls))
    result = dict(day=day, scenario=scenario, arm=arm, status=status, error=error, elapsed_s=elapsed,
                  targets=len(points)-1, reached=len(events), waypoints=events, min_depth_m=minimum,
                  imu_seed=imu_seed(day,scenario), calibration=calibration)
    result.update(metrics(rows, trace, elapsed))
    return result, trace


def metrics(rows, trace, elapsed):
    def total(key):
        return sum(float(row[key]) for row in rows)

    def peak(key):
        return max((float(row[key]) for row in rows), default=0.)

    def p95(values):
        return float(np.percentile(values,95)) if len(values) else None

    latency = np.array([r['decision_ms'] for r in rows])
    combined = latency + np.array([r['update_ms'] for r in rows])
    roll = np.abs(trace['roll_native_deg'])
    active = sum(bool(r['tactical_active']) for r in rows)
    hints = sum(bool(r['tactical_hint']) for r in rows)
    return dict(
        decisions=len(rows), native_intervals=len(roll)-1, roll_peak_deg=float(roll.max()),
        roll_rms_deg=float(np.sqrt(total('roll_sq_deg2_s')/elapsed)) if elapsed else None,
        roll_above10_samples=int(np.sum(roll[1:] > 10.)), roll_above10_s=total('above10_s'),
        roll_excess10_deg_s=total('excess10_deg_s'), beta_l1_max=peak('beta_l1'),
        forecast_active=int(total('forecast_active')), forecast_reasons=Counter(r['forecast_reason'] for r in rows),
        tactical_hints=hints, tactical_interventions=active, tactical_vetoes=hints-active,
        tactical_reasons=Counter(r['tactical_reason'] for r in rows),
        updates=int(total('updated')), replay_updates=sum(int(r['updated'] and r['update_mode']=='replay') for r in rows),
        update_reasons=Counter(r['update_reason'] for r in rows), rollbacks=int(peak('rollbacks')),
        correction_norm_max=peak('correction_norm'), tack_switches=int(peak('tack_switches')),
        fallbacks=int(total('fallback')), decision_p95_ms=p95(latency), cycle_including_update_p95_ms=p95(combined),
        deadline_misses=int(np.sum(combined > sim.DT*1000.)))


def existing(directory, identity, protocol_sha):
    path = directory/'result.json'
    if not path.exists():
        return None
    row = json.loads(path.read_text())
    if ((row['day'],row['scenario'],row['arm']) != identity or row['protocol_sha256'] != protocol_sha
            or sha(directory/'trace.npz') != row['trace_sha256']):
        raise ValueError(f'Cannot resume a changed episode at {directory}')
    return row


@torch.inference_mode()
def run(root, out, identity, cap, protocol_sha, route_file=ROUTE):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    day, scenario, arm = identity
    directory = out/day/scenario/arm
    directory.mkdir(parents=True, exist_ok=True)
    route = sim.Route.load_gpx(SNAPSHOT / 'route_snapshot' / route_file)
    start = np.datetime64(day+'T00:00:00')
    world = sim.marine_replay_world(sim.archive_for_route(route_file), start_time=start,
                                    end_time=start+np.timedelta64(cap,'s'), route=route)
    try:
        row, trace = navigate(root, day, scenario, arm, cap, route, world)
    finally:
        world.close()
    temp = directory/'trace.tmp.npz'
    np.savez_compressed(temp, **trace)
    temp.replace(directory/'trace.npz')
    row.update(trace_sha256=sha(directory/'trace.npz'), protocol_sha256=protocol_sha)
    write_json(directory/'result.json', row)
    return row


def summarize(out, records):
    rows = [records[k] for k in sorted(records)]
    with (out/'episodes.tmp').open('w', newline='') as stream:
        writer = csv.DictWriter(stream, fieldnames=[k for k in rows[0] if k not in (
            'calibration','waypoints','forecast_reasons','tactical_reasons','update_reasons')], extrasaction='ignore')
        writer.writeheader()
        writer.writerows(rows)
    (out/'episodes.tmp').replace(out/'episodes.csv')
    totals = {}
    groups = {(d,s) for d,s,_ in records if all((d,s,a) in records for a in ARMS)}
    paired = sorted((d,s) for d,s in groups if all(records[d,s,a]['status']=='completed' for a in ARMS))
    first_change = []
    for day, scenario in sorted(groups):
        commands = {}
        for arm in ARMS:
            with np.load(out/day/scenario/arm/'trace.npz', allow_pickle=False) as trace:
                commands[arm] = trace['command_deg'] if 'command_deg' in trace else np.empty((0,2))
        for arm, ref in [('supervised','physical'),('jepa','physical'),
                         ('jepa_adaptive','jepa'),('jepa_tactical','jepa_adaptive')]:
            n = min(len(commands[arm]),len(commands[ref]))
            diffs = np.max(np.abs(commands[arm][:n]-commands[ref][:n]),axis=1)
            changed = np.flatnonzero(diffs > 1e-7)
            first = int(changed[0])*5 if len(changed) else None
            if first is not None and first < (100 if arm=='jepa_adaptive' else 75):
                raise ValueError(f'Command divergence before causal warm-up for {day} {scenario} {arm}')
            first_change.append(dict(day=day,scenario=scenario,arm=arm,reference=ref,
                                     first_command_change_s=first,common_steps=n))
    for arm in ARMS:
        all_rows = [r for r in rows if r['arm']==arm]
        common = [records[d,s,arm] for d,s in paired]
        totals[arm] = dict(
            episodes=len(all_rows), completed=sum(r['status']=='completed' for r in all_rows),
            reached=sum(r['reached'] for r in all_rows), targets=sum(r['targets'] for r in all_rows),
            all_arm_finishers_time_s=sum(r['elapsed_s'] for r in common) if common else None,
            all_arm_finishers_roll_above10_s=sum(r['roll_above10_s'] for r in common) if common else None,
            all_arm_finishers_roll_peak_deg=max((r['roll_peak_deg'] for r in common),default=None),
            updates=sum(r['updates'] for r in all_rows), rollbacks=sum(r['rollbacks'] for r in all_rows),
            interventions=sum(r['tactical_interventions'] for r in all_rows),
            vetoes=sum(r['tactical_vetoes'] for r in all_rows),
            beta_l1_max=max((r['beta_l1_max'] for r in all_rows),default=None))
    write_json(out/'summary.json', dict(episodes=len(rows),expected=45,closed_groups=len(groups),
                                    all_arm_finishers=paired,arms=totals,first_command_changes=first_change))


def launch(root, out, cap, workers, days, scenarios, route_file=ROUTE):
    frozen = protocol(root, cap, route_file)
    path = out/'protocol.json'
    if path.exists():
        if json.loads(path.read_text()) != json.loads(json.dumps(frozen)):
            raise ValueError('Pilot settings or files changed. Use a separate output directory.')
    else:
        write_json(path, frozen)
    protocol_sha = sha(path)
    records, pending = {}, []
    for day in DAYS:
        for scenario in SCENARIOS:
            for arm in ARMS:
                identity = day,scenario,arm
                row = existing(out/day/scenario/arm, identity, protocol_sha)
                if row is not None:
                    records[identity] = row
                elif day in days and scenario in scenarios:
                    pending.append(identity)
    if pending:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs = [pool.submit(run,root,out,i,cap,protocol_sha,route_file) for i in pending]
            for future in as_completed(jobs):
                row = future.result()
                identity = row['day'],row['scenario'],row['arm']
                records[identity] = row
                print(f"{len(records)}/45", *identity, row['status'], row['elapsed_s'], flush=True)
    if protocol(root,cap,route_file) != frozen:
        raise ValueError('Pilot files changed during execution')
    summarize(out, records)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, required=True)
    parser.add_argument('--workers', type=int, default=2)
    parser.add_argument('--cap-s', type=int, default=CAP)
    parser.add_argument('--days', nargs='+', choices=DAYS, default=DAYS)
    parser.add_argument('--scenarios', nargs='+', choices=SCENARIOS, default=SCENARIOS)
    parser.add_argument('--offshore',action='store_true',help='First hour of Offshore Final Star, never a full-route claim')
    args = parser.parse_args()
    if args.workers < 1 or args.cap_s % 5 or not 5 <= args.cap_s <= CAP:
        parser.error('Require at least one worker and a 5 s multiple between 5 and 3600')
    out = args.root / ('pilot' if args.cap_s==CAP else f'pilot-smoke-{args.cap_s}s')
    if args.offshore:
        out = out.with_name(out.name+'-offshore')
    out.mkdir(parents=True, exist_ok=True)
    with (out/'.pilot.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        launch(args.root, out, args.cap_s, args.workers, args.days, args.scenarios, OFFSHORE if args.offshore else ROUTE)


if __name__ == '__main__':
    main()
