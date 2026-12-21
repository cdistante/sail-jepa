"""First-leg paired tack test. Parallel workers do not modify the original experiment."""
from __future__ import annotations

import argparse
from collections import deque
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from itertools import product
from pathlib import Path
from time import perf_counter
from unittest.mock import patch
import fcntl
import json

from scripts import pilot_sail_v2 as base, sail_peer_extended_replay as extended
from scripts.pilot_sail_v2 import (sim, sha, write_json, check_command, metrics, IMUBuffer, native_moments,
                                  route_features, RECOVERY)
from scripts.sail_v2_data import causal_packet, latest_valid_observation, latest_epoch, measured_vector
from scripts.train_sail_v2 import load_model, verify
from world import sail_v2_nmpc as runtime
from world.sail_v2_scaled import scaled_correction
import numpy as np
import torch

DEFAULT = Path('runs/sail-v2-20261219/tack-pairs')
ROUTE = base.OFFSHORE
GPX = base.SNAPSHOT/'route_snapshot'/ROUTE


def read(path):
    return json.loads(path.read_text())


def imu_seed(day, scenario):
    return 5042 + 3*int(day[-2:]) + base.SCENARIOS.index(scenario)


def get_protocol(folder, cap):
    from scripts.fit_tack_pairs import check_seal
    study = folder.parent/'study'
    check_seal(folder, study)
    design = read(folder/'design.json')
    config = base.protocol(study, cap, ROUTE)
    config.update(days=design['dates'], arms=design['arms'], start_utc=design['time_utc'],
                  scope=design['scope'], smoke=cap!=design['cap_s'], normalized_gain='shared',
                  design_sha256=sha(folder/'design.json'),
                  calibration=design['confidence'], selection=design['selection'],
                  archive=extended.archive_for_route(ROUTE),
                  archive_manifest_sha256=sha(extended.ARCHIVE/'manifest.json'),
                  imu_seeds={d:{s:imu_seed(d,s) for s in design['scenarios']} for d in design['dates']})
    verify(list(config['scenarios'])==design['scenarios'] and design['seed']==42 and
           design['horizon_s']==600 and design['cap_s']==21600, 'Different design')
    files = [Path('scripts/pilot_tack_pairs.py'),Path('scripts/sail_peer_extended_replay.py'),
             Path('world/paired_tack_model.py'),Path('world/paired_tack_guidance.py'),
             Path('world/sail_v2_scaled.py'),Path('world/polar_guidance.py'),
             Path('scripts/fit_tack_pairs.py'),Path('scripts/prepare_tack_pairs.py')]
    config['source_sha256'].update({str(p):sha(p) for p in files})
    config['fit_sha256']={f:sha(folder/'fit'/f) for f in ('fit.json','calibration.json','jepa.pt','supervised.pt')}
    return config


def new_controller(folder, arm):
    from world.paired_tack_model import load_head
    family = arm.split('_')[0]
    active = family!='physical'
    model = load_model(base.checkpoint(folder.parent/'study',family)) if active else None
    controller = runtime.V2NMPC(model, adapt=active)
    verify(controller.kernel.max_iter==20, 'Solver iteration budget')
    head = calibration = None
    if arm.endswith('_pair'):
        check = read(folder/'fit'/'calibration.json')[family]
        calibration = {'600':check}
        if check['groups']>=30:
            head = load_head(folder/'fit'/(family+'.pt'))
    return controller, calibration, head


def make_hint(controller, head, calibration, env, x, elapsed, log):
    from world.paired_tack_guidance import PairedHint
    inputs=controller._inputs
    if head is None or inputs is None:
        return None
    # Capture public issue-time inputs only. The heading pair is determined
    # later by the shared guide, independently of any learned scores.
    z=controller.model.encode(inputs.obs,inputs.imu).detach().cpu().numpy()[0].copy()
    wind=np.array([env.wind.v,env.wind.u])
    current=np.array([env.current.v,env.current.u])
    bearing=float(np.radians(env.wind.direction))
    yaw=float(x[5])

    def predict(headings):
        paths=head.predict(z,np.asarray(headings),bearing,wind,current,yaw)
        if np.shape(paths)!=(2,3,2) or not np.isfinite(paths).all():
            raise ValueError('Invalid tactical displacement')
        log.update(scored=True,headings=np.array(headings),paths=paths.copy())
        return paths
    return PairedHint(predict,float(calibration['600']['confidence']),float(elapsed))


def navigate(root, day, scenario, arm, cap, route, world):
    from world.paired_tack_guidance import PairedTackGuidance
    start=np.datetime64(day+'T'+read(root/'design.json')['time_utc'])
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
    guide = PairedTackGuidance()
    guidance_model = sim.ExactShootingNMPC(sim.REFERENCE/'compiled')
    controller, calibration, head = new_controller(root, arm)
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
        controller.prepare(packet, imu.window(elapsed), route_features(x[:2], points[leg], target), elapsed)
        logged = dict(scored=False,headings=np.zeros(2),paths=np.zeros((2,3,2)))
        hint = make_hint(controller,head,calibration,forecast,x,elapsed,logged)
        fields = [world.weather.field,world.currents._field,world.waves._field]
        field_times = np.array([int((latest_epoch(f,now)-start)/np.timedelta64(1,'s')) for f in fields])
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
            archived_times_s=field_times, pair_scored=logged['scored'], pair_headings=logged['headings'],
            pair_paths_m=logged['paths'],leg_cross_m=float(info.get('signed_cross_track_m',0.)),
            pair_advantage_m=float(info.get('tactical_advantage_m') or 0.),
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


@torch.inference_mode()
def run(root, out, identity, cap, signature):
    torch.set_num_threads(1)
    torch.manual_seed(42)
    day, scenario, arm = identity
    directory=out.joinpath(*identity)
    directory.mkdir(parents=True,exist_ok=True)
    full=sim.Route.load_gpx(GPX)
    route=replace(full,waypoints=full.waypoints[:2])
    start=np.datetime64(day+'T'+read(root/'design.json')['time_utc'])
    world=extended.marine_replay_world(extended.archive_for_route(ROUTE),
               start_time=np.datetime64(day+'T00:00:00'), end_time=start+np.timedelta64(cap,'s'), route=full)
    try:
        # Worker-local, common to every learned arm.
        with patch.object(runtime,'bounded_correction',scaled_correction):
            row,trace=navigate(root,day,scenario,arm,cap,route,world)
    finally:
        world.close()
    if not row['decisions']:
        raise ValueError(row)
    temp=directory/'trace.tmp.npz'
    np.savez_compressed(temp,**trace)
    temp.replace(directory/'trace.npz')
    row.update(trace_sha256=sha(directory/'trace.npz'),protocol_sha256=signature)
    write_json(directory/'result.json',row)
    return row


def launch(folder, workers, smoke):
    from scripts.prepare_sail_v2_future import archive_checks
    archive_checks()
    cfg=read(folder/'design.json')
    cap=smoke or cfg['cap_s']
    out=folder/('navigation' if not smoke else f'smoke-{cap}s')
    out.mkdir(exist_ok=True)
    with (out/'.pilot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        spec=get_protocol(folder,cap)
        receipt=out/'protocol.json'
        if receipt.exists():
            verify(read(receipt)==json.loads(json.dumps(spec)), 'Protocol mismatch')
        else:
            write_json(receipt,spec)
        signature=sha(receipt)
        keys=list(product(spec['days'],cfg['scenarios'],spec['arms']))
        if smoke:
            keys=keys[:len(spec['arms'])]
        pending=[k for k in keys if base.existing(out.joinpath(*k),k,signature) is None]
        count=len(keys)-len(pending)
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[pool.submit(run,folder,out,k,cap,signature) for k in pending]
            for f in as_completed(jobs):
                r=f.result()
                count+=1
                print(f"{count}/{len(keys)}",r['day'],r['scenario'],r['arm'],r['status'],r['elapsed_s'],
                      'advice',r['tactical_interventions'],r['error'] or '',flush=True)
        verify(spec==get_protocol(folder,cap), 'Source changed during navigation')
        archive_checks()


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--workers',type=int,default=2)
    p.add_argument('--smoke',type=int,default=0)
    a=p.parse_args()
    if a.smoke and (not 100<=a.smoke<=3600 or a.smoke%5):
        p.error('Smoke duration must be from 100 to 3600 s in 5 s intervals')
    launch(a.root,a.workers,a.smoke)
