"""Reconstruct common control states and branch a calibrated six-DOF simulator.

Run as OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 .venv-6dof-cuda/bin/python -m scripts.collect_sail_ranking
from the project root. Only observations/controls from the calibrated archive
are used when selecting the states. No score, predicted preference or realized
outcome enters that selection. The resulting torch archive is local trusted
research data and retains the original ObservationBatch objects.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from contextlib import AbstractContextManager
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import re
import time

import numpy as np
import torch

from scripts.benchmark_jepa_dynamics import START, trace_depths
from scripts.benchmark_sail_jepa_nmpc import DT, REFERENCE
from scripts.prepare_jepa_weather import boat_from_vector
from scripts.probe_sail_jepa_grid_first import _chart
from scripts.train_greybox_demo import demo_plant_parameters
from world.adajepa_wind_replay import marine_replay_world
from world.boat import BoatAction
from world.casadi_6dof import forcing_vector, state_vector
from world.coverage_guidance import MarineCoverageBoundary
from world.jepa_dynamics_control import DissipativeNMPC
from world.plant_mismatch import SCENARIOS, build_truth_plant, plant_forcing
from world.sail_jepa_data import SailJEPAObservationBuilder
from world.sail_jepa_nmpc_final import FinalForecastCostConfig, make_final_kernel
from world.sail_jepa_nmpc_revised import forecast_fit_grid, quadratic_basis

OUT = Path('runs/sail-peer-20261215/cases')
SOURCE = Path('runs/sail-jepa-final-20261210/verification.json')
VARIANTS = ('nominal', 'weather_minus', 'hydrodynamics')
MAX_CAP = {'all-routes-20261206':1489215, 'taranto-smoc-20261206':205905}
SLEW = np.deg2rad([7.5, 5.])
MAXIMUM = np.deg2rad([15., 15.])
THRESHOLD = np.deg2rad(10.)
HISTORY = 16
STAGES = 4


def digest(path):
    with open(path, 'rb') as src:
        return hashlib.file_digest(src, 'sha256').hexdigest()


def eq3(states, command, previous, anchor, direction):
    """Physical loss with the original local course fixed for all four stages."""
    offsets = states[1:, :2] - anchor
    cross = direction[0]*offsets[:, 1] - direction[1]*offsets[:, 0]
    headings = states[1:, 5]
    wrong_course = 1. - np.cos(headings)*direction[0] - np.sin(headings)*direction[1]
    excess = np.maximum(0., np.abs(states[1:, 3]) - THRESHOLD)/THRESHOLD
    progress = np.diff(states[:, :2], axis=0) @ direction
    return float(.03*np.sum((command/MAXIMUM)**2) + .08*np.sum(((command-previous)/SLEW)**2)
                 + np.sum((cross/20.)**2 + 2.*wrong_course -.5*progress + 2.*excess**2))


def stamp(seconds):
    return START + np.timedelta64(round(seconds*1000), 'ms')


class Replay(AbstractContextManager):
    """Cache per-process forcing and chart resources and evaluate arbitrary commands."""
    def __init__(self):
        self.worlds = {}
        self.plants = {}
        self.chart = self.coverage = self._key = None

    def world(self, c):
        archive = c['archive']
        if archive not in self.worlds:
            self.worlds[archive] = marine_replay_world(archive, start_time=START, end_time=stamp(MAX_CAP[archive]))
        return self.worlds[archive]

    def _chart_pair(self, c):
        key = c['archive'], tuple(c['origin'])
        if key != self._key:
            w = self.world(c)
            self.chart = _chart(w, c['origin'])
            self.coverage = MarineCoverageBoundary(w, c['origin'])
            self._key = key
        return self.chart, self.coverage

    def path_safe(self, c):
        chart, coverage = self._chart_pair(c)
        ctx = c['context']
        constrained = ctx['coverage_recovery'] or ctx['coverage_clearance_m'] < 500.
        return lambda positions: chart.path_safe(positions) and (
            not constrained or bool(coverage.query(positions)[0].min() >= 0.))

    def evaluate(self, c, command, *, stages=STAGES):
        """Hold an action in radians. Refresh weather at each branch position every 5 s."""
        command = np.asarray(command, dtype=float)
        variant = SCENARIOS[c['variant']]
        world, origin = self.world(c), c['origin']
        if c['variant'] not in self.plants:
            self.plants[c['variant']] = build_truth_plant(demo_plant_parameters(), variant)
        plant = self.plants[c['variant']]
        boat = boat_from_vector(c['state'], origin)
        action = BoatAction(*np.rad2deg(command))
        path = [c['state']]
        minimum, roll, pitch = float('inf'), abs(boat.heel), abs(boat.pitch)
        unsafe, reason = False, None
        for k in range(stages):
            env = plant_forcing(world.observe(boat, stamp(c['elapsed_s'] + k*DT)), variant)
            steps = plant.step_trace(boat, action, env, DT)
            assert len(steps) == 100
            depths = trace_depths(world.bathymetry, steps)
            if not np.isfinite(depths).all():
                raise ValueError('Missing bathymetry in counterfactual')
            minimum = min(minimum, float(depths.min()))
            roll = max(roll, max(abs(step.heel) for step in steps))
            pitch = max(pitch, max(abs(step.pitch) for step in steps))
            boat = steps[-1]
            path.append(state_vector(boat, origin))
            if minimum < 2. or max(roll,pitch) > 60.:
                reason = 'depth' if minimum < 2. else 'attitude'
                unsafe = True
                break
        path = np.asarray(path)
        if not np.isfinite(path).all():
            raise ValueError('Nonfinite plant state')
        return dict(realized_cost=eq3(path, command, c['previous'], c['anchor'], c['direction']) if not unsafe else np.nan,
                    progress_m=float((path[-1, :2]-path[0, :2]) @ c['direction']) if not unsafe else np.nan,
                    peak_roll_deg=roll, peak_pitch_deg=pitch, minimum_depth_m=minimum,
                    unsafe=unsafe, reason=reason, states=path)

    def close(self):
        for world in self.worlds.values():
            world.close()
        self.worlds.clear()
        self.chart = self.coverage = self._key = None

    def __exit__(self, *exc):
        self.close()


class WindowedTrace:
    """Index compact archived trace records, decoding only selected windows."""
    def __init__(self, entry):
        self.source = Path(entry['trace'])
        assert digest(self.source) == entry['trace_sha256'], self.source
        with gzip.open(self.source, 'rb') as f:
            raw = f.read()
        begin = raw.index(b'"trace":[') + len(b'"trace":[')
        end = raw.index(b'],"diagnostics":[', begin)
        self.raw = raw
        self.starts = [m.start() for m in re.compile(rb'\{"time_s":').finditer(raw, begin, end)]
        self.starts.append(end+1)
        self.count = entry['summary']['decisions']
        assert len(self.starts) == self.count + 2
        assert self[0]['time_s'] == 0.
        assert self[self.count]['time_s'] == entry['summary']['elapsed_s']

    def __getitem__(self, i):
        if not 0 <= i <= self.count:
            raise IndexError(i)
        return json.loads(self.raw[self.starts[i]:self.starts[i+1]-1])


def choose_grid(c, path_safe, physical, kernel, cfg):
    """Apply the published Final gates through the rank check, before either network."""
    flags = c['context']
    depth, coast = flags['depth_m'], flags['coastal_clearance_m']
    adaptive = bool(depth < cfg.shallow_depth_m or coast < cfg.coast_activation_clearance_m or flags['coastal_recovery'])
    args = tuple(c[k] for k in ('state','forcing','anchor','direction','previous'))
    reference = None
    if adaptive:
        try:
            choice = physical.choose(*args)
        except RuntimeError as err:
            if str(err) != 'No finite feasible grid command':
                raise
            choice = None
        if choice is None or not path_safe(choice[1][:2].T):
            try:
                choice = kernel.choose(*args, path_safe=path_safe)
            except RuntimeError as err:
                if str(err) == 'No finite feasible grid command':
                    return 'no physical reference'
                raise
        reference = choice[0]
    for span in ((.5, .25) if adaptive else (1.,)):
        grid = forecast_fit_grid(kernel, c['previous'], cfg, reference=reference, shallow=adaptive, span_fraction=span)
        params, _, _ = kernel.pack_parameters(*args, command_bounds=(grid.lower, grid.upper) if adaptive else None)
        paths, costs, valid, rejected = kernel.screen_commands(grid.commands, params, path_safe)
        if valid.sum() < 6 or np.linalg.matrix_rank(quadratic_basis(grid.coordinates[valid])) < 6:
            continue
        c.update(commands=grid.commands, coordinates=grid.coordinates, lower=grid.lower, upper=grid.upper,
                 valid=valid, physical_cost=costs, grid_rejections=rejected, predicted_paths=paths,
                 adaptive=adaptive, span_fraction=span)
        computed = [eq3(p.T,u,c['previous'],c['anchor'],c['direction']) for p,u in zip(paths[valid],grid.commands[valid])]
        c['cost_reconstruction_error'] = float(np.max(np.abs(computed-costs[valid])))
        np.testing.assert_allclose(computed,costs[valid],atol=1.e-9,rtol=0.)
        return None
    return 'insufficient rank'


def sample(entry, trace, index, replay, physical, kernel, cfg, builder):
    row = trace[index]
    g = row['guidance']
    margin = float(g.get('coverage_model_margin_m', g.get('coverage_margin_m', np.inf)))
    if g.get('coverage_recovery') or (g.get('coverage_model_recovery') and margin < cfg.coverage_restore_clearance_m):
        return None, 'coverage'
    state = np.asarray(row['state'])
    assert row['state'] == row['observed_state']
    heading = np.radians(g['desired_heading_deg'])
    d = np.array([np.cos(heading), np.sin(heading)])
    info = entry['summary']
    origin = np.asarray(entry['initial']['origin'] if 'origin' in entry['initial'] else entry['resolved_origin'])
    c = dict(route=entry['route'], index=index, variant=entry['variant'], elapsed_s=row['time_s'], origin=origin,
             leg=row['leg'], archive=info['archive'], state=state, anchor=state[:2].copy(),
             direction=d/np.linalg.norm(d), previous=np.array([np.radians(trace[index-1]['command_deg'][0]), state[13]]))
    world = replay.world(c)
    chart, _ = replay._chart_pair(c)
    variant = SCENARIOS[c['variant']]
    assert not variant.sensors_enabled and c['elapsed_s']==DT*index
    builder.reset()
    first = index-HISTORY+1
    prev = BoatAction(*trace[first-1]['command_deg']) if first else None
    for pos in range(first,index+1):
        history = trace[pos]
        boat = boat_from_vector(np.asarray(history['state']),origin)
        observed = world.observe(boat, stamp(history['time_s']))
        truth = plant_forcing(observed,variant)
        np.testing.assert_allclose([truth.wind.speed,observed.wind.speed,truth.wave.height,truth.current.u,truth.current.v],
            [history['wind']['speed'], history['forecast_wind']['speed'], history['wave']['height'],
             history['current']['u'],history['current']['v']],atol=1.e-8,rtol=0.)
        packet = builder.observe(boat,truth,prev)
        prev = BoatAction(*history['command_deg'])
    if not bool(packet.weather_available[0]) or not bool(packet.bathymetry_available[0]):
        return None, 'missing map'
    c.update(observation=packet,forcing=forcing_vector(observed,physical.parameters,origin[0]),
             context=dict(depth_m=float(observed.seabed.depth),coverage_clearance_m=margin,
                         coastal_clearance_m=float(g.get('coastal_clearance_m',chart.coast(state[:2])[0])),
                         **{k:bool(g.get(k)) for k in ['coastal_recovery','coverage_recovery','coverage_model_recovery','clearance_recovery']}))
    reason = choose_grid(c, replay.path_safe(c), physical, kernel, cfg)
    if reason:
        return None, reason
    logged = replay.evaluate(c,np.radians(row['command_deg']),stages=1)
    expected = trace[index+1]['state']
    np.testing.assert_allclose(logged['states'][-1],expected,atol=1.e-7,rtol=0.)
    c['one_step_error'] = float(np.max(np.abs(logged['states'][-1]-expected)))
    c['logged_command'] = np.radians(row['command_deg'])
    c['logged_next_state'] = np.asarray(expected)
    c.update(unsafe=np.zeros(9,dtype=bool),actual_paths=np.full((9,14,5),np.nan))
    keys = ('realized_cost','progress_m','peak_roll_deg','peak_pitch_deg','minimum_depth_m')
    for key in keys:
        c[key]=np.full(9,np.nan)
    for i in np.flatnonzero(c['valid']):
        result=replay.evaluate(c,c['commands'][i])
        c['unsafe'][i]=result['unsafe']
        c['actual_paths'][i,:,:len(result['states'])]=result['states'].T
        for key in keys:
            c[key][i]=result[key]
    return c, None


@lru_cache(maxsize=1)
def resources():
    torch.set_num_threads(1)
    return Replay(), DissipativeNMPC(REFERENCE/'compiled'), make_final_kernel(), FinalForecastCostConfig()


def collect(job):
    entry,n,folder=job
    replay,physical,kernel,cfg=resources()
    started=time.perf_counter()
    trace=WindowedTrace(entry)
    # The frozen route determines the exact origin for the plant and chart.
    from world.scenario import Route
    path=Path(entry['folder'])/'route_snapshot'/entry['route']
    assert digest(path)==entry['summary']['route_sha256']
    route=Route.load_gpx(path)
    entry['resolved_origin']=[route.departure.latitude,route.departure.longitude]
    builder=SailJEPAObservationBuilder(replay.world({'archive':entry['summary']['archive']}))
    assert builder.history_steps==HISTORY
    cuts=np.linspace(HISTORY-1,trace.count-STAGES+1,n+1,dtype=int)
    rows=[]
    skipped=Counter()
    for stratum,(start,stop) in enumerate(zip(cuts,cuts[1:])):
        center=(int(start)+int(stop)-1)//2
        for idx in sorted(range(start,stop),key=lambda i: abs(i-center)):
            c,reason=sample(entry,trace,idx,replay,physical,kernel,cfg,builder)
            if c is None:
                skipped[reason]+=1
                continue
            c.update(stratum=stratum,stratum_midpoint_index=center)
            rows.append(c)
            break
    assert len(rows)>0
    destination=folder/(entry['variant']+'_'+Path(entry['route']).stem+'.pt')
    torch.save(rows,destination)
    report=dict(route=entry['route'],variant=entry['variant'],trace=str(trace.source),
                sha256=entry['trace_sha256'],sample_indices=[r['index'] for r in rows],skipped=dict(skipped),
                decisions=trace.count,states=len(rows),eligible_commands=sum(int(c['valid'].sum()) for c in rows),
                unsafe=sum(int(c['unsafe'].sum()) for c in rows),file=str(destination),
                max_one_step_error=max(c['one_step_error'] for c in rows),
                max_cost_reconstruction_error=max(c['cost_reconstruction_error'] for c in rows))
    print(report['variant'],report['route'],len(rows),report['eligible_commands'],skipped,round(time.perf_counter()-started,2),flush=True)
    return report


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot',action='store_true')
    parser.add_argument('--workers',type=int,default=3)
    parser.add_argument('--strata',type=int,default=8)
    args=parser.parse_args()
    audit=json.loads(SOURCE.read_text())
    assert audit['complete'] and not audit['audit_errors']
    folder=OUT/('pilot_parts' if args.pilot else 'parts')
    folder.mkdir(exist_ok=True,parents=True)
    entries=[r for v in VARIANTS for r in audit['variants'][v]['rows'] if r['arm']=='calibrated_nmpc']
    assert len(entries)==51
    if args.pilot:
        entries=[r for r in entries if r['route']=='current_route/costiera.gpx' and r['variant']=='weather_minus']
    jobs=[(entry,args.strata,folder) for entry in entries]
    if args.workers==1 or args.pilot:
        manifests=list(map(collect,jobs))
    else:
        with ProcessPoolExecutor(max_workers=args.workers) as pool:
            manifests=list(pool.map(collect,jobs))
    records=[row for report in manifests for row in torch.load(report['file'],map_location='cpu',weights_only=False)]
    name='pilot' if args.pilot else 'cases'
    manifest=dict(source=str(SOURCE),source_sha256=digest(SOURCE),script_sha256=digest(__file__),
                  n_strata=args.strata,interval_seconds=DT,stages=STAGES,source_arm='calibrated_nmpc',
                  selection='Lower midpoint in each elapsed cycle stratum after 75 s, with 20 s available, nearest eligible alternative in stratum, lower index breaks ties, physical gates only',
                  simulations='Each valid command held four stages, local course fixed, common archive UTC sampled at branch location every five seconds, native 0.05 s steps. Unsafe if depth less than 2 m or absolute roll/pitch exceeds 60 degrees at native steps.',
                  records=len(records),eligible_commands=sum(r['eligible_commands'] for r in manifests),
                  unsafe=sum(r['unsafe'] for r in manifests),manifests=manifests)
    torch.save(records,OUT/(name+'.pt'))
    manifest['snapshot_sha256']=digest(OUT/(name+'.pt'))
    (OUT/(name+'.json')).write_text(json.dumps(manifest,indent=2)+'\n')
    print(name,len(records),manifest['eligible_commands'],manifest['unsafe'],flush=True)


if __name__=='__main__':
    main()
