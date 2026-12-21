"""Reconstruct native peak roll for the 63 frozen Small Route missions.

Run at the simulation project root with the archived weather and bathymetry.
Only the recorded rudder and flap commands drive the original Fossen plant.
Every 5 s state and realized forcing field is checked against the sealed trace.
"""
from __future__ import annotations

from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scripts.sail_peer_roll_intervals import native_moments
from scripts.benchmark_jepa_dynamics import trace_depths
from scripts.sail_peer_closedloop import ROOT, ARMS, CONDS, DAYS, ROUTE
from scripts.train_greybox_demo import demo_plant_parameters
from world.adajepa_wind_replay import marine_replay_world
from world.boat import BoatAction
from world.casadi_6dof import state_vector
from world.fossen_6dof import BoatState6DOF
from world.plant_mismatch import SCENARIOS, build_truth_plant, plant_forcing

SOURCE = ROOT / 'closedloop'
OUT = Path('runs/sail-peer-all17-20261215/reuse_native')
DT = 5
NATIVE_COUNT = 100
ATOL = 1e-10


def digest(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def require(flag, message):
    if not flag:
        raise ValueError(message)


def reconstruct(entry, world):
    day, variant, arm = entry['start_utc'][:10], entry['variant'], entry['test_arm']
    key = Path(day)/variant/arm
    folder = SOURCE/key
    source = folder/'small route_sail_jepa.json.gz'
    trace_sha = digest(source)
    require(trace_sha == entry['trace_sha256'], f'Trace digest mismatch for {key}')
    require(digest(folder/'protocol.json') == entry['protocol_sha256'], f'Protocol mismatch for {key}')
    require(digest(folder/'route_snapshot'/ROUTE) == entry['route_sha256'], f'Route mismatch for {key}')
    with gzip.open(source, 'rt') as stream:
        packet = json.load(stream)
    summary = packet['summary']
    require(all(v == entry[k] for k, v in summary.items()), f'Summary mismatch for {key}')
    require(summary['route'] == ROUTE and summary['terminal'] == 'completed' and
            summary['reached_waypoints'] == summary['target_waypoints'] == 2, f'Scope drift for {key}')
    t0 = np.datetime64(entry['start_utc'])
    rows = packet['trace']
    count = len(rows)-1
    require(count == summary['decisions'] and count*DT == summary['elapsed_s'], f'Length mismatch for {key}')
    origin = tuple(packet['origin'])
    initial_leg = np.subtract(packet['points'][1],packet['points'][0])
    heading = float(np.degrees(np.arctan2(initial_leg[1],initial_leg[0])) % 360.)
    boat = BoatState6DOF(*origin, heading, 0.4, surge_speed=0.4)
    mismatch = SCENARIOS[variant]
    plant = build_truth_plant(demo_plant_parameters(), mismatch)
    peaks = np.empty(count, dtype=np.float64)
    moments = np.empty((count,3))
    max_state_error = 0.
    for i, row in enumerate(rows):
        stamp = t0 + np.timedelta64(DT*i, 's')
        require(row['time_s'] == i*DT and np.datetime64(row['forcing_utc']) == stamp, f'Time mismatch {key} {i}')
        # Propagate from the exact initial condition without resetting at logged nodes.
        state_error = float(np.max(np.abs(state_vector(boat, origin) - row['state'])))
        require(state_error <= ATOL, f'State mismatch {key} {i} {state_error}')
        max_state_error = max(max_state_error, state_error)
        forecast = world.observe(boat, stamp)
        actual = plant_forcing(forecast, mismatch)
        for label in ('wind','wave','current'):
            require(row[label] == asdict(getattr(actual, label)) and
                    row['forecast_'+label] == asdict(getattr(forecast, label)), f'Forcing mismatch {key} {i} {label}')
        if i == count:
            break
        sub = plant.step_trace(boat, BoatAction(*row['command_deg']), actual, DT)
        require(len(sub) == NATIVE_COUNT, f'Substep count mismatch {key} {i}')
        require(float(trace_depths(world.bathymetry, sub).min()) == row['minimum_substep_depth_m'],
                f'Depth mismatch {key} {i}')
        moments[i] = native_moments(boat.heel, sub)
        peaks[i] = max(abs(s.heel) for s in sub)
        boat = sub[-1]
    require(np.isfinite(peaks).all() and np.all(peaks >=
            np.abs(np.degrees([r['state'][3] for r in rows[1:]])) - ATOL), f'Peak mismatch {key}')
    outfile = OUT/key/'native.npy'
    outfile.parent.mkdir(parents=True,exist_ok=True)
    if outfile.exists():
        np.testing.assert_array_equal(np.load(outfile, allow_pickle=False),peaks)
    else:
        temp = outfile.with_suffix('.tmp')
        with temp.open('wb') as f:
            np.save(f, peaks, allow_pickle=False)
        temp.replace(outfile)
    moment_path=outfile.with_name("moments.npy")
    np.save(moment_path,moments,allow_pickle=False)
    return dict(day=day, variant=variant, arm=arm, route=ROUTE, trace=str(source),
                integrals=str(moment_path),integrals_sha256=digest(moment_path),
                trace_sha256=trace_sha, native=str(outfile), native_sha256=digest(outfile),
                intervals=count, native_substeps=count*NATIVE_COUNT, checked_states=count+1,
                max_state_abs_error=max_state_error, peak_native_roll_deg=float(peaks.max()),
                peak_sampled_roll_deg=entry['peak_sampled_roll_deg'])


def main():
    source_manifest = SOURCE/'verified.json'
    entries = json.loads(source_manifest.read_text())
    indexed = {(s['start_utc'][:10],s['variant'],s['test_arm']):s for s in entries}
    require(len(entries)==len(indexed)==63, 'Expected exactly 63 unique runs')
    records = []
    for day in DAYS:
        start = np.datetime64(day+'T00:00:00')
        archive = indexed[day,CONDS[0],ARMS[0]]['archive']
        world = marine_replay_world(archive, start_time=start, end_time=start+np.timedelta64(3600,'s'))
        try:
            for variant in CONDS:
                for arm in ARMS:
                    entry = indexed[day,variant,arm]
                    require(entry['archive']==archive, 'Archive mismatch')
                    rec = reconstruct(entry, world)
                    records.append(rec)
                    print(len(records), day, variant, arm, rec['intervals'], rec['peak_native_roll_deg'],
                          rec['max_state_abs_error'], flush=True)
        finally:
            world.close()
    manifest = dict(integrals='Per cycle: integral of heel squared (deg² s), time above 10 degrees absolute heel (s), excess (deg s), linear interpolation between 0.05 s states.',definition='Nonnegative maximum absolute heel in degrees among the 100 Fossen integration endpoints in each (t, t+5 s] interval. First entry covers 0.05 through 5.00 s. No initial sample.',
                    control_period_s=DT, integration_step_s=DT/NATIVE_COUNT, trace_manifest_sha256=digest(source_manifest),
                    script_sha256=digest(Path(__file__)), episodes=len(records), tolerance=ATOL,
                    intervals=sum(r['intervals'] for r in records), checked_states=sum(r['checked_states'] for r in records),
                    native_substeps=sum(r['native_substeps'] for r in records),
                    max_state_abs_error=max(r['max_state_abs_error'] for r in records), records=records)
    dest = OUT/'verified.json'
    temp = dest.with_suffix('.tmp')
    temp.write_text(json.dumps(manifest, indent=2, allow_nan=False)+'\n')
    temp.replace(dest)
    print({k:v for k,v in manifest.items() if k != 'records'}, flush=True)


if __name__ == '__main__':
    main()
