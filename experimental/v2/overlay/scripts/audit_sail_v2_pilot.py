"""Audit a finished 45-episode v2 pilot without importing the simulator or model.

From the project root run python -m scripts.audit_sail_v2_pilot --pilot STUDY/pilot
or use STUDY/pilot-offshore. The first audit pins result and summary fingerprints.
Subsequent runs check those fingerprints before replacing audit.json.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import fcntl
import hashlib
from itertools import product
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np


DAYS = ('2026-11-26', '2026-12-01', '2026-12-06')
SCENARIOS = ('nominal', 'weather_minus', 'hydrodynamics')
ARMS = ('physical', 'supervised', 'jepa', 'jepa_adaptive', 'jepa_tactical')
SCOPE = {'current_route/small route.gpx': 'Short route with one-hour cap',
         'experiments/routes/offshore_final_spokes.gpx': 'First hour only'}
FROZEN = Path('runs/sail-jepa-final-20261210/missions/nominal')
ARCHIVE = Path('data/marine/all_routes_20261119_20261206/manifest.json')
SLOW_BOUND = np.linalg.norm([3/32, 3/32, *np.radians([3, 2]), .1, .1, .3, *np.radians([5, 4, 2])])


def require(condition, what):
    if not np.all(condition):
        raise ValueError(f'Pilot audit failed on {what}')


def close(x, y, what):
    require(np.shape(x) == np.shape(y) and np.allclose(x, y, atol=1e-8, rtol=1e-10), what)


def read(path):
    return json.loads(path.read_text())


def sha(path):
    with path.open('rb') as f:
        return hashlib.file_digest(f, 'sha256').hexdigest()


def protocol(pilot, p):
    expected = dict(days=list(DAYS), arms=list(ARMS), start_utc='00:00:00', control_s=5,
                    substep_s=.05, radius_m=40, depth_floor_m=2., trim=False, max_iter=20,
                    beta_l1_bound=.12, training_seed=42)
    require(all(p[k] == v for k, v in expected.items()), 'controller and clock settings')
    require(5 <= p['cap_s'] <= 3600 and not p['cap_s'] % 5 and p['smoke'] == (p['cap_s'] < 3600), 'cap')
    nominal = dict(quadratic_surge_multiplier=1., quadratic_sway_multiplier=1., roll_kp_multiplier=1.,
                   gm_multiplier=1., lift_coefficient_multiplier=1., flap_offset_deg=0., awa_bias_deg=0.,
                   stw_noise_limit_mps=0., sensor_delay_s=0., wind_intensity_multiplier=1., wind_direction_offset_deg=0.)
    require(p['scenarios'] == dict(nominal=nominal,
            weather_minus=dict(nominal, wind_intensity_multiplier=.8, wind_direction_offset_deg=-15.),
            hydrodynamics=dict(nominal, quadratic_surge_multiplier=1.2, quadratic_sway_multiplier=1.15)), 'perturbations')
    require(p['route'] in SCOPE and p['scope'] == SCOPE[p['route']], 'route scope')
    path = FROZEN / 'route_snapshot' / p['route']
    require(sha(path) == read(FROZEN/'protocol.json')['routes'][p['route']] == p['route_sha256'], 'GPX digest')
    require(p['source_sha256'] and all(sha(Path(k)) == v for k, v in p['source_sha256'].items()), 'source digests')
    require(sha(ARCHIVE) == p['archive_manifest_sha256'], 'weather archive manifest')
    require(sha(pilot.parent/'data'/'validation.npz') == p['validation_sha256'], 'validation digest')
    for variant in ('jepa', 'supervised'):
        folder = pilot.parent/'training'/f'{variant}_42'
        require(sha(folder/'best.pt') == p['checkpoint_sha256'][variant] ==
                read(folder/'fit.json')['trained_sha256'], variant + ' checkpoint')
    route = ET.parse(path).findall('.//{*}rte/{*}rtept')
    names = [e.findtext('{*}name') for e in route]
    ll = np.array([(float(e.attrib['lat']), float(e.attrib['lon'])) for e in route])
    points = (ll - ll[0]) * 111320. * [1., np.cos(np.radians(ll[0, 0]))]
    require(len(names) >= 2 and np.isfinite(points).all(), 'GPX coordinates')
    return points, names


def moments(roll):
    """Integrate signed, piecewise-linear heel exactly, grouped by decision."""
    a, b = roll[:-1], roll[1:]
    squared = (a*a + a*b + b*b) / 3.
    duration, excess = np.zeros_like(a), np.zeros_like(a)
    for sign in (-1., 1.):
        lo, hi = np.sort(np.stack((sign*a, sign*b)), axis=0) - 10.
        fraction = (lo > 0.).astype(float)
        np.divide(hi, hi-lo, out=fraction, where=(hi > 0.) & (lo <= 0.))
        duration += fraction
        excess += .5 * fraction * (np.maximum(lo, 0.) + np.maximum(hi, 0.))
    return np.stack([v.reshape(-1, 100).sum(1) * .05 for v in (squared, duration, excess)], axis=1)


def check_controller(z, r):
    t, arm = z['start_s'], r['arm']
    cmds = z['command_deg']
    prev = np.column_stack((np.r_[0., cmds[:-1, 0]], np.degrees(z['states'][:-1, 13])))
    require((abs(cmds) <= 15.+6e-6) & (abs(cmds-prev) <= np.array([7.5, 5.])+6e-6), 'actuator/slew')
    close(np.degrees(z['states'][1:, 13]), np.clip(cmds[:, 1], -15., 15.), 'realized flap')
    require((z['iterations'] >= 0) & (z['iterations'] <= 20), 'IPOPT budget')
    beta = z['coefficients']
    require(beta.shape == (len(t), 6), 'quadratic shape')
    norm = abs(beta).sum(1)
    close(norm, z['beta_l1'], 'coefficient norm')
    eig = beta[:, 3]+beta[:, 5]-np.hypot(beta[:, 3]-beta[:, 5], beta[:, 4])
    require((norm <= .12+1e-12) & (eig >= -1e-10), 'bounded PSD correction')
    active, hint, tactical = z['forecast_active'], z['tactical_hint'], z['tactical_active']
    require((active == (z['forecast_reason'] == 'active')) & (active == (norm > 0.)), 'correction gate')
    require(~active | ((t >= 75.) & (arm != 'physical')), 'learned cost warm-up')
    require((hint == (z['tactical_reason'] != 'no_hint')) &
            (tactical == (z['tactical_reason'] == 'safe_pair_preference')), 'tactical flags')
    require(~hint | ((t >= 75.) & (arm == 'jepa_tactical')), 'tactical warm-up')
    require(~tactical | (hint & (z['tactical_confidence'] >= .70)), 'tactical confidence')
    require((z['tactical_horizon_s'][~hint] == 0.) & (z['tactical_confidence'][~hint] == 0.), 'inactive hint')
    if arm == 'jepa_tactical':
        cal = {int(h): row['confidence'] for h, row in r['calibration'].items() if row['groups'] >= 10}
        if hint.any():
            h = max(cal, key=lambda x: (cal[x], -x))
            require(h in (300, 600, 900) and 0 <= cal[h] <= 1, 'calibration')
            require((z['tactical_horizon_s'][hint] == h) & (z['tactical_confidence'][hint] == cal[h]), 'hint selection')
    else:
        require(r['calibration'] is None, 'unexpected tactical calibration')
    adaptive = arm in ('jepa_adaptive', 'jepa_tactical')
    updates, reason, mode = z['updated'], z['update_reason'], z['update_mode']
    issued = np.where((t >= 20.) & adaptive, t-20., -1.)
    close(z['issued_s'], issued, 'adaptation FIFO issue times')
    require((updates == (reason == 'adapted')) & (~updates | ((t >= 95.) & adaptive)), 'adaptation timing')
    require((mode == '') | np.isin(mode, ['matched', 'replay']), 'adaptation mode')
    require(~updates | (mode != ''), 'adaptation source')
    require((reason == 'disabled') == (not adaptive), 'adaptation arm')
    for i in np.flatnonzero(mode != ''):
        require(t[i] >= 95. and adaptive, 'early replay')
        matched = np.max(abs(np.radians(cmds[i-4:i] - cmds[i-4]))) <= 1e-7
        require(matched == (mode[i] == 'matched'), 'applied sequence vs issue-time plan')
    norm = z['correction_norm']
    rollback = reason == 'rollback'
    close(z['rollbacks'], np.cumsum(rollback), 'rollback counter')
    require((norm >= 0.) & (norm <= SLOW_BOUND+1e-10), 'context bound')
    require(norm[rollback] == 0., 'rollback reset')
    delta = abs(np.diff(np.r_[0., norm]))
    require((delta <= 1e-12) | updates | rollback, 'context drift without an update')
    require(delta[updates] <= -2*np.expm1(-5./1200.)*SLOW_BOUND+1e-10, 'context innovation bound')


def episode(z, row, points, names, cap):
    n = len(z['start_s'])
    require(0 < n <= cap//5 and n == row['decisions'], 'decision count')
    require(all(len(v) == n for k,v in z.items() if k not in ('states','roll_native_deg')), 'array lengths')
    require(all(np.isfinite(v).all() for v in z.values() if v.dtype.kind in 'fiu'), 'finite traces')
    close(z['start_s'], 5.*np.arange(n), 'decision clock')
    close(z['end_s'], 5.*np.arange(1, n+1), 'execution clock')
    require(row['elapsed_s'] == 5*n and row['native_intervals'] == n*100, 'elapsed time')
    x, roll = z['states'], z['roll_native_deg']
    require(x.shape == (n+1, 14) and roll.shape == (n*100+1,), 'state dimensions')
    initial = np.zeros(14)
    initial[5] = np.arctan2(points[1,1], points[1,0]) % (2*np.pi)
    initial[6] = .4
    initial[12] = np.pi/2  # BoatState6DOF mean-water phase in the plant, masked in measurements below.
    close(x[0], initial, 'departure state')
    measured = x[:-1].copy()
    measured[:, [2,8,12]] = 0.
    close(z['measured'], measured, 'phase-blind measurements')
    close(roll[::100], np.degrees(x[:,3]), 'native heel endpoints')
    require((z['min_depth_m'] >= 2.) & (z['min_depth_m'] >= row['min_depth_m']-1e-8), 'depth floor')
    require(row['min_depth_m'] >= 2., 'initial depth')
    check_controller(z, row)
    events = []
    remaining = np.zeros(n)
    suffix = np.r_[np.linalg.norm(np.diff(points, axis=0), axis=1)[::-1].cumsum()[::-1], 0.]
    for i,pos in enumerate(x[1:,:2]):
        j = 1+len(events)
        require(j < len(points) and z['target_index'][i] == j, 'ordered targets')
        dist = float(np.linalg.norm(pos-points[j]))
        require(abs(dist-z['distance_m'][i]) < 1e-6, 'endpoint distance')
        remaining[i] = dist + suffix[j]
        if dist <= 40.:
            events.append((j, names[j], (i+1)*5, dist))
            remaining[i] = suffix[j]
    require(row['targets'] == len(points)-1 and len(events) == row['reached'] == len(row['waypoints']), 'waypoint counts')
    for (j, label, time, dist), event in zip(events, row['waypoints']):
        require((j, label, time) == (event['index'], event['name'], event['time_s'])
                and abs(dist-event['distance_m']) < 1e-6, 'GPX event')
    complete = len(events) == len(points)-1
    require((row['status'] == 'completed') == complete, 'completion')
    if not complete:
        require((row['status'] == 'route_time_cap' and n*5 == cap) or
                (row['status'] in ('controller_failure','guidance_failure','plant_failure','environment_unavailable')
                 and row['error'] and n*5 < cap), 'termination')
    values = moments(roll)
    for arr, col in zip(values.T, ('roll_sq_deg2_s', 'above10_s', 'excess10_deg_s')):
        close(z[col], arr, col)
    latency = z['decision_ms']+z['update_ms']
    require((z['decision_ms'] >= 0.) & (z['update_ms'] >= 0.), 'latency')
    metrics = dict(roll_peak_deg=abs(roll).max(), roll_rms_deg=np.sqrt(values[:,0].sum()/(5*n)),
                   roll_above10_samples=np.sum(abs(roll[1:])>10.),roll_above10_s=values[:,1].sum(),
                   roll_excess10_deg_s=values[:,2].sum(), beta_l1_max=z['beta_l1'].max(),
                   tactical_vetoes=z['tactical_hint'].sum()-z['tactical_active'].sum(),
                   replay_updates=np.sum(z['updated'] & (z['update_mode']=='replay')),
                   rollbacks=z['rollbacks'].max(), correction_norm_max=z['correction_norm'].max(),
                   tack_switches=z['tack_switches'].max(), fallbacks=z['fallback'].sum(),
                   decision_p95_ms=np.percentile(z['decision_ms'],95), cycle_including_update_p95_ms=np.percentile(latency,95),
                   deadline_misses=(latency > 5000.).sum())
    for key, col in [('forecast_active','forecast_active'),('tactical_hints','tactical_hint'),
                     ('tactical_interventions','tactical_active'),('updates','updated')]:
        metrics[key] = z[col].sum()
    for key, value in metrics.items():
        close(row[key], value, key)
    for key in ('forecast_reason','tactical_reason','update_reason'):
        require(row[key+'s'] == Counter(z[key]), key)
    return dict(result=row, moments=values, roll=roll, commands=z['command_deg'], remaining=remaining)


def pooled(traces, counts):
    seconds = sum(counts)*5
    totals = sum((x['moments'][:n].sum(0) for x,n in zip(traces,counts)), np.zeros(3))
    return dict(observed_s=seconds, roll_rms_deg=float(np.sqrt(totals[0]/seconds)),
                roll_peak_deg=float(max(abs(x['roll'][:100*n+1]).max() for x,n in zip(traces,counts))),
                roll_above10_s=float(totals[1]), roll_above10_pct=float(100*totals[1]/seconds),
                roll_excess10_deg_s=float(totals[2]))


def aggregate(records, summary):
    groups = list(product(DAYS,SCENARIOS))
    require(summary['episodes'] == summary['expected'] == len(records) and summary['closed_groups'] == len(groups), 'summary size')
    success = [g for g in groups if all(records[g+(a,)]['result']['status']=='completed' for a in ARMS)]
    require(sorted(map(tuple,summary['all_arm_finishers'])) == sorted(success), 'matched completions')
    counts = [min(len(records[g+(a,)]['commands']) for a in ARMS) for g in groups]
    changes = []
    pairs = []
    for g, n in zip(groups, counts):
        arms = {a: records[g+(a,)] for a in ARMS}
        pairs.append(dict(day=g[0], scenario=g[1], common_s=n*5, all_completed=g in success,
                          arms={a: dict(status=x['result']['status'], reached=x['result']['reached'],
                                        elapsed_s=x['result']['elapsed_s'], remaining_at_common_end_m=float(x['remaining'][n-1]),
                                        **pooled([x], [n])) for a,x in arms.items()}))
        for arm, ref, earliest in [('supervised','physical',75),('jepa','physical',75),
                                   ('jepa_adaptive','jepa',100),('jepa_tactical','jepa_adaptive',75)]:
            x,y = arms[arm]['commands'],arms[ref]['commands']
            m = min(len(x), len(y))
            changed = np.flatnonzero(np.max(abs(x[:m]-y[:m]),axis=1) > 1e-7)
            first = int(changed[0])*5 if len(changed) else None
            require(first is None or first >= earliest, 'premature command divergence')
            changes.append(dict(day=g[0],scenario=g[1],arm=arm,reference=ref,first_command_change_s=first,common_steps=m))
    order = lambda r: (r['day'],r['scenario'],r['arm'])
    require(sorted(summary['first_command_changes'],key=order) == sorted(changes,key=order), 'command divergence summary')
    by_arm = {}
    for a in ARMS:
        traces = [records[g+(a,)] for g in groups]
        rows = [x['result'] for x in traces]
        finish = [records[g+(a,)] for g in success]
        finished = pooled(finish, [len(x['commands']) for x in finish]) if finish else None
        total = dict(episodes=len(rows),completed=sum(r['status']=='completed' for r in rows),
                     reached=sum(r['reached'] for r in rows),targets=sum(r['targets'] for r in rows),
                     updates=sum(r['updates'] for r in rows), rollbacks=sum(r['rollbacks'] for r in rows),
                     interventions=sum(r['tactical_interventions'] for r in rows), vetoes=sum(r['tactical_vetoes'] for r in rows),
                     beta_l1_max=max(r['beta_l1_max'] for r in rows),
                     all_arm_finishers_time_s=finished['observed_s'] if finished else None,
                     all_arm_finishers_roll_above10_s=finished['roll_above10_s'] if finished else None,
                     all_arm_finishers_roll_peak_deg=finished['roll_peak_deg'] if finished else None)
        for key,value in total.items():
            stored = summary['arms'][a][key]
            if value is None:
                require(stored is None, key)
            else:
                close(stored, value, key)
        by_arm[a] = dict(**total, common_intervals=pooled(traces,counts), all_arm_finishers=finished,
                         status_counts=dict(Counter(r['status'] for r in rows)),
                         decisions=sum(r['decisions'] for r in rows),active=sum(r['forecast_active'] for r in rows),
                         fallbacks=sum(r['fallbacks'] for r in rows),min_depth_m=min(r['min_depth_m'] for r in rows),
                         replay_updates=sum(r['replay_updates'] for r in rows),deadline_misses=sum(r['deadline_misses'] for r in rows))
    return dict(episodes=len(records), closed_groups=len(groups), all_arm_finishers=len(success),
                arms=by_arm, paired_windows=pairs, first_command_changes=changes)


def audit(pilot):
    p = read(pilot/'protocol.json')
    points,names = protocol(pilot,p)
    identities = set(product(DAYS,SCENARIOS,ARMS))
    for file in ('result.json','trace.npz'):
        require({f.relative_to(pilot).parent.parts for f in pilot.glob('*/*/*/'+file)} == identities, file+' coverage')
    files = {f:sha(pilot/f) for f in ('protocol.json','episodes.csv','summary.json')}
    with (pilot/'episodes.csv').open(newline='') as stream:
        table = list(csv.DictReader(stream))
    key = lambda r: (r['day'],r['scenario'],r['arm'])
    require(len(table)==len(identities) and set(map(key,table))==identities, 'CSV coverage')
    records = {}
    for csvrow in table:
        identity = key(csvrow)
        d,s,a = identity
        directory = pilot.joinpath(*identity)
        try:
            row = read(directory/'result.json')
            for f in ('result.json','trace.npz'):
                files[str((directory/f).relative_to(pilot))] = sha(directory/f)
            require(key(row)==identity and files[str((directory/'trace.npz').relative_to(pilot))] == row['trace_sha256']
                    and files['protocol.json']==row['protocol_sha256'], 'identity or trace/protocol digest')
            require(all(v==('' if row[k] is None else str(row[k])) for k,v in csvrow.items()), 'CSV values')
            require(row['imu_seed']==p['imu_seeds'][d][s]==42+3*DAYS.index(d)+SCENARIOS.index(s), 'paired IMU seed')
            with np.load(directory/'trace.npz',allow_pickle=False) as archive:
                records[identity] = episode(dict(archive),row,points,names,p['cap_s'])
        except (KeyError,ValueError,TypeError,IndexError) as error:
            raise ValueError(f'{directory}: {error}') from error
    require(len({json.dumps(x['result']['calibration'],sort_keys=True) for i,x in records.items()
                 if i[-1]=='jepa_tactical'})==1, 'consistent validation calibration')
    out = pilot/'audit.json'
    if out.exists():
        require(read(out)['file_sha256']==files,'files changed since prior audit')
    report = dict(status='passed',route=p['route'],route_sha256=p['route_sha256'],scope=p['scope'],
                  cap_s=p['cap_s'],smoke=p['smoke'],**aggregate(records,read(pilot/'summary.json')),
                  file_sha256=files,verifier_sha256=sha(Path(__file__)),
                  notes=['Each common window ends at the earliest stop of the five arms within one date and scenario.',
                         'Heel is integrated as a signed piecewise-linear signal at 20 Hz. RMS is weighted by elapsed time.',
                         'Arrival uses ordered 5 s endpoints within 40 m. Time totals include only groups finished by all arms.',
                         'Trace digests are checked against result files. Their own digests are pinned at the first successful audit.',
                         'Depth checks use recorded 5 s interval minima. The log does not include 20 Hz positions or full context vectors.',
                         'Remaining distance is the straight-line distance to the next target plus the subsequent GPX legs.'])
    temp = out.with_suffix('.json.tmp')
    temp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    temp.replace(out)
    print(f"{report['episodes']} episodes verified, {report['all_arm_finishers']} complete five-arm groups. {out}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--pilot', required=True, type=Path)
    folder = parser.parse_args().pilot
    with (folder/'.pilot.lock').open('rb') as lock:
        fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
        audit(folder)
