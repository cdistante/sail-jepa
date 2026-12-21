"""Generate the test-only December 7–18 extension for frozen SAIL-JEPA v2.

Run from the project root using python -m scripts.prepare_sail_v2_future.
The original data, models and gates are read only. No predictive metrics are
computed. All outputs live under STUDY/future, never under STUDY/data.
"""
from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch

from scripts import prepare_sail_v2 as data
from scripts import sail_peer_extended_replay as extended


DEFAULT = Path('runs/sail-v2-20261219/study')
SEED = 671919
ROUTE = 'offshore_final_spokes'
GPX = 'experiments/routes/offshore_final_spokes.gpx'
ARCHIVE = 'all-routes-20261218'
START, END = '2026-12-07T00:00:00', '2026-12-18T23:00:00'
DAYS = list(map(str, np.arange('2026-12-07', '2026-12-19', dtype='datetime64[D]')))


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read(path):
    return json.loads(path.read_text())


def write(path, obj):
    with path.open('x') as out:
        out.write(json.dumps(obj, indent=2, allow_nan=False)+'\n')


def cases():
    # Keep the original test design: independent spin-ups, staggered daytime
    # issue times, and a rotating scenario/horizon assignment across dates.
    for d,day in enumerate(DAYS):
        for j in range(30):
            tick = 4*3600 + j*1800
            horizon = 300*(1+(j+d)%3)
            seed = int(np.random.SeedSequence([SEED,2,d,j]).generate_state(1)[0])
            yield 'test',ROUTE,day,tick,j,d,horizon,seed


def archive_checks():
    meta = read(extended.ARCHIVE/'manifest.json')
    require(meta['archive_name']==ARCHIVE and extended.archive_for_route(GPX)==ARCHIVE, 'Wrong marine archive')
    for key in ('waves','currents'):
        files = list((extended.ARCHIVE/key).glob('*.nc'))
        require(len(files)==1 and data.digest(files[0])==meta[key]['output_sha256'], key+' file changed')
    for name,digest in meta['wind_files_sha256'].items():
        require(data.digest(extended.ARCHIVE/'weather'/name)==digest, 'Wind field changed: '+name)
    return dict(archive=ARCHIVE, start_utc=START, end_utc=END, wind_digests_checked=len(meta['wind_files_sha256']),
                marine_digests_checked=['waves','currents'], archive_created_utc=meta['created_utc'],
                valid_time_caveat='Only field validity timestamps are enforced. Historical issue and reception '
                'times are unavailable for marine products. This is a retrospective chronological test '
                'containing archived analyses and forecasts, not evidence of operational data availability.')


def verify_epochs(record):
    now = np.datetime64(record['now'],'s')
    day = np.datetime64(record['day'],'D')
    require(day<=now-np.timedelta64(75,'s') and now+np.timedelta64(record['tactical_horizon_s'],'s')<day+1,
            'Spin-up or target spills across UTC days')
    for offset in range(0,76,5):
        t = now-np.timedelta64(offset,'s')
        fields = data.BUILDER.wind, data.BUILDER.current, data.BUILDER.waves
        valid = np.array([data.latest_epoch(f,t) for f in fields])
        expected = np.array([t.astype('datetime64[3h]'), t.astype('datetime64[h]'), t.astype('datetime64[h]')])
        require(np.array_equal(valid,expected) and day<=valid.min()<=valid.max()<=t, 'Noncausal archive time')
        if offset==0:
            require(np.array_equal(valid,np.array(record['forcing_valid_utc'],dtype='datetime64[ns]')), 'Epoch log mismatch')


def generate(study, workers):
    folder, out = study/'data', study/'future'
    require(not out.exists() or not any(out.iterdir()), 'Refusing to overwrite an existing future test')
    plan, old = read(folder/'plan.json'), read(folder/'manifest.json')
    require(data.digest(folder/'plan.json')==old['plan_sha256'], 'Parent plan changed')
    require(all(data.digest(k)==v for k,v in plan['signatures'].items()), 'Parent generator signature changed')
    prior = [row for part in old['splits'].values() for row in part['records']]
    require(len(prior)==1560 and max(r['day'] for r in prior)<DAYS[0] and
            max(d for days in plan['dates'].values() for d in days)<DAYS[0], 'Prior study overlaps this interval')
    ids, seeds, states = ({r[k] for r in prior} for k in ('group_id','seed','state_sha256'))
    ranking = data.HIST/'cases.pt'
    require(data.digest(ranking)==plan['historical_rank_fingerprint'], 'Historical ranking archive changed')
    previous = torch.load(ranking, map_location='cpu', weights_only=False)
    require(len(previous)==408, 'Unexpected ranking archive')
    states.update(hashlib.sha256(np.asarray(c['state'],dtype=float).tobytes()).hexdigest() for c in previous)
    gpx = data.FROZEN/'route_snapshot'/GPX
    require(plan['routes']['test']==[ROUTE] and data.digest(gpx)==plan['source'][ROUTE]['sha256']
            ==read(data.FROZEN/'protocol.json')['routes'][GPX], 'Frozen test GPX changed')
    route = data.Route.load_gpx(gpx)
    coords = np.array([(p.latitude,p.longitude) for p in route.waypoints])
    data.ROUTES = {ROUTE:(coords[0],(coords-coords[0])*[data.M,data.M*np.cos(np.deg2rad(coords[0,0]))])}
    jobs = list(cases())
    require(len(set(j[-1] for j in jobs))==360 and not seeds.intersection(j[-1] for j in jobs), 'Seed collision')
    require(data.digest(folder/'test.npz')==old['splits']['test']['sha256'], 'Parent format source changed')
    extra = [Path(__file__),Path(extended.__file__),Path('world/adajepa_wind_replay.py'),extended.ARCHIVE/'manifest.json']
    design = {k:plan[k] for k in ('model_inputs','imu','low_rate','nominal','forcing','valid_scope','masks')}
    design.update(seed=SEED, groups={'test':360}, dates={'test':DAYS}, routes={'test':[ROUTE]},
                  source={ROUTE:plan['source'][ROUTE]}, held_per_day=30, variant_groups_per_day=10,
                  parent_manifest_sha256=data.digest(folder/'manifest.json'), parent_plan_sha256=old['plan_sha256'],
                  signatures={**plan['signatures'], **{str(p):data.digest(p) for p in extra}},
                  protocol='Test only. No training, model selection, normalization updates or controller tuning. '
                  'Same held GPX and scenarios as before, with twelve strictly later UTC dates.',
                  environment=archive_checks(), variants=list(data.NAMES), horizon_s=[300,600,900])
    data.WORLD = extended.marine_replay_world(ARCHIVE, start_time=START, end_time=END, route=route)
    try:
        data.BUILDER = data.SailJEPAObservationBuilder(data.WORLD)
        out.mkdir(exist_ok=True)
        write(out/'plan.json',design)
        samples, records = [], []
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
            for task,(arrays,r) in zip(jobs,pool.map(data.run_task,jobs),strict=True):
                _,name,day,tick,j,d,horizon,seed = task
                gid = f'test_{name}_{day}_{tick:05d}_{seed}'
                require(r['group_id']==gid and r['day']==day and r['seed']==seed and r['route']==ROUTE and
                        r['variant']==data.NAMES[(j+2*d)%3] and r['tactical_horizon_s']==horizon, 'Assignment mismatch')
                require(gid not in ids and seed not in seeds and r['state_sha256'] not in states, 'Repeated state, ID or seed')
                ids.add(gid)
                seeds.add(seed)
                states.add(r['state_sha256'])
                verify_epochs(r)
                samples.append(arrays)
                records.append(r)
                if len(records)%30==0:
                    print(day,len(records),'/ 360 issue states checked',flush=True)
    finally:
        data.WORLD.close()
    batch = {key:np.stack([item[key] for item in samples]) for key in samples[0]}
    with np.load(folder/'test.npz',allow_pickle=False) as raw:
        require(set(raw.files)==set(batch), 'Unexpected output fields')
        for k,v in batch.items():
            ref = raw[k]
            require(v.shape==(360,*ref.shape[1:]) and v.dtype==ref.dtype, 'Incompatible tensor '+k)
    require(np.array_equal(batch['group_id'],[r['group_id'] for r in records]), 'Metadata alignment')
    counts = {day:dict(Counter(batch['variant'][batch['day']==day])) for day in DAYS}
    require(all(row==dict.fromkeys(data.NAMES,10) for row in counts.values()), 'Scenario counts by day')
    require(all(np.count_nonzero((batch['variant']==name)&(batch['tactical_horizon_s']==h))==40
                for name in data.NAMES for h in (300,600,900)), 'Scenario and horizon imbalance')
    for key in ('telemetry','future_telemetry','tactical_future_telemetry'):
        require(np.all(batch[key][...,[2,9,15]]==0.), 'Unmasked vertical channels')
    path = out/'test.npz'
    with path.open('xb') as f:
        np.savez_compressed(f,**batch)
    part = dict(sha256=data.digest(path), shape={k:list(v.shape) for k,v in batch.items()}, groups=len(records),
                branches=9*len(records), tactical_valid=int(batch['tactical_valid'].sum()),
                variant_counts=dict(Counter(batch['variant'])), by_day=counts,
                rejected_groups=sum(len(r['rejected']) for r in records), historical_state_collisions=0, records=records)
    write(out/'manifest.json',dict(plan_sha256=data.digest(out/'plan.json'),splits={'test':part},
          integrity=dict(prior_study_groups=len(prior), previous_ranking_cases=len(previous),
                         prior_last_day=max(r['day'] for r in prior), first_day=DAYS[0], last_day=DAYS[-1],
                         duplicate_seeds=0, duplicate_ids=0, duplicate_state_hashes=0,
                         product_time_checks=3*16*len(records), future_valid_epochs=0, matching_shapes_and_dtypes=True)))
    print('Verified',len(batch),'fields,',part['branches'],'branches,',part['rejected_groups'],'rejected attempts.',path)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study',type=Path,default=DEFAULT)
    parser.add_argument('--workers',type=int,choices=(1,2),default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    generate(args.study,args.workers)
