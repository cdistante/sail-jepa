"""Strict opt-in replays from t=0 of only the original archive-censored missions."""
import csv, json
from pathlib import Path
from unittest.mock import patch
import numpy as np
from scripts import sail_peer_all17 as base
from scripts import sail_peer_extended_replay as env
from scripts.sail_peer_all17 import read,require,sha,write_once,folder,write_json
from scripts.audit_sail_peer_rerun import check_repeat

OLD=base.ROOT
ROOT=Path('runs/sail-peer-extended-20261218')
def make_plan():
    orig=read(OLD/'plan.json')
    archive=env.ARCHIVE
    receipt=read(archive/'manifest.json')
    audit=read(archive/'route_audit.json')
    require(audit['manifest_sha256']==sha(archive/'manifest.json') and audit['end_utc']==env.END and
            audit['hourly_wind_wave_current_triplets']==673920 and audit['frozen_files_checked']==151,'Missing archive verification')
    require({k:v['sha256'] for k,v in orig['routes'].items()}==receipt['route_files_sha256'],'Route inventory')
    for rel,h in receipt['wind_files_sha256'].items():require(sha(archive/'weather'/rel)==h,rel)
    for k in ['waves','currents','currents_taranto_smoc']:
        require(sha(archive/k/('wave.nc' if k=='waves' else 'current.nc'))==receipt[k]['output_sha256'],k)
    for path,h in {**orig['source_hashes'],**orig['verified_legacy_inputs']}.items():
        require(sha(path)==h,path)
    for desc in orig['models'].values():require(sha(desc['path'])==desc['sha256'],desc['path'])
    for c in orig['cases']:
        available=int((np.datetime64(env.END)-np.datetime64(c['day']))/np.timedelta64(1,'s'))
        c['cap_s']=min(c['original_cap_s'],available)
        c['archive_limited']=c['cap_s']<c['original_cap_s']
    orig['archive_end_utc']=env.END
    orig['extension']=dict(parent=str(OLD),parent_plan_sha256=sha(OLD/'plan.json'),
        archive=str(archive),manifest_sha256=sha(archive/'manifest.json'),route_audit_sha256=sha(archive/'route_audit.json'),
        replay_source_sha256=sha(env.__file__),runner_sha256=sha(__file__),
        rule='Rerun from t=0 only after a verified parent archive_censored stop. Keep every other outcome, including failed controls and route timeouts. Enforce exact trace-prefix identity.')
    ROOT.mkdir(parents=True,exist_ok=True)
    write_once(ROOT/'plan.json',orig)
    return orig

def key(c,a):return (c['day'],c['variant'],c['route'],a)
def eligible(plan):
    cases={(c['day'],c['variant'],c['route']):c for c in plan['cases']}
    with (OLD/'coverage.csv').open() as f:
        rows=list(csv.DictReader(f))
    require(len(rows)==plan['expected'],'Incomplete parent inventory')
    out={}
    for r in rows:
        if r['status']!='verified' or r['terminal']!='archive_censored':continue
        c=cases[(r['day'],r['variant'],r['route'])];a=r['arm']
        require(c['cohort']=='held_dates' and a in c['arms'] and c['cap_s']>float(r['elapsed_s']),'Ineligible extension')
        out[key(c,a)]=(c,a)
    return out

def execute(c,a,stop=None):
    oldpath=folder(c,a,OLD)
    prior=read(oldpath/'result.json')
    plan=read(ROOT/'plan.json')
    require(prior['terminal']=='archive_censored' and prior['archive_limited'] and prior['test_arm']==a and
        prior['plan_sha256']==plan['extension']['parent_plan_sha256'] and
        prior['start_utc']==c['day']+'T00:00:00' and prior['variant']==c['variant'] and prior['route']==c['route']
        and prior['elapsed_s']==prior['route_time_cap_s']<c['cap_s'] and prior['compact_sha256']==sha(oldpath/'compact.npz'),'Wrong parent')
    require(sha(__file__)==plan['extension']['runner_sha256'] and sha(env.__file__)==plan['extension']['replay_source_sha256']
            and sha(env.ARCHIVE/'manifest.json')==plan['extension']['manifest_sha256'],'New inputs changed')
    with patch.object(base,'ROOT',ROOT),patch.multiple(base.sim,ENVIRONMENT_END=np.datetime64(env.END),
             archive_for_route=env.archive_for_route,marine_replay_world=env.marine_replay_world):
        result=base.run_one(c,a,root=ROOT,stop=stop)
    path=folder(c,a,ROOT)
    if stop is not None:
        require(result.get('checkpointed') and result['elapsed_s']==stop*5,'Could not save initial prefix')
        ck=base.LocalCheckpoints.load(next(path.glob('*.checkpoint.pt')))
        obs=ck['trace']
        with np.load(oldpath/'compact.npz',allow_pickle=False) as ref:
            np.testing.assert_array_equal(np.array([x['state'] for x in obs]),ref['states'][:stop])
            np.testing.assert_array_equal(np.array([x['command_deg'] for x in obs]),ref['commands_deg'][:stop])
            np.testing.assert_array_equal(np.array([x['native_moments'] for x in obs]),ref['native_roll_integrals'][:stop])
        return dict(case=list(key(c,a)),identical_steps=stop,elapsed_s=result['elapsed_s'])
    check=check_repeat(oldpath,path)
    write_json(path/'prefix_audit.json',check)
    return check
