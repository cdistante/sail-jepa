"""Reconcile the direct generation comparison against frozen issue-time inputs."""
import csv
import json
from pathlib import Path
from itertools import product
from argparse import ArgumentParser
import fcntl
import numpy as np
from scripts.compare_sail_generations import (OUT, SUITES, PAIRS, protocol, read, sha, verify,
                                               write_json, base)
from scripts.audit_sail_v2_pilot import episode, pooled, close, require
from scripts.audit_tack_pairs import check_pair
import xml.etree.ElementTree as ET


def points_for(suite,settings):
    path=base.SNAPSHOT/'route_snapshot'/settings['route']
    verify(sha(path)==read(Path(settings['parent'])/'protocol.json')['route_sha256'],'Route changed')
    ref=ET.parse(path).findall('.//{*}rte/{*}rtept')
    if suite=='leg':ref=ref[:2]
    ll=np.array([(float(p.attrib['lat']),float(p.attrib['lon'])) for p in ref])
    return (ll-ll[0])*111320.*[1.,np.cos(np.radians(ll[0,0]))],[p.findtext('{*}name') for p in ref]


def one(suite,settings):
    parent=Path(settings['parent'])
    audit=read(parent/'audit.json')
    old=read(parent/'protocol.json')
    sources=audit['files'] if suite=='leg' else audit['file_sha256']
    points,names=points_for(suite,settings)
    families={'v1':'v1','v2':'jepa_pair' if suite=='leg' else 'jepa_tactical',
              'supervised':'supervised_pair' if suite=='leg' else 'supervised','physical':'physical'}
    outcomes=[]
    checks={}
    pair={}
    for day,condition in product(settings['days'],settings['scenarios']):
        traces={}
        for family,arm in families.items():
            dest=OUT/suite if family=='v1' else parent
            folder=dest/day/condition/arm
            r=read(folder/'result.json')
            for doc in ('result.json','trace.npz'):
                f=folder/doc
                h=sha(f)
                if family=='v1':checks[str(f.relative_to(OUT))]=h
                else:verify(sources[str(f.relative_to(parent))]==h,'Sealed v2 record changed')
            specfile=(OUT if family=='v1' else parent)/'protocol.json'
            verify(r['protocol_sha256']==sha(specfile) and r['trace_sha256']==sha(folder/'trace.npz'),'Raw trace digest')
            verify((r['day'],r['scenario'],r['arm'])==(day,condition,arm) and
                    r['imu_seed']==old['imu_seeds'][day][condition],'Pair identity and sensor stream')
            with np.load(folder/'trace.npz',allow_pickle=False) as store:
                z=dict(store)
            if suite=='leg':
                check_pair(z,r,points[1],read(PAIRS/'fit/calibration.json'))
            flag='jepa_tactical' if suite=='leg' and arm.endswith('_pair') else arm
            rec=episode(z,dict(r,arm=flag),points,names,settings['cap'])
            rec.update(result=r,initial=z['states'][:16],minimum=float(z['distance_m'].min()),
                       remaining_m=float(z['distance_m'][-1]))
            traces[family]=rec
        for arm,item in traces.items():
            close(item['initial'],traces['v1']['initial'],'Matched initial history')
            close(item['commands'][:15],traces['v1']['commands'][:15],'Common 75 s warmup')
        joint=all(item['result']['status']=='completed' for item in traces.values())
        n=min(len(t['commands']) for t in traces.values())
        group={'suite':suite,'day':day,'scenario':condition,'joint':joint,'common_s':5*n}
        for arm,item in traces.items():
            y=item['result']
            fields={'status':y['status'],'reached':y['reached'],'targets':y['targets'],'elapsed_s':y['elapsed_s'],
                 'final_distance_m':item['remaining_m'],'final_target_index':min(y['reached']+1,y['targets']),
                 'common_progress_m':float(np.linalg.norm(np.diff(points,axis=0),axis=1).sum()-item['remaining'][n-1]),
                 'changes':y['tactical_interventions'],'tack_switches':y['tack_switches'],
                 'forecast_active':y['forecast_active'],'decisions':y['decisions'],
                 'deadline_misses':y['deadline_misses'],'min_depth_m':y['min_depth_m'],
                 'cycle_p95_ms':y['cycle_including_update_p95_ms'],**pooled([item],[n])}
            group.update({arm+'_'+k:v for k,v in fields.items()})
        group['v2_minus_v1_time_s']=group['v2_elapsed_s']-group['v1_elapsed_s'] if joint else None
        group['v2_minus_v1_progress_m']=group['v2_common_progress_m']-group['v1_common_progress_m']
        group['v2_minus_v1_rms_deg']=group['v2_roll_rms_deg']-group['v1_roll_rms_deg']
        outcomes.append(group)
        pair[day,condition]=traces
    counts=[r['common_s']//5 for r in outcomes]
    summary={}
    for arm in families:
        times=[r[arm+'_elapsed_s'] for r in outcomes if r['joint']]
        def total(k):return sum(r[arm+'_'+k] for r in outcomes)
        summary[arm]=dict(joint_arrivals=len(times),time_s=sum(times) if times else None,
            completed=sum(r[arm+'_status']=='completed' for r in outcomes),waypoints=total('reached'),
            targets=total('targets'),mean_progress_m=total('common_progress_m')/len(outcomes),
            deadline_misses=total('deadline_misses'),activity_pct=100*total('forecast_active')/total('decisions'),
            tactical=total('changes'),switches=total('tack_switches'),
            **pooled([g[arm] for g in pair.values()],counts))
    delays=np.array([r['v2_minus_v1_time_s'] for r in outcomes if r['joint']])
    reduced=[dict(omitted_day=r['day'],omitted_scenario=r['scenario'],
                  delta_s=float(delays.sum()-r['v2_minus_v1_time_s'])) for r in outcomes if r['joint']]
    stats=dict(faster=int(sum(delays<0)),tied=int(sum(delays==0)),slower=int(sum(delays>0)),
               time_delta_s=float(delays.sum()) if len(delays) else None,
               leave_one_out=reduced)
    return dict(models=summary,contrast=stats),outcomes,checks


def main(selected):
    design=protocol()
    require(design==read(OUT/'protocol.json'),'Source or configuration mismatch')
    totals,rows,checks={},[],{}
    for s,settings in design['suites'].items():
        if selected and s!=selected:continue
        totals[s],g,c=one(s,settings)
        rows+=g
        checks.update(c)
        print(s)
        for k,r in totals[s]['models'].items():
            print(k,r['waypoints'],r['time_s'],round(r['mean_progress_m'],1),
                  round(r['roll_rms_deg'],4),round(r['roll_above10_s'],2),round(r['activity_pct'],1))
        print('time differences',[r['v2_minus_v1_time_s'] for r in g])
    if selected:return
    require(len(checks)==54 and len(rows)==27,'Incomplete comparison')
    with (OUT/'paired.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    checks.update({n:sha(OUT/n) for n in ('paired.csv','protocol.json')})
    receipt=dict(verified=True,new_runs=27,linked_runs=81,summary=totals,source_sha256=sha(Path(__file__)),files=checks)
    if (OUT/'audit.json').exists():require(receipt==read(OUT/'audit.json'),'Prior audit differs')
    write_json(OUT/'audit.json',receipt)


if __name__=='__main__':
    p=ArgumentParser(description=__doc__)
    p.add_argument('--check-only',choices=list(SUITES))
    selected=p.parse_args().check_only
    if selected:main(selected)
    else:
        with (OUT/'.pilot.lock').open('rb') as lock:
            fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
            main(None)
