"""Verify every first-leg control interval and report paired outcomes."""
from __future__ import annotations
from collections import Counter
import argparse
import csv
import fcntl
import json
from itertools import product
from pathlib import Path
import xml.etree.ElementTree as ET

import numpy as np
from scripts.pilot_tack_pairs import DEFAULT, GPX, get_protocol, read, sha, write_json
from scripts.audit_sail_v2_pilot import episode, pooled, require, close

def point_data():
    raw=ET.parse(GPX).findall('.//{*}rte/{*}rtept')[:2]
    ll=np.array([(float(p.attrib['lat']),float(p.attrib['lon'])) for p in raw])
    points=(ll-ll[0])*111320.*[1.,np.cos(np.radians(ll[0,0]))]
    return points,[p.findtext('{*}name') for p in raw]


def check_pair(z, row, goal, calibration):
    """Independently recompute timing, course choice and the two-branch threshold."""
    times=z['start_s']
    periods=np.array([10800,3600,3600])
    epochs=((times[:,None]+9000)//periods)*periods-9000
    close(z['archived_times_s'],epochs,'Latest valid fields')
    require(epochs<=times[:,None],'No lookahead')
    arm=row['arm']
    paired=arm.endswith('_pair')
    scored=z['pair_scored']
    active=z['tactical_active']
    if paired:
        conf=calibration[arm.split('_')[0]]
        require(row['calibration']=={'600':conf},'Frozen calibration')
        require(z['tactical_hint']==((times>=75.) & (conf['groups']>=30)),'Tactical history')
        require(~scored|(z['tactical_hint'] & (conf['confidence']>=.7)),'Confidence gate')
    else:
        require(~z['tactical_hint'] & ~scored & ~active,'Unexpected intervention')
    require(~active|scored,'Forecast required')
    require(~np.isin(z['tactical_reason'],['prediction_failed','tactical_check_failed','invalid_trajectories']),
            'Tactical exception')
    require((z['pair_paths_m'][~scored]==0.).all() and (z['pair_headings'][~scored]==0.).all(),'Stale choices')
    require(np.diff(times[active])>=90.,'Active dwell')
    require(np.diff(np.r_[0,z['tack_switches']])[active]==1,'Tactical switch count')
    if not scored.any():
        return
    direction=goal/np.linalg.norm(goal)
    normal=np.array([-direction[1],direction[0]])
    pos=z['states'][:-1,:2]
    close(pos[scored]@normal,z['leg_cross_m'][scored],'Signed deviation')
    delta=goal-pos
    distance=np.linalg.norm(delta,axis=1)
    width=np.minimum(250.,np.maximum(45.,.3*distance))
    require((distance[scored]>=500.)&(abs(z['leg_cross_m'][scored])<width[scored]),'Existing corridor')
    paths=z['pair_paths_m']
    change=z['leg_cross_m'][:,None,None]+paths@normal
    penalty=.5*np.maximum(np.abs(change)-.8*width[:,None,None],0.).mean(axis=2)
    gains=distance[:,None]-np.linalg.norm(delta[:,None,:]-paths[:,:,-1,:],axis=2)
    difference=np.diff(gains-penalty,axis=1).ravel()
    valid=scored & np.isin(z['tactical_reason'],['safe_pair_preference','insufficient_improvement',
                    'unsafe_learned_path','unsafe_tactical_path'])
    close(difference[valid],z['pair_advantage_m'][valid],'Independent tactical cost')
    require((difference[active]*z['tactical_confidence'][active])>=24.-1e-8,'Minimum improvement')
    require(np.abs(change[active,1,0])<=width[active]+1e-8,'Dwell position')
    require(np.sum(paths[active,1,-1]*delta[active],axis=1)>0.,'Alternative is forward')
    h=z['pair_headings'][active,1]
    close(z['direction'][active],np.column_stack([np.cos(h),np.sin(h)]),'Accepted heading')


def compare(traces,groups,arms):
    series={a:[traces[d,s,a] for d,s in groups] for a in arms}
    counts=[min(len(series[a][i]['commands']) for a in arms) for i in range(len(groups))]
    finish=[i for i in range(len(groups)) if all(series[a][i]['result']['status']=='completed' for a in arms)]
    results={}
    for a in arms:
        subset=series[a]
        rows=[t['result'] for t in subset]
        results[a]=dict(completions=sum(r['reached'] for r in rows),
               paired_time_s=sum(rows[i]['elapsed_s'] for i in finish) if finish else None,
               terminal=dict(Counter(r['status'] for r in rows)),
               all_tack_switches=sum(r['tack_switches'] for r in rows),
               active_decisions=sum(r['forecast_active'] for r in rows),
               total_decisions=sum(r['decisions'] for r in rows),
               interventions=sum(r['tactical_interventions'] for r in rows),
               proposed=sum(t['scored'] for t in subset),
               min_depth_m=min(r['min_depth_m'] for r in rows),
               deadline_misses=sum(r['deadline_misses'] for r in rows),
               worst_cycle_p95_ms=max(r['cycle_including_update_p95_ms'] for r in rows),
               reasons=dict(sum((Counter(r['tactical_reasons']) for r in rows),Counter())),
               **pooled(subset,counts))
    return dict(joint_arrivals=len(finish),joint_cases=[groups[i] for i in finish],arms=results)


def audit(folder,out):
    config=read(out/'protocol.json')
    require(config==json.loads(json.dumps(get_protocol(folder,config['cap_s']))),'Protocol or code drift')
    require(config['start_utc']=='02:30:00','Clock')
    cal=read(folder/'fit'/'calibration.json')
    points,names=point_data()
    pairs=list(product(config['days'],config['scenarios']))
    if config['smoke']:pairs=pairs[:1]
    trials={}
    files={'protocol.json':sha(out/'protocol.json')}
    report=[]
    for d,s in pairs:
        for arm in config['arms']:
            key=(d,s,arm)
            path=out.joinpath(*key)
            row=read(path/'result.json')
            require((row['day'],row['scenario'],row['arm'])==key,'Identity')
            require(row['protocol_sha256']==files['protocol.json'],'Study link')
            require(row['imu_seed']==config['imu_seeds'][d][s],'Noise pairing')
            require(row['trace_sha256']==sha(path/'trace.npz'),'Trace digest')
            for f in ('trace.npz','result.json'):
                files[str((path/f).relative_to(out))]=sha(path/f)
            with np.load(path/'trace.npz',allow_pickle=False) as archive:
                z=dict(archive)
            check_pair(z,row,points[1],cal)
            # Classify by which input channels are live for the original
            # verifier. The family label is independently verified above.
            mode=('physical' if arm=='physical' else 'jepa_tactical' if arm.endswith('_pair') else 'jepa_adaptive')
            rec=episode(z,dict(row,arm=mode),points,names,config['cap_s'])
            rec.update(result=row,scored=int(z['pair_scored'].sum()),active=z['tactical_active'],
                       directions=z['direction'],states=z['states'])
            trials[key]=rec
            states=z['states']
            line={k:row[k] for k in ('day','scenario','arm','status','elapsed_s','reached','targets','roll_rms_deg',
                'roll_peak_deg','roll_above10_s','min_depth_m','tack_switches','tactical_interventions','updates',
                'forecast_active','decisions','cycle_including_update_p95_ms','deadline_misses')}
            line.update(final_distance_m=float(np.linalg.norm(states[-1,:2]-points[1])),scored=rec['scored'],
                        wind_maps=len(np.unique(z['archived_times_s'][:,0])),
                        current_maps=len(np.unique(z['archived_times_s'][:,1])),
                        wave_maps=len(np.unique(z['archived_times_s'][:,2])))
            report.append(line)
    outcomes=[]
    for d,s in pairs:
        for arm in config['arms']:
            a=trials[d,s,arm]
            ref=trials[d,s,'physical']
            close(a['commands'][:15],ref['commands'][:15],'75 second warmup')
        for family in ('jepa','supervised'):
            a,b=(trials[d,s,family+suffix] for suffix in ('','_pair'))
            n=min(len(a['commands']),len(b['commands']))
            indices=np.flatnonzero(b['active'])
            first=int(indices[0]) if len(indices) else n
            require(first<=n,'Diverged before first intervention')
            close(a['states'][:first+1],b['states'][:first+1],'Identical prefix before intervention')
            close(a['commands'][:first],b['commands'][:first],'Same commands before intervention')
            if not len(indices):
                require(len(a['commands'])==len(b['commands']),'Unexplained paired length difference')
            av,bv=a['result'],b['result']
            complete=bool(av['reached'] and bv['reached'])
            outcomes.append(dict(day=d,scenario=s,family=family,matched_s=n*5,
                  both_arrived=complete,first_intervention_s=first*5 if len(indices) else None,
                  interventions=len(indices),scored=b['scored'],
                  time_delta_s=bv['elapsed_s']-av['elapsed_s'] if complete else None,
                  switches_delta=bv['tack_switches']-av['tack_switches'],
                  roll_rms_delta_deg=pooled([b],[n])['roll_rms_deg']-pooled([a],[n])['roll_rms_deg'],
                  progress_delta_at_common_end_m=float(np.linalg.norm(a['states'][n,:2]-points[1])-
                                                       np.linalg.norm(b['states'][n,:2]-points[1]))))
    for filename,rows in [('episodes.csv',report),('pairs.csv',outcomes)]:
        with (out/filename).open('w',newline='') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0].keys())
            writer.writeheader()
            writer.writerows(rows)
        files[filename]=sha(out/filename)
    summary=dict(status='passed',episodes=len(trials),smoke=config['smoke'],target=names[1],
        distance_m=float(np.linalg.norm(points[1])),all_arms=compare(trials,pairs,config['arms']),
        within_family={f:compare(trials,pairs,[f,f+'_pair']) for f in ('supervised','jepa')},
        contrasts=outcomes,verifier_sha256=sha(Path(__file__)),files=files)
    old=out/'audit.json'
    if old.exists():require(read(old)['files']==files,'Existing audit differs')
    write_json(old,summary)
    print(summary['status'],len(trials),'episodes',summary['all_arms']['joint_arrivals'],'joint arrivals')
    for a,r in summary['all_arms']['arms'].items():
        print(a,r['terminal'],r['paired_time_s'],r['roll_rms_deg'],r['interventions'],r['proposed'])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--root',type=Path,default=DEFAULT)
    p.add_argument('--smoke',type=int,default=0)
    args=p.parse_args()
    out=args.root/('navigation' if not args.smoke else f'smoke-{args.smoke}s')
    with (out/'.pilot.lock').open('rb') as lock:
        fcntl.flock(lock,fcntl.LOCK_SH|fcntl.LOCK_NB)
        audit(args.root,out)
