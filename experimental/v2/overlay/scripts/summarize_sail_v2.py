"""Combine independently checked navigation logs without mixing unequal exposures."""
from argparse import ArgumentParser
from collections import Counter
import csv
from itertools import product
import json
from pathlib import Path
import numpy as np
from scripts.audit_sail_v2_pilot import (ARMS, DAYS, SCENARIOS, read, require, sha,
                                         protocol, moments, close)


def write_json(path, obj):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(obj,indent=2,allow_nan=False)+'\n')
    tmp.replace(path)


def navigation(root, offshore):
    cases = list(product(DAYS,SCENARIOS))
    variants = ['pilot','scaled']
    by_case, records, protocols = {}, {}, {}
    for variant in variants:
        directory=root/(variant+('-offshore' if offshore else ''))
        verified=read(directory/'audit.json')
        require(verified['status']=='passed' and verified['episodes']==45 and not verified['smoke'],'audit seal')
        require(all(sha(directory/k)==v for k,v in verified['file_sha256'].items()),'trace receipt')
        p=read(directory/'protocol.json')
        points, names=protocol(directory,p)
        protocols[variant]=p
        total_distance=float(np.linalg.norm(np.diff(points,axis=0),axis=-1).sum())
        for day, scenario in cases:
            for arm in ARMS:
                folder = directory/day/scenario/arm
                r=read(folder/'result.json')
                with np.load(folder/'trace.npz',allow_pickle=False) as z:
                    rows={k:z[k] for k in ('command_deg','states','roll_native_deg','decision_ms','update_ms','forecast_active','tactical_active')}
                rows['moments']=moments(rows['roll_native_deg'])
                rows['result']=r
                records[variant,day,scenario,arm]=rows
    for key in protocols['pilot']:
        if key!='source_sha256':
            require(protocols['pilot'][key]==protocols['scaled'][key], 'changed pilot setting '+key)
    for k,v in protocols['pilot']['source_sha256'].items():
        require(protocols['scaled']['source_sha256'][k]==v,'source drift '+k)
    windows=[]
    for day,scenario in cases:
        for k in ('states','command_deg','roll_native_deg'):
            require(np.array_equal(records['pilot',day,scenario,'physical'][k],
                                   records['scaled',day,scenario,'physical'][k]), 'physical mismatch '+k)
        group=[records[v,day,scenario,a] for v,a in product(variants,ARMS)]
        n=min(len(r['command_deg']) for r in group)
        done=all(r['result']['status']=='completed' for r in group)
        cell={}
        for v,a in product(variants,ARMS):
            r=records[v,day,scenario,a]
            hit=sum(1 for e in r['result']['waypoints'] if e['time_s']<=5*n)
            remaining=(float(np.linalg.norm(points[hit+1]-r['states'][n,:2])) +
                       float(np.linalg.norm(np.diff(points[hit+1:],axis=0),axis=1).sum())
                       if hit+1<len(points) else 0.)
            common=r['moments'][:n].sum(0)
            cell[v+'_'+a]=dict(
                elapsed_s=r['result']['elapsed_s'],status=r['result']['status'],reached=r['result']['reached'],
                progress_m=total_distance-remaining,roll_sq=float(common[0]),above10_s=float(common[1]),
                peak_deg=float(abs(r['roll_native_deg'][:100*n+1]).max()),
                interventions=int(r['tactical_active'].sum()))
        windows.append(dict(day=day,scenario=scenario,steps=n,joint=done,measures=cell))
    aggregates={}
    for v,a in product(variants,ARMS):
        logs=[records[v,d,s,a] for d,s in cases]
        rows=[r['result'] for r in logs]
        token=v+'_'+a
        measures=[w['measures'][token] for w in windows]
        duration=sum(w['steps']*5 for w in windows)
        steps=sum(r['decisions'] for r in rows)
        def count(k):return sum(r[k] for r in rows)
        def histogram(k):return dict(sum((Counter(r[k]) for r in rows),Counter()))
        actions=[r['command_deg'] for r in logs]
        elapsed=sum(w['measures'][token]['elapsed_s'] for w in windows if w['joint'])
        tactical_veto=histogram('tactical_reasons')
        veto={k:v for k,v in tactical_veto.items() if k not in ('no_hint','safe_pair_preference')}
        if a!='physical':
            base={'jepa_tactical':'jepa_adaptive','jepa_adaptive':'jepa'}.get(a,'physical')
            changed=0
            for (day,scen),controls,r in zip(cases,actions,logs):
                ref=records[v,day,scen,base]['command_deg']
                m=min(len(controls),len(ref))
                different=np.flatnonzero(abs(controls[:m]-ref[:m]).max(-1)>1.e-7)
                changed+=int(bool(len(different)))
                if a=='jepa_tactical' and not r['tactical_active'].any():
                    require(np.array_equal(controls,ref),'divergence without tactical action')
        else:
            changed=0
        aggregates[token]=dict(completed=sum(r['status']=='completed' for r in rows),
            waypoints=count('reached'),targets=count('targets'),decisions=steps,active=count('forecast_active'),
            active_pct=100*count('forecast_active')/steps,paired_finished_s=elapsed if any(w['joint'] for w in windows) else None,
            common_seconds=duration,roll_rms_deg=float(np.sqrt(sum(x['roll_sq'] for x in measures)/duration)),
            roll_peak_deg=max(x['peak_deg'] for x in measures),above10_s=sum(x['above10_s'] for x in measures),
            mean_progress_m=float(np.mean([x['progress_m'] for x in measures])),updates=count('updates'),
            replay_updates=count('replay_updates'),matched_updates=count('updates')-count('replay_updates'),
            rollbacks=count('rollbacks'),tactical_interventions=count('tactical_interventions'),tactical_vetoes=veto,
            forecast_reasons=histogram('forecast_reasons'),fallbacks=count('fallbacks'),deadline_misses=count('deadline_misses'),
            min_depth_m=min(r['min_depth_m'] for r in rows),different_command_traces=changed,
            cycle_p95_ms=float(np.percentile(np.concatenate([r['decision_ms']+r['update_ms'] for r in logs]),95)),
            max_beta=max(r['beta_l1_max'] for r in rows))
    return dict(route=protocols['pilot']['route'],scope=protocols['pilot']['scope'],
                same_physical_trace_pairs=len(cases),matched_groups=sum(w['joint'] for w in windows),
                total_gpx_m=total_distance,arms=aggregates,cases=windows)


def prepare(root):
    metrics=read(root/'evaluation'/'metrics.json')
    forward=read(root/'forward'/'evaluation'/'metrics.json')
    require(metrics['metadata']['test']==forward['metadata']['test'],'forward test identity')
    for candidate in (root,root/'forward'):
        m=read(candidate/'evaluation'/'metrics.json')
        require(m['metadata']['fit_sha256']==sha(candidate/'training'/'fit_verified.json'),'fit receipt')
        for k,v in m['metadata']['source_sha256'].items():
            require(sha(Path(k))==v,'score source drift')
    extra=read(root/'evaluation'/'projection_test.json')
    require(extra['data_sha256']==metrics['metadata']['test']['sha256'],'projection test identity')
    rows=extra['per_seed']
    res={}
    for variant in ('elementwise','shared_gain'):
        for method in ('supervised','jepa'):
            eligible=[r for r in rows if r['condition']=='all' and r['method']==method and r['projection']==variant]
            require({r['seed'] for r in eligible}=={42,43,44},'training seed coverage')
            key=variant+'_'+method
            res[key]={k:float(np.mean([r[k] for r in eligible])) for k in (
                'bounded_concordance_pct','raw_concordance_pct','bounded_regret','active_pct','bounded_changed_pct',
                'bounded_top_pct','bounded_near_pct','raw_regret')}
    return res


if __name__=='__main__':
    args=ArgumentParser(description=__doc__)
    args.add_argument('--root',required=True,type=Path)
    args.add_argument('--small-only',action='store_true')
    par=args.parse_args()
    root=par.root
    results=dict(small=navigation(root,False))
    if not par.small_only:
        results.update(offshore=navigation(root,True),projection=prepare(root))
    results['method']='Each date and scenario uses the shortest common interval across both projections and all five arms. First-hour progress is the decrease in remaining GPX path distance. Times only cover jointly completed conditions. The physical arm is rerun for each projection and must match exactly.'
    results['source']=sha(Path(__file__))
    results['receipts']={str(p.relative_to(root)):sha(p) for p in root.glob('*/audit.json') if p.parent.name.startswith(('pilot','scaled'))}
    file='small_comparison' if par.small_only else 'comparison'
    write_json(root/(file+'.json'),results)
    table=[dict(route=scope,method=arm,**{k:v for k,v in data.items() if not isinstance(v,dict)}) for scope in ('small','offshore') if scope in results for arm,data in results[scope]['arms'].items()]
    with (root/(file+'.csv')).open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(table[0]))
        writer.writeheader()
        writer.writerows(table)
    print(root/(file+'.json'))
