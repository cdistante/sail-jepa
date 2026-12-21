"""Recompute the paired descriptive tables for the two model experiments."""
import gzip,json
from pathlib import Path
from collections import Counter
import numpy as np
ROOT=Path('runs/sail-peer-20261215')
EXPOSED={'naples_survey_12','naples_v2_return','otranto_survey_12','otranto_v2_return','offshore_train_spokes','offshore_validation_spokes'}
CONDS=['nominal','weather_minus','hydrodynamics']
SEEDS=[42,43,44]
GROUPS=['zero','released','jepa','supervised']
def dump(where,obj):
    where.write_text(json.dumps(obj,indent=2,allow_nan=False))
def models(g):
    return [g] if g in GROUPS[:2] else [f'{g}_seed{s}' for s in SEEDS]
def metrics(row,arm):
    d=row['results'][arm];g=d['grid'];s=d['solve'];b=row['results']['zero']
    assert not d['grid_unsafe'] and not s['unsafe']
    arr=np.array(row['realized']);x=np.array(d['loss_hat'])
    i,j=np.triu_indices(len(x),1)
    true=arr[i]-arr[j];pred=x[i]-x[j]
    comp=abs(true)>1e-6
    credit=np.where(abs(pred)<=1e-6,.5,(true*pred>0).astype(float))
    assert abs(g['concordance']-credit[comp].mean())<1e-12
    assert abs(g['regret']-(arr[x.argmin()]-arr.min()))<1e-10
    gaps=np.abs(np.array(row['physical'])[i]-np.array(row['physical'])[j])
    near=(gaps<.24)&comp
    bidx=b['grid']['idx']
    return dict(concordance=100*g['concordance'],regret=g['regret'],top_pct=100*g['top'],
        correct_pairs=float(sum(credit[comp])),pairs=int(sum(comp)),near_pairs=int(near.sum()),
        near_correct=float(credit[near].sum()),grid_progress=g['progress'],grid_roll=g['roll'],
        changed=int(g['idx']!=bidx),gain=int(arr[g['idx']]<arr[bidx]-1e-6),loss=int(arr[g['idx']]>arr[bidx]+1e-6),
        active=int(d['active']),fallback=int(s['fallback']),solve_cost=s['cost'],solve_progress=s['progress'],solve_roll=s['roll'],
        delta_solve_cost=s['cost']-b['solve']['cost'],delta_solve_progress=s['progress']-b['solve']['progress'],
        delta_solve_roll=s['roll']-b['solve']['roll'],choose_diff=float(np.linalg.norm(np.array(s['command_deg'])-b['solve']['command_deg'])),
        solve_win=int(s['cost']<b['solve']['cost']-1e-6),solve_loss=int(s['cost']>b['solve']['cost']+1e-6),
        raw=100*d['raw_grid']['concordance'] if arm!='zero' else 0.,
        projected=100*d['fit_grid']['concordance'] if arm!='zero' else 0.,
        progress_match=100*d['raw_progress'] if arm!='zero' and d['raw_progress'] is not None else 0.)
def summarize(arr,fields):
    # Rows are a complete balanced design. Average repeated seeds before route resampling.
    m=arr.mean(axis=(0,1,2))
    ans={k:float(v) for k,v in zip(fields,m)}
    ans['near_percent']=100*ans['near_correct']/ans['near_pairs']
    return ans
def evaluate():
    with gzip.open(ROOT/'ranking/cases-ranks.json.gz','rt') as f:raw=json.load(f)['rows']
    assert len(raw)==408 and all(len(r['idx'])==9 for r in raw)
    routes=sorted(set(r['route'] for r in raw))
    assert len(routes)==17
    ro=np.array([Path(r).stem not in EXPOSED for r in routes])
    assert ro.sum()==11
    raw.sort(key=lambda r:(r['route'],CONDS.index(r['variant']),r['index']))
    assert all(r['variant']==CONDS[(i//8)%3] and r['route']==routes[i//24] for i,r in enumerate(raw))
    fields=list(metrics(raw[0],'zero'))
    arrays={a:np.array([list(metrics(r,a).values()) for r in raw]).reshape(17,3,8,-1) for g in GROUPS for a in models(g)}
    a={g:np.mean([arrays[t] for t in models(g)],axis=0) for g in GROUPS}
    data={}
    for group,z in {**arrays,**a}.items():
        data[group]={'overall':summarize(z,fields),'outside_fit':summarize(z[ro],fields),
                     'conditions':{n:summarize(z[:,k:k+1],fields) for k,n in enumerate(CONDS)},
                     'routes':{r:summarize(z[k:k+1],fields) for k,r in enumerate(routes)}}
    rng=np.random.default_rng(61215);resample=rng.integers(0,17,(10000,17))
    contrasts={}
    for g0,g1 in [('released','zero'),('jepa','supervised'),('supervised','zero'),('jepa','zero')]:
        routes_diff=(a[g0]-a[g1]).mean(axis=(1,2))
        means=routes_diff.mean(0)
        lo,hi=np.percentile(routes_diff[resample].mean(axis=1),[2.5,97.5],axis=0)
        contrasts[g0+'-'+g1]={k:dict(delta=float(m),pct025=float(l),pct975=float(h),
             routes_lower=int((v< -1e-9).sum()),routes_higher=int((v>1e-9).sum())) for k,m,l,h,v in zip(fields,means,lo,hi,routes_diff.T)}
    checks=dict(states=len(raw),commands=sum(len(r['idx']) for r in raw),continuous_solves=sum(len(r['results']) for r in raw),
              unsafe_solves=sum(a['solve']['unsafe'] for r in raw for a in r['results'].values()),
              min_depth=min(a['solve']['min_depth'] for r in raw for a in r['results'].values()),outside_routes=list(np.array(routes)[ro]))
    dump(ROOT/'ranking'/'statistics.json',dict(checks=checks,models=data,paired_route_blocks=contrasts))
    print(checks)
    for k in GROUPS:
        v=data[k]['overall']
        print(k,' '.join(f'{a}={v[a]:.7g}' for a in ['concordance','top_pct','regret','near_percent','raw','projected','progress_match','delta_solve_cost','delta_solve_progress','delta_solve_roll','active']))
        print('counts:',{a:round(v[a]*408,4) for a in ['pairs','near_pairs','correct_pairs','changed','gain','loss','solve_win','solve_loss']})
        print('scenarios',[[round(row[x],6) for x in ('concordance','top_pct','regret','delta_solve_cost')] for row in data[k]['conditions'].values()])
    for k in ['released-zero','jepa-supervised']:
        print(k,{a:contrasts[k][a] for a in ['concordance','regret','solve_cost']})
def closedloop():
    path=ROOT/'closedloop/verified.json'
    if not path.exists():return
    rows=json.loads(path.read_text())
    def group(x):return x['test_arm'].split('_seed')[0]
    keys=sorted({(x['start_utc'],x['variant']) for x in rows})
    assert len(keys)==9 and len(rows)==63
    retained=[k for k in keys if all(x['terminal']=='completed' for x in rows if (x['start_utc'],x['variant'])==k)]
    byarm={}
    for g in ('zero','supervised','jepa'):
        allrows=[x for x in rows if group(x)==g]
        common=[x for x in allrows if (x['start_utc'],x['variant']) in retained]
        byarm[g]=dict(outcomes=dict(Counter(x['terminal'] for x in allrows)),waypoints=sum(x['reached_waypoints'] for x in allrows),
          common_n=len(common),pooled_time_s=sum(x['elapsed_s'] for x in common),
          mean_time_s=float(np.mean([x['elapsed_s'] for x in common])) if common else None,
          min_depth=min(x['minimum_executed_depth_m'] for x in allrows),peak_sampled_roll=max(x['peak_sampled_roll_deg'] for x in allrows))
    print('Closed-loop',retained,byarm)
    cells={}
    for k in keys:
        b=[r for r in rows if (r['start_utc'],r['variant'])==k]
        assert len(b)==7
        cells[' '.join(k)]={x['test_arm']:[x['elapsed_s'],x['reached_waypoints'],x['terminal']] for x in b}
    dump(ROOT/'closedloop/aggregate.json',dict(all_common=retained,groups=byarm,cells=cells))
if __name__=='__main__':evaluate();closedloop()
