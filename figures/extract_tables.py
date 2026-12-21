"""Rebuild the figure extracts from the local peer-study archives. Run in the research project root."""
from pathlib import Path
import csv,json,hashlib,ast
dest=Path(__file__).resolve().parent/'data'
base=Path('runs/sail-peer-20261215')
extended=Path('runs/sail-peer-extended-20261218')
def load(p): return json.loads(p.read_text())
def csvrows(p):
    with p.open(newline='') as f:return list(csv.DictReader(f))
def write(path,rows):
    with (dest/path).open('w',newline='') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
for file,sha in load(extended/'final_audit.json')['checksums'].items():
    assert hashlib.sha256((extended/file).read_bytes()).hexdigest()==sha
exposed=ast.literal_eval(next(r.split('=',1)[1] for r in Path('scripts/report_sail_peer.py').read_text().splitlines() if r.startswith('EXPOSED=')))
rank=load(base/'ranking/statistics.json')
a=load(base/'ranking/amplitude.json')['summary']['overall']
t=load(base/'training/comparison.json')
assert t['initialization_and_minibatches_matched'] and t['seeds']==[42,43,44]
models=['physical','jepa','supervised']
assert rank['checks']['states']==408
pred=[]
for f in models:
    pred.append(dict(model=f,position_rmse_m=t['per_arm'][f]['direct']['position_m']['mean'] if f!='physical' else '',
        concordance_pct=rank['models']['zero' if f=='physical' else f]['overall']['concordance'],
        common_acceptance_count=a['n'],common_concordance_pct=a[{'physical':'physical','jepa':'jepa','supervised':'sup'}[f]],
        common_rescaled_concordance_pct=a[{'physical':'physical','jepa':'equal_j','supervised':'equal_s'}[f]]))
write('prediction.csv',pred)
p=[r for r in csvrows(extended/'paired.csv') if r['panel']=='all_seeds' and r['cohort']=='held_dates']
assert len(p)==144 and len({(r['route'],r['day'],r['variant']) for r in p})==144
rows=[]
for r in p:
    path=Path(r['route']).stem
    ext=path not in exposed
    assert ext==(r['route'] in rank['checks']['outside_routes'])
    row=dict(route=path,external=int(ext),departure=r['day'],variant=r['variant'],joint=int(r['joint_completion']=='True'),targets=int(r['target_waypoints']))
    for f in models:
        for k in ('runs','completed','waypoint_arrivals','travel_s'):
            row[f+'_'+k]=r[f+'_'+k]
    rows.append(row)
assert sum(r['external'] for r in rows)==90 and sum(r['joint'] for r in rows)==117
assert sum(r['external']*r['joint'] for r in rows)==72
write('matched.csv',rows)
geography=[]
for label,included in [('all',rows),('fitting_or_selection',[r for r in rows if not r['external']]),('outside',[r for r in rows if r['external']])]:
    joint=[q for q in included if q['joint']]
    for f in models:
        d=dict(group=label,model=f,routes=len(set(r['route'] for r in included)),cases=len(included),joint=len(joint))
        for k in ['runs','completed','waypoint_arrivals']:d[k]=sum(int(r[f+'_'+k]) for r in included)
        d['waypoint_targets']=sum(int(r[f+'_runs'])*r['targets'] for r in included)
        d['time_h']=sum(float(r[f+'_travel_s']) for r in joint)/3600
        d['completion_pct']=100*d['completed']/d['runs']
        geography.append(d)
write('geography.csv',geography)
sensitivity=[]
for omitted in ['all included']+sorted(set(r['route'] for r in rows)):
    joint=[q for q in rows if q['joint'] and q['route']!=omitted]
    times={f:sum(float(q[f+'_travel_s']) for q in joint) for f in models}
    sensitivity.append(dict(omitted=omitted,joint=len(joint),**{f'jepa_vs_{ref}_pct':100*(times['jepa']/times[ref]-1) for ref in ('physical','supervised')}))
src=csvrows(extended/'review/passage-sensitivity.csv')
for a in sensitivity:
    r=next(r for r in src if (Path(r['omitted']).stem or 'all included')==a['omitted'])
    for k in ('jepa_vs_physical_pct','jepa_vs_supervised_pct'):assert abs(float(r[k])-a[k])<1e-8
write('sensitivity.csv',sensitivity)
