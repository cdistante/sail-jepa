"""Optional reconstruction of the plotted cost data using the licensed benchmark archive.
From the research project root with the compiled simulator and parent archives available,
run PYTHONPATH=. python path/to/replay_cost.py. The figure renderer does not require this step.
"""
import csv, gzip, json
from pathlib import Path
import numpy as np
from scripts.collect_sail_ranking import digest, resources, sample, SailJEPAObservationBuilder

dest=Path(__file__).resolve().parent/'data'
fixture=json.loads((dest/'costiera_fixture.json').read_text())
case=next(r for r in json.loads(Path('runs/sail-jepa-factorial-20261212/verification.json').read_text())['routes'] if r['route']=='current_route/costiera.gpx')
traces=[]
for j in (0,1):
    item=case['cases'][f'j{j}_t1']
    assert digest(item['trace_path'])==fixture['decisions'][j]['trace_sha256']
    with gzip.open(item['trace_path'],'rt') as f:traces.append(json.load(f))
for i in range(16):
    for k in ['state','observed_state','guidance','time_s']+(['command_deg'] if i<15 else []):
        assert traces[0]['trace'][i][k]==traces[1]['trace'][i][k]
r=traces[1]
replay,physical,kernel,cfg=resources()
entry=dict(summary=r['summary'],variant='weather_minus',route=case['route'],initial={},resolved_origin=r['origin'])
builder=SailJEPAObservationBuilder(replay.world({'archive':entry['summary']['archive']}))
c,reason=sample(entry,r['trace'],15,replay,physical,kernel,cfg,builder)
assert not reason and c['valid'].all() and c['elapsed_s']==75
np.testing.assert_allclose(c['physical_cost'],[g['J_phys'] for g in fixture['grid']],atol=1.e-9,rtol=0.)
params,_,_=kernel.pack_parameters(*(c[k] for k in ('state','forcing','anchor','direction','previous')),np.zeros(6),command_bounds=(c['lower'],c['upper']))
lo,hi=np.array(fixture['command_box_deg'])
np.testing.assert_allclose([lo,hi],np.rad2deg([c['lower'],c['upper']]),rtol=0.,atol=1.e-10)
coef=np.array(fixture['fitted_coefficients'])
def rows(cmds):
    for start in range(0,len(cmds),64):
        block=np.array(cmds[start:start+64])
        _,phys,valid,bad=kernel.screen_commands(np.deg2rad(block),params,replay.path_safe(c))
        assert valid.all(),bad
        x,y=(2*(block-lo)/(hi-lo)-1).T
        corr=np.column_stack((0*x+1,x,y,x*x,x*y,y*y))@coef
        for (u,v),a,b in zip(block,phys,corr):yield (u,v,a,b,a+b)
ref=list(rows([d['command_deg'] for d in fixture['decisions']]))
np.testing.assert_allclose(np.array(ref)[:,2:],[[d[k] for k in ['J_phys','correction_if_enabled','J_aug']] for d in fixture['decisions']],atol=1.e-9,rtol=0.)
for name,cmds in [('surface',[(u,v) for v in np.linspace(lo[1],hi[1],21) for u in np.linspace(lo[0],hi[0],31)]),('slice',[(u,hi[1]) for u in np.linspace(3.6,5.7,211)])]:
    with (dest/('cost-'+name+'.csv')).open('w',newline='') as f:
        wr=csv.writer(f);wr.writerow(['rudder_deg','flap_deg','physical','correction','augmented']);wr.writerows(rows(cmds))
    print(name,len(cmds),'all screened and passed')
replay.close()
