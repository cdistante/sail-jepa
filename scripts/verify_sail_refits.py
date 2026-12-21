"""Recompute paired training provenance, physical-only loss and the 20 s results.

Call from the project root using PYTHONPATH=. and the project's Python.
"""
import json
import sys
from pathlib import Path
import math
from hashlib import sha256
import statistics
import torch
from scripts.train_sail_supervised_control import CONFIG, ROOT, SailJEPA, load_data, supervised_loss, map_batch
from scripts.retrain_sail_jepa_star_variation import pair_rows
from scripts.benchmark_sail_jepa_nmpc import load_model
from scripts.benchmark_greybox_routes import sha, write_json

if len(sys.argv)>1:
    ROOT=Path(sys.argv[1])
torch.set_num_threads(1)
teacher,star,dated,_=load_data()
batch=dated['test']['batch']
a,o=pair_rows(dated['test']['pair_index']).T
assert len(a)==192 and bool(batch.low_valid[:,3].all())
test=json.loads((ROOT/'comparison.json').read_text())
assert test['initialization_and_minibatches_matched']
stats={}
for seed in test['seeds']:
    torch.manual_seed(seed)
    initial=SailJEPA(CONFIG)
    init=sha256(b''.join(p.detach().numpy().tobytes() for p in initial.parameters())).hexdigest()
    for b in (teacher['train'],dated['train']['batch']):
        sub=map_batch(lambda t:t[:32],b)
        terms=initial.loss(sub)[1]
        expect=3*(terms['physics_current']+terms['physics_future']+terms['tactical_subgoal'])
        actual=supervised_loss(initial,sub)
        torch.testing.assert_close(actual,expect,rtol=1.e-6,atol=1.e-7)
    for arm in ('jepa','supervised'):
        directory=ROOT/f'{arm}_seed{seed}'
        protocol=json.loads((directory/'protocol.json').read_text())
        heldout=json.loads((directory/'heldout.json').read_text())
        assert init==protocol['init_sha256']==heldout['init_sha256']
        assert all(sha(Path(n))==h for n,h in protocol['sources'].items())
        assert sha(directory/'model.pt')==heldout['sha256']
        for stage,steps in (('teacher',1000),('multiday',600)):
            history=json.loads((directory/f'{stage}.json').read_text())
            assert [r['step'] for r in history]==[1,*range(100,steps+1,100)]
            best=min(history,key=lambda r:r['validation']['selection_score'])
            assert best['step']==heldout['selection'][stage]['step']
            selected=torch.load(directory/f'{stage}.pt',map_location='cpu',weights_only=True)
            assert selected['selected_step']==best['step']
            assert selected['protocol_sha256']==sha(directory/'protocol.json')
            untouched=('target_encoder.', 'target_upper_encoder.', 'low_predictor.posterior.')
            matches=[torch.equal(value,initial.state_dict()[key]) for key,value in selected['state_dict'].items() if key.startswith(untouched)]
            assert all(matches)==(arm=='supervised')
        model=load_model(directory/'model.pt')
        assert all(torch.equal(value,selected['state_dict'][k]) for k,value in model.state_dict().items())
        with torch.no_grad():
            forecasts=model.physics(model.dynamics(model.encode(batch.context),batch.actions).mean)[:,3]
            error=forecasts-batch.physics_future[:,3]
            direct=heldout['metrics']['heldout_dates']['direct'][3]
            delta=heldout['metrics']['paired_difference'][3]
            for err,target in ((error,direct),(error[a]-error[o],delta)):
                for value,key in ((err[:,:2].square().sum(-1).mean().sqrt()*32,'position_m'),
                                  (err[:,2].square().mean().sqrt(),'heave_m'),
                                  (err[:,3].square().mean().sqrt()*180/math.pi,'roll_deg'),
                                  (err[:,4].square().mean().sqrt()*180/math.pi,'pitch_deg')):
                    assert abs(float(value)-target[key])<1.e-5,(arm,seed,key,value,target[key])
        stats[f'{arm}_{seed}']={'selected_teacher':heldout['selection']['teacher']['step'],'selected_multiday':heldout['selection']['multiday']['step'],'target_and_posterior_unchanged':all(matches),'sha256':heldout['sha256']}
for seed in test['seeds']:
    pair=[json.loads((ROOT/f'{arm}_seed{seed}/heldout.json').read_text()) for arm in ('jepa','supervised')]
    for stage in ('teacher','multiday'):
        assert pair[0]['selection'][stage]['minibatches_sha256']==pair[1]['selection'][stage]['minibatches_sha256']
aggregate={}
byday={}
for arm,entry in test['per_arm'].items():
    rows=[json.loads((ROOT/f'{arm}_seed{seed}/heldout.json').read_text())['metrics'] for seed in test['seeds']]
    byday[arm]={}
    for day in rows[0]['by_date']:
        byday[arm][day]={}
        for task in ('direct','paired_difference'):
            byday[arm][day][task]={}
            for channel in ('position_m','heave_m','roll_deg','pitch_deg'):
                vals=[row['by_date'][day][task][3][channel] for row in rows]
                byday[arm][day][task][channel]=statistics.mean(vals)
    for task,values in entry.items():
        for key,data in values.items():
            raw=[(r['heldout_dates']['direct'] if task=='direct' else r['paired_difference'])[3][key] for r in rows]
            assert raw==data['seeds']
            assert abs(statistics.mean(raw)-data['mean'])<1.e-10
    aggregate[arm]={task:{k:{'mean':statistics.mean(v['seeds']),'sample_sd':statistics.stdev(v['seeds'])} for k,v in values.items()} for task,values in entry.items()}
report={'checks':'Passed initialization, objective, teacher and dated minibatch digests, frozen source integrity, optimization budgets, validation-only checkpoint selection, inactive target/posterior modules, loading with the controlling code, and independent 20 s physical error reconstruction.','runs':stats,'seed_summary':aggregate,'means_within_dates':byday}
write_json(ROOT/'training_verification.json',report)
print(json.dumps(report,indent=2))
