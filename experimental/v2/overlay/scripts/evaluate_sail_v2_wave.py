"""Fresh-date test of the direct IMU readout. Fit must be sealed before scoring."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch

from scripts.benchmark_greybox_routes import write_json
from scripts.train_sail_v2 import read_split, digest, verify, load_model
from scripts.evaluate_sail_v2 import (verified_inputs, grid_coordinates, project, accuracy,
                                      ranking, V2Batch, physical_motion_cost)
from world.sail_v2_wave import WaveReadout

DATES=[f'2026-12-{day:02d}' for day in range(7,19)]
SOURCES=[Path(__file__),Path('world/sail_v2_wave.py'),Path('world/sail_jepa_v2.py'),
         Path('scripts/evaluate_sail_v2.py'),Path('world/sail_v2_nmpc.py')]


@torch.inference_mode()
def forecast(model,data):
    if model is None:
        return data['nominal'].copy(),np.zeros_like(data['nominal_cost'])
    # Inference prior only. Replace *every* label with zeros before encoding.
    feed={key:data[key] for key in ('telemetry','imu','weather','bathymetry','commands','nominal','nominal_cost',
                                    'direction','previous','cross0','route_context')}
    for k in ('target','cost','future_telemetry','tactical_subgoal','tactical_horizon_s','tactical_future_telemetry','tactical_valid'):
        feed[k]=np.zeros_like(data[k])
    batch=V2Batch.from_mapping(feed)
    results=[model(batch.index(torch.arange(i,min(i+48,len(batch))))) for i in range(0,len(batch),48)]
    return tuple(torch.cat([getattr(out,k) for out in results]).numpy() for k in ('mean','correction'))


def train(root):
    folder=root/'wave-readout'
    folder.mkdir(exist_ok=True)
    verify(not (folder/'fit.json').exists(),'A frozen readout already exists')
    design,models,seeds=verified_inputs(root)
    training=read_split(root/'data','train')
    fields=[training[k] for k in ('telemetry','imu','weather')]
    receipts=[]
    for arm,seed in [('physical',None)]+[(m,s) for s in seeds for m in ['jepa','supervised']]:
        model=None if arm=='physical' else load_model(models[arm,seed])
        pred,_=forecast(model,training)
        head=WaveReadout.fit(*fields,pred,training['target'],split='train',alpha=1.)
        dest=folder/f'{arm}_{seed}.npz'
        np.savez(dest,**vars(head))
        receipts.append(dict(arm=arm,seed=seed,head=dest.name,sha256=digest(dest),
                             network_sha256=digest(models[arm,seed]) if model else None))
    write_json(folder/'fit.json',dict(train=design['inventory']['train']['sha256'],models=receipts,
        sources={str(p):digest(p) for p in SOURCES},test_dates=DATES,alpha=1.,
        protocol='Exploratory follow-up motivated by the original phase diagnostic. Fixed deep-water approximation and 12 harmonic features. No simulated phase labels. Frozen before scoring the additional 12 dates. Same readout for physical, supervised and JEPA paths. No navigation retuning.'))
    print('Fitted and sealed seven readouts with training states only.')


def summarize(pred,delta,data,xy):
    cost=data['cost'].astype(float)
    nominal=data['nominal_cost'].astype(float)
    stats=[]
    fitted,beta,reasons=project(delta,xy)
    for condition in ['all',*sorted(set(data['variant'])),*DATES]:
        match=(np.ones(len(cost),bool) if condition=='all' else
               data['day']==condition if condition in DATES else data['variant']==condition)
        verify(match.sum()>0,'Empty held-out group')
        d=pred[match].astype(float)-data['target'][match].astype(float)
        row=dict(condition=str(condition),n=int(match.sum()),
                 active_pct=100*float(np.mean(reasons[match]=='active')),
                 raw=ranking((nominal+delta)[match],cost[match],nominal[match]),
                 bounded=ranking((nominal+fitted)[match],cost[match],nominal[match]),
                 stage=[accuracy(d[:,:,k]) for k in range(4)])
        stats.append(row)
    return stats


def evaluate(root):
    directory=root/'wave-readout'
    seal=json.loads((directory/'fit.json').read_text())
    for name,value in seal['sources'].items():
        verify(digest(name)==value,'Source changed since fitting')
    verify(seal['test_dates']==DATES and digest(root/'data/train.npz')==seal['train'],'Training data or design changed')
    raw=read_split(root/'future','test')
    verify(set(raw['day'])==set(DATES) and len(raw['day'])==360 and set(raw['route'])=={'offshore_final_spokes'},'Wrong holdout')
    for day in DATES:
        for v in ('nominal','hydrodynamics','weather_minus'):
            verify(((raw['day']==day)&(raw['variant']==v)).sum()==10,'Unbalanced test cases')
    fields=[raw[k] for k in ('telemetry','imu','weather')]
    xy=grid_coordinates(raw['commands'],raw['previous'])
    records=[]
    for rec in seal['models']:
        arm,seed=rec['arm'],rec['seed']
        path=directory/rec['head']
        verify(digest(path)==rec['sha256'],'Readout changed')
        with np.load(path,allow_pickle=False) as w:
            head=WaveReadout(**dict(w))
        if arm=='physical':
            model=None
        else:
            checkpoint=root/'training'/f'{arm}_{seed}'/'best.pt'
            verify(digest(checkpoint)==rec['network_sha256'],'Frozen checkpoint changed')
            model=load_model(checkpoint)
        y,correction=forecast(model,raw)
        adjusted,available=head.apply(*fields,y)
        verify(np.isfinite(adjusted).all() and np.array_equal(adjusted[...,:2],y[...,:2]) and
               np.array_equal(adjusted[...,5:],y[...,5:]),'Readout changed other channels')
        def motion(array):
            return physical_motion_cost(*map(torch.as_tensor,(array,raw['direction'],raw['cross0']))).numpy()
        updated=correction+(motion(adjusted)-motion(y))
        for mode,states,values in [('frozen',y,correction),('direct_imu',adjusted,updated)]:
            records.append(dict(arm=arm,seed=seed,mode=mode,available=int(available.sum()),
                                metrics=summarize(states,values,raw,xy)))
    rows=[]
    for arm in ['physical','supervised','jepa']:
        for mode in ['frozen','direct_imu']:
            runs=[r['metrics'] for r in records if r['arm']==arm and r['mode']==mode]
            for group in zip(*runs,strict=True):
                condition=group[0]['condition']
                for i in range(4):
                    summary=dict(arm=arm,mode=mode,condition=condition,groups=group[0]['n'],seconds=5*(1+i),
                                **{k:float(np.mean([r['stage'][i][k] for r in group])) for k in group[0]['stage'][i]})
                    if i==3:
                        for k in ['raw','bounded']:
                            for metric in ['concordance_pct','regret']:
                                summary[k+'_'+metric]=float(np.mean([r[k][metric] for r in group]))
                    rows.append(summary)
    output=dict(sha256=digest(root/'future/test.npz'),seal=digest(directory/'fit.json'),summary=rows,per_seed=records)
    write_json(directory/'results.json',output)
    lines=['# Direct IMU residuals on twelve additional weather days','',
           'Exploratory open-loop test on Offshore Final Star from 7 to 18 December 2026. Each day supplies ten groups per scenario, giving 360 histories and 3,240 commands. All readouts use the same fitting procedure. Learned results average three paired seeds. All test dates follow every date used for training or validation.','','## Forecast RMSE at 20 seconds','',
           '| Base | Direct IMU | Position (m) | Heave (m) | Roll (°) | Pitch (°) | Bounded agreement | Bounded regret |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for r in rows:
        if r['condition']=='all' and r['seconds']==20:
            lines.append(f"| {r['arm']} | {r['mode']=='direct_imu'} | {r['position_m']:.3f} | {r['heave_m']:.3f} | {r['roll_deg']:.3f} | {r['pitch_deg']:.3f} | {r['bounded_concordance_pct']:.2f}% | {r['bounded_regret']:.4f} |")
    lines+=['','## Interpretation','',
            'A harmonic fit uses the last 150 delayed vertical acceleration readings, four GNSS fixes and the current wave period and direction. It transports two fitted coefficients along each predicted trajectory. The linear residual readout uses training-only statistics and a fixed ridge penalty. It updates heave, roll and pitch. The control objective depends directly on roll, while position and heading are unchanged. No true wave phase or future analysis enters the fit or prediction. The frozen physical baseline has no access to the hidden phase.','',
            'This is a new-date check on the same simulated geography. It assumes a single dominant wave and deep-water dispersion. The plant holds local weather within each 20 s branch. Operational bulletin receipt times are unknown. This readout has not been used to steer the closed-loop pilots or tested at sea.','']
    (directory/'report.md').write_text('\n'.join(lines))
    print('\n'.join(lines[:14]))


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',required=True,type=Path)
    parser.add_argument('stage',choices=['fit','test'])
    args=parser.parse_args()
    torch.set_num_threads(1)
    (train if args.stage=='fit' else evaluate)(args.root)
