"""Cross-check subsequent-day motion metrics, daily effects and command changes."""
from argparse import ArgumentParser
import csv
from pathlib import Path
import json
import numpy as np
import torch

from scripts.evaluate_sail_v2_wave import (load_model, digest, verify, forecast, WaveReadout, project,
                                             read_split, grid_coordinates, physical_motion_cost, DATES)
from scripts.benchmark_greybox_routes import write_json


def load(path):
    return json.loads(path.read_text())


def main(root):
    path=root/'wave-readout'
    fit=load(path/'fit.json')
    report=load(path/'results.json')
    hold=root/'future'
    manifest=load(hold/'manifest.json')
    verify(digest(path/'fit.json')==report['seal'] and digest(hold/'test.npz')==report['sha256']
           ==manifest['splits']['test']['sha256'],'Unmatched later-date inputs')
    verify(manifest['plan_sha256']==digest(hold/'plan.json'),'Holdout design changed')
    for src,h in fit['sources'].items():
        verify(digest(src)==h, 'Changed source '+src)
    raw=read_split(hold,'test')
    xy=grid_coordinates(raw['commands'],raw['previous'])
    all_rows,commands=[],[]
    def motion(t):
        return physical_motion_cost(torch.as_tensor(t),torch.as_tensor(raw['direction']),torch.as_tensor(raw['cross0'])).numpy()
    for rec in fit['models']:
        arm,seed=rec['arm'],rec['seed']
        headfile=path/rec['head']
        verify(digest(headfile)==rec['sha256'],'Readout receipt')
        if arm=='physical':
            model=None
        else:
            ck=root/'training'/f'{arm}_{seed}'/'best.pt'
            verify(digest(ck)==rec['network_sha256'],'Network receipt')
            model=load_model(ck)
        pred,delta=forecast(model,raw)
        with np.load(headfile,allow_pickle=False) as z:
            head=WaveReadout(**dict(z))
        updated,ok=head.apply(raw['telemetry'],raw['imu'],raw['weather'],pred)
        verify(ok.all(),'Missing local wave input')
        updated_delta=delta+(motion(updated)-motion(pred))
        base=raw['nominal_cost'].astype(float)
        a,b=[base+project(scores,xy)[0] for scores in [delta,updated_delta]]
        commands.append(dict(arm=arm,seed=seed,changed_winners=int((a.argmin(1)!=b.argmin(1)).sum()),
                             changed_grid_order=int((np.argsort(a,axis=1)!=np.argsort(b,axis=1)).any(1).sum()),
                             changed_cost_surfaces=int((abs(a-b).max(1)>1.e-7).sum())))
        for day in [*DATES,'all']:
            mask=raw['day']==day if day!='all' else np.ones(len(pred),bool)
            for mode,data in [('frozen',pred),('direct_imu',updated)]:
                error=(data[mask,:,-1,2:5].astype(float)-raw['target'][mask,:,-1,2:5])
                rms=np.sqrt(np.mean(error**2,axis=(0,1)))*[1.,180./np.pi,180./np.pi]
                record=dict(arm=arm,seed=seed,day=day,mode=mode,heave_m=rms[0],roll_deg=rms[1],pitch_deg=rms[2])
                all_rows.append(record)
    by_key={(r['arm'],r['mode'],r['condition']):r for r in report['summary'] if r['seconds']==20}
    metrics=('heave_m','roll_deg','pitch_deg')
    for arm,mode,day in by_key:
        rows=[r for r in all_rows if (r['arm'],r['mode'],r['day'])==(arm,mode,day)]
        if day!='all' and day not in DATES:continue
        verify(len(rows)==(1 if arm=='physical' else 3),'Seed count')
        for metric in metrics:
            actual=np.mean([r[metric] for r in rows])
            verify(abs(by_key[arm,mode,day][metric]-actual)<1e-10,'Metric discrepancy')
    contrasts=[]
    for arm,mode in [('jepa','frozen'),('supervised','direct_imu'),('physical','direct_imu')]:
        for metric in metrics:
            def value(d):return by_key['jepa','direct_imu',d][metric]
            def other(d):return by_key[arm,mode,d][metric]
            contrasts.append(dict(metric=metric,control=arm,control_mode=mode,first=value('all'),reference=other('all'),
                change_pct=100*(value('all')/other('all')-1),
                days_lower=sum(value(d)<other(d) for d in DATES),days=len(DATES)))
    with (path/'paired_days.csv').open('w',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(all_rows[0]))
        writer.writeheader()
        writer.writerows(all_rows)
    result=dict(status='passed',groups=360,days=12,readouts=len(fit['models']),comparisons=contrasts,command_changes=commands,
                results_sha256=digest(path/'results.json'),source_sha256=digest(__file__))
    write_json(path/'audit.json',result)
    print(json.dumps(commands,indent=2))


if __name__=='__main__':
    parser=ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    arg=parser.parse_args()
    torch.set_num_threads(1)
    main(arg.root)
