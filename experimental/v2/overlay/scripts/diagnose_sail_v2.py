"""Descriptive deployment audit, never used to tune a model or a gate.

Separates improved physical forecasts from command ranking, feasible changes
in ranking and actual candidate selections. Conditional bootstrap intervals
resample complete states within day x scenario. They are not confidence
intervals for a population of voyages, climates, or training seeds.
"""
from pathlib import Path
from argparse import ArgumentParser
import json
import numpy as np
import torch

from scripts.benchmark_greybox_routes import write_json
from scripts.evaluate_sail_v2 import (verified_inputs, read_split, grid_coordinates, load_model,
                                     V2Batch, predict, I, J, EPS, digest, verify)
from world.sail_jepa_nmpc_revised import quadratic_basis


def _agree(values, costs):
    gaps = costs[:, I]-costs[:, J]
    diff = values[:, I]-values[:, J]
    return np.where(abs(gaps)<=EPS, np.nan, np.where(abs(diff)<=EPS, .5, (gaps*diff>0.).astype(float)))


def _summaries(estimated, costs, physical):
    n = len(costs)
    choice = estimated.argmin(1)
    original = physical.argmin(1)
    regret = costs[np.arange(n),choice]-costs.min(1)
    delta = costs[np.arange(n),choice]-costs[np.arange(n),original]
    score = _agree(estimated,costs)
    return dict(concordance_pct=np.nanmean(score,1)*100, regret=regret,
                changed=(choice!=original).astype(float), beneficial=(delta < -EPS).astype(float),
                adverse=(delta > EPS).astype(float))


def _measures(forecast, raw):
    y = raw['target'][:,:,-1]
    error = forecast.state - y
    metrics = dict(position_m=np.square(error[:,:,:2]*32).sum(2).mean(1),
                   heave_m=np.square(error[:,:,2]).mean(1),
                   roll_deg=np.square(np.degrees(error[:,:,3])).mean(1),
                   pitch_deg=np.square(np.degrees(error[:,:,4])).mean(1))
    for mode in ('raw','bounded'):
        values = _summaries(getattr(forecast,mode),raw['cost'],raw['nominal_cost'])
        metrics.update({mode+'_'+k:v for k,v in values.items()})
    return metrics


def _confidence(a,b,sample):
    result={}
    for key in ('position_m','heave_m','roll_deg','pitch_deg','raw_concordance_pct',
                'bounded_concordance_pct','raw_regret','bounded_regret'):
        def estimator(x,i):
            # RMSE is taken before averaging paired neural initializations.
            mean=x[:,i].mean(-1)
            if key in ('position_m','heave_m','roll_deg','pitch_deg'):
                mean=np.sqrt(mean)
            return mean.mean(0)
        data,control=a[key],b[key]
        diff=estimator(data,sample)-estimator(control,sample)
        estimate=estimator(data,slice(None))-estimator(control,slice(None))
        result[key]=dict(delta=float(estimate),conditional_95=np.quantile(diff,[.025,.975]).tolist())
    return result


def audit(root):
    design,models,seeds=verified_inputs(root)
    raw=read_split(root/'data','test')
    batch=V2Batch.from_mapping(raw)
    xy=grid_coordinates(raw['commands'],raw['previous'])
    cost,physical=(raw[k].astype(float) for k in ('cost','nominal_cost'))
    gap=physical[:,I]-physical[:,J]
    # By Holder's inequality, no permitted correction can change a pair
    # more than 0.12 times the largest component of the feature difference.
    basis=quadratic_basis(xy)
    bound=.12*abs(basis[:,I]-basis[:,J]).max(-1)
    fixed=(abs(gap)>bound+EPS)
    known=np.abs(cost[:,I]-cost[:,J])>EPS
    wrong=(_agree(physical,cost)==0.) & known
    base_choice=physical.argmin(1)
    other=physical-physical.min(1,keepdims=True)
    potential=.12*abs(basis-basis[np.arange(len(physical)),base_choice][:,None]).max(-1)
    movable=np.any((other <= potential + EPS) & (np.arange(9)[None]!=base_choice[:,None]),axis=1)
    parts={}
    selections=[]
    for name in ('physical','jepa','supervised','no_imu','no_ranking','no_film','absolute'):
        values=[]
        for seed in ([None] if name=='physical' else seeds if name in ('jepa','supervised') else [42]):
            forecast=predict(load_model(models[name,seed]) if seed is not None else None,batch,xy)
            diff=forecast.bounded-physical
            verify(np.all(abs(diff[:,I]-diff[:,J]) <= bound + 1e-8), 'Pairwise correction exceeds analytic bound')
            verify(np.all(movable | (forecast.bounded.argmin(1)==base_choice)), 'Impossible grid winner change')
            row=_measures(forecast,raw)
            counts={k:int(v.sum()) for k,v in row.items() if k.endswith(('changed','beneficial','adverse'))}
            selections.append(dict(arm=name,seed=seed,**counts))
            values.append(row)
        parts[name]={k:np.stack([v[k] for v in values]) for k in values[0]}
    dates=raw['day']
    conditions=raw['variant']
    groups=[np.flatnonzero((dates==day)&(conditions==name)) for day in np.unique(dates) for name in np.unique(conditions)]
    rng=np.random.default_rng(20261219)
    sample=np.concatenate([rng.choice(group,(2000,len(group))) for group in groups],axis=1)
    paired={ref:_confidence(parts['jepa'],parts[ref],sample) for ref in ('physical','supervised')}
    seed42={k:v[:1] for k,v in parts['jepa'].items()}
    ablations={ref:_confidence(seed42,parts[ref],sample) for ref in ('no_imu','no_ranking','no_film','absolute')}
    return dict(
        scope='Held contexts only. All variants compared on the same nine commands per state. No IPOPT refinement.',
        inputs=dict(training_seal=digest(root/'training'/'fit_verified.json'),test=design['inventory']['test']['sha256'],
                    source=digest(__file__)),
        interpretation='SAIL-JEPA minus reference. Conditional intervals resample complete groups, stratified by three dates and three scenarios. They condition on these dates, this route and the fitted seeds. No independent mission or weather inference.',
        opportunities=dict(groups=len(cost),pairs=int(known.sum()),immutable_pairs=int((fixed&known).sum()),
            physical_inversions=int(wrong.sum()),immutable_physical_inversions=int((wrong&fixed).sum()),
            grid_winners_certainly_fixed=int((~movable).sum()),potentially_changeable_winners=int(movable.sum()),
            optimistic_ceiling_pct=float(100*(1-(wrong&fixed).sum()/known.sum()))),
        counts=selections,paired=paired,seed42_ablations=ablations)

if __name__=='__main__':
    cli=ArgumentParser(description=__doc__)
    cli.add_argument('--root',required=True,type=Path)
    args=cli.parse_args()
    torch.set_num_threads(1)
    out=args.root/'evaluation'
    out.mkdir(exist_ok=True)
    report=audit(args.root)
    write_json(out/'opportunities.json',report)
    print(json.dumps(report['opportunities'],indent=2))
