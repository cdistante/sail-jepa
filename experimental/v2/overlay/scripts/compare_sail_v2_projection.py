"""Exploratory paired projection change. No training or changes to the first pilot.

Use standalone processes. The scoped simulation override changes only the
projection callable within this process. Do not run these experiments inside
a multi-threaded controller host. Workers install their own override on entry.
"""
from pathlib import Path
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
import fcntl
import json
from unittest.mock import patch

from scripts import pilot_sail_v2 as base
from scripts import evaluate_sail_v2 as scoring
from scripts.benchmark_greybox_routes import write_json,sha
from scripts.train_sail_v2 import verify
from world import sail_v2_nmpc as runtime
from world.sail_v2_scaled import scaled_correction

SOURCES = [Path(__file__),Path('world/sail_v2_scaled.py')]
def source_sha():
    return {str(p.resolve().relative_to(Path.cwd())):sha(p) for p in SOURCES}


def compare(root, split):
    """Validation is separate from the locked comparison on held-out states."""
    import numpy as np
    import torch
    torch.set_num_threads(1)
    if split == 'validation':
        models={(v,42):base.checkpoint(root,v) for v in ('jepa','supervised')}
        for path in models.values():
            verify(sha(path)==json.loads((path.parent/'fit.json').read_text())['trained_sha256'],'Unfinished fit')
    elif split == 'test':
        _, models, seeds=scoring.verified_inputs(root)
        models={k:p for k,p in models.items() if k[0] in ('jepa','supervised')}
    else:
        raise ValueError('Only validation or test can be scored')
    raw=scoring.read_split(root/'data',split)
    batch=scoring.V2Batch.from_mapping(raw)
    xy=scoring.grid_coordinates(raw['commands'],raw['previous'])
    all_rows=[]
    for (arm,seed),path in models.items():
        model=scoring.load_model(path)
        original=scoring.predict(model,batch,xy)
        with patch.object(runtime,'bounded_correction',scaled_correction):
            scaled=scoring.predict(model,batch,xy)
        np.testing.assert_array_equal(original.raw,scaled.raw)
        np.testing.assert_array_equal(original.state,scaled.state)
        for condition in ['all',*sorted(set(raw['variant'].tolist()))]:
            mask=raw['variant']==condition if condition!='all' else np.ones(len(batch),bool)
            for projection,pred in [('elementwise',original),('shared_gain',scaled)]:
                all_rows.append(dict(method=arm,seed=seed,condition=condition,projection=projection,
                                     **scoring.metrics(pred,raw,mask)))
    out=root/'evaluation'
    out.mkdir(exist_ok=True)
    data=dict(split=split,source_sha256=source_sha(),data_sha256=sha(root/'data'/(split+'.npz')),
              checkpoint_sha256={str(k):sha(p) for k,p in models.items()},per_seed=all_rows,
              scope='Exploratory comparison. Triggered by frequent fit vetoes in early pilot episodes. Same models and grid. The gain uses no future labels.')
    write_json(out/('projection_'+split+'.json'),data)
    for r in all_rows:
        if r['condition']=='all':
            print(r['method'],r['seed'],r['projection'],*(round(r[k],5) for k in ('active_pct','bounded_concordance_pct','bounded_regret')))


def episode(root, out, identity, protocol_sha, route):
    with patch.object(runtime,'bounded_correction',scaled_correction):
        return base.run(root,out,identity,base.CAP,protocol_sha,route)


def settings(root,route):
    cfg=base.protocol(root,base.CAP,route)
    cfg['projection']='Shared gain before the post-cap fit check. Exploratory sensitivity analysis.'
    cfg['source_sha256'].update(source_sha())
    return cfg


def launch(root,route,workers):
    out=root/('scaled-offshore' if route==base.OFFSHORE else 'scaled')
    out.mkdir(exist_ok=True)
    with (out/'.pilot.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        config=settings(root,route)
        path=out/'protocol.json'
        if path.exists():
            verify(json.loads(path.read_text())==json.loads(json.dumps(config)),'Changed projection design')
        else:
            write_json(path,config)
        fingerprint=sha(path)
        rows={}
        with ProcessPoolExecutor(max_workers=workers) as pool:
            jobs=[]
            for key in product(base.DAYS,base.SCENARIOS,base.ARMS):
                old=base.existing(out.joinpath(*key),key,fingerprint)
                if old is not None:
                    rows[key]=old
                else:
                    jobs.append(pool.submit(episode,root,out,key,fingerprint,route))
            for f in as_completed(jobs):
                row=f.result()
                key=row['day'],row['scenario'],row['arm']
                rows[key]=row
                print(f'{len(rows)}/45',*key,row['status'],row['elapsed_s'],flush=True)
        verify(sha(path)==fingerprint and config==settings(root,route),'Projection protocol changed')
        base.summarize(out,rows)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,required=True)
    parser.add_argument('--workers',type=int,default=2)
    parser.add_argument('mode',choices=('validation','test','small','offshore'))
    args=parser.parse_args()
    if args.mode in ('validation','test'):
        compare(args.root,args.mode)
    else:
        launch(args.root,base.OFFSHORE if args.mode=='offshore' else base.ROUTE,args.workers)
