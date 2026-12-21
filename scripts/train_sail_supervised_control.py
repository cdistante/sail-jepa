"""Refit matched JEPA and supervised forecasts on frozen teacher and multiday caches.

Run from the simulation project root, e.g.
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
    .venv-6dof-cuda/bin/python -m scripts.train_sail_supervised_control --workers 3

For the matched ranking test, discard both models' dispersion estimates. The
supervised arm uses only physical and route subgoal labels. It never evaluates
the posterior, target encoders, latent training losses or target updates.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from hashlib import sha256
import json
import multiprocessing as mp
from pathlib import Path
import time

import numpy as np
import torch
from torch.nn import functional as F

from scripts.benchmark_greybox_routes import sha, write_json
from scripts.train_sail_jepa import atomic_save, map_batch
from scripts.retrain_sail_jepa_multiday import DEST, check_dates, pair_dates
from scripts.retrain_sail_jepa_star_variation import (
    ARCHIVE, CHANNEL_FLOORS, CHANNEL_WEIGHTS, TACTICAL_SCALE,
    forecasts, load_saved, pair_rows, physical_objective, rmse_rows,
    sample_batch, weighted_mean, with_masks,
)
from world.sail_jepa import SailJEPA, SailJEPAConfig


ROOT = Path('runs/sail-peer-20261215/training')
STAGES = [('teacher', 1000, 3e-4), ('multiday', 600, 1e-4)]
CONFIG = SailJEPAConfig(min_std=.08, variance_weight=8.0)
BATCH = 32
SOURCES = ['world/sail_jepa.py', 'world/sail_jepa_data.py', 'scripts/train_sail_jepa.py',
           'scripts/retrain_sail_jepa_star_variation.py','scripts/retrain_sail_jepa_multiday.py',
           'scripts/train_sail_supervised_control.py']


def load_data():
    original = json.loads((DEST / 'protocol.json').read_text())
    splits = ('train','validation','test')
    archive, dated = {}, {}
    for split in splits:
        path = ARCHIVE / f'data/{split}.pt'
        if sha(path) != original['archived_tactical_cache_sha256'][split]:
            raise ValueError(f'Teacher archive has changed: {path}')
        archive[split] = load_saved(path)
        path = DEST / f'data/{split}.pt'
        if sha(path) != original['augmented_data_sha256'][split]:
            raise ValueError(f'Multiday cache has changed: {path}')
        dated[split] = load_saved(path)
        dated[split]['batch'] = with_masks(dated[split]['batch'])
        assert not bool(dated[split]['batch'].tactical_valid.any())
    assert check_dates(dated)==original['weather_archive_dates']
    start=0
    star=None
    for part in archive['train']['metadata']['sources']:
        end=start+part['windows']
        if Path(part['route']).stem=='offshore_train_spokes':
            star=map_batch(lambda t:t[start:end],archive['train']['batch'])
        start=end
    teacher={split:with_masks(archive[split]['batch']) for split in splits}
    assert start==len(teacher['train'].actions)==1280 and star is not None and len(star.actions)==256
    assert len(dated['train']['batch'].actions)==2304
    return teacher, with_masks(star), dated, original


def supervised_loss(model,b):
    # This is the physical and subgoal subset of SailJEPA.loss, unchanged.
    z,current,_,future,_=forecasts(model,b)
    sub=model.tactical(z,b.route_context,b.tactical_horizon_seconds).subgoal
    now=F.smooth_l1_loss(current,b.physics_current)
    low=F.smooth_l1_loss(future,b.physics_future,reduction='none').mean(-1)
    high=F.smooth_l1_loss(sub,b.tactical_subgoal,reduction='none').mean(-1)
    return model.config.physics_weight*(now+weighted_mean(low,b.low_valid))+model.config.subgoal_weight*weighted_mean(high,b.tactical_valid)


@torch.no_grad()
def physical_outputs(model,batch):
    model.eval()
    rows=[]
    for start in range(0,len(batch.actions),BATCH):
        b=map_batch(lambda x:x[start:start+BATCH],batch)
        z,now,_,direct,anchored=forecasts(model,b)
        sub=model.tactical(z,b.route_context,b.tactical_horizon_seconds).subgoal
        rows.append((direct,anchored,sub))
    return tuple(torch.cat(items) for items in zip(*rows))


@torch.no_grad()
def validation(model,domains,scale,weights):
    # Physical channel score, then an archived-only subgoal term. No latent targets.
    scores={}
    for domain,b in domains.items():
        direct,anchored,sub=physical_outputs(model,b)
        errors=[]
        for pred in (direct,anchored):
            squared=((pred-b.physics_future)/scale).square()
            errors.append(weighted_mean((squared*weights).sum(-1)/weights.sum(),b.low_valid))
        scores[domain]=float(torch.stack(errors).mean())
        if domain=='archive':
            residual=(sub-b.tactical_subgoal)/torch.tensor(TACTICAL_SCALE)
            scores['subgoal']=float(weighted_mean(residual.square().mean(-1),b.tactical_valid))
    scores['selection_score']=sum(scores[k] for k in domains)/len(domains)+.05*scores['subgoal']
    return scores


def test_results(model,teacher,dated):
    scores={}
    for name,b in [('heldout_dates',dated['batch']),('heldout_star',teacher)]:
        direct,anchored,_=physical_outputs(model,b)
        scores[name]={k:rmse_rows(y,b.physics_future,b.low_valid) for k,y in [('direct',direct),('anchored',anchored)]}
        if name=='heldout_dates':
            pairs=pair_rows(dated['pair_index'])
            a,o=pairs[:,1],pairs[:,0]
            valid=b.low_valid[a]&b.low_valid[o]
            target=b.physics_future[a]-b.physics_future[o]
            estimates=direct[a]-direct[o]
            scores['paired_difference']=rmse_rows(estimates,target,valid)
            scores['zero_difference']=rmse_rows(torch.zeros_like(target),target,valid)
            scores['by_date']={}
            dates=pair_dates(dated)
            for day in sorted(set(dates)):
                mask=torch.tensor([v==day for v in dates])
                ix=pairs[mask].flatten()
                scores['by_date'][day]=dict(direct=rmse_rows(direct[ix],b.physics_future[ix],b.low_valid[ix]),
                    paired_difference=rmse_rows(estimates[mask],target[mask],valid[mask]))
    return scores


def train_one(spec):
    out,seed,arm=spec
    path=out/f'{arm}_seed{seed}'
    path.mkdir(parents=True,exist_ok=False)
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    teacher,star,dated,original=load_data()
    model=SailJEPA(CONFIG)
    is_jepa=arm=='jepa'
    if not is_jepa:
        model.low_predictor.posterior.requires_grad_(False)
    n_params=sum(p.numel() for p in model.parameters() if p.requires_grad)
    n_online=sum(p.numel() for k,p in model.named_parameters() if k.startswith(('encoder.','low_predictor.','physics_probe.')) and 'posterior' not in k)
    init=sha256(b''.join(p.detach().numpy().tobytes() for p in model.parameters())).hexdigest()
    scale=star.physics_future.flatten(0,1).std(dim=0).maximum(torch.tensor(CHANNEL_FLOORS))
    weights=torch.tensor(CHANNEL_WEIGHTS)
    assert torch.allclose(scale,torch.tensor(original['normalization']['scales']))
    source_hashes={k:sha(Path(k)) for k in SOURCES}
    protocol=dict(seed=seed,arm=arm,init_sha256=init,config=asdict(CONFIG),sources=source_hashes,
            torch_version=str(torch.__version__),numpy_version=np.__version__,threads=1,
            training_parameters=n_params,deployment_parameters_including_scale_rows=n_online,
            objectives=('Original full latent, physical, subgoal and regularization losses.' if is_jepa else
              'Only direct smooth L1 current/future physical and subgoal labels. No EMA updates, latent target, KL, embedding loss, latent regularizer or variance supervision.'),
            caution='Use mean-only scores in both matched arms. Stored scale-only rows of the supervised model have no uncertainty supervision. Target and posterior modules are unused in supervised checkpoints for compatibility.',
            stages=STAGES,batch_size=BATCH,weight_decay=.0001,optimizer='AdamW reset between stages',gradient_clip=1.,
            teacher_sampling='Uniform with replacement from 1280 archived windows.',
            multiday_sampling='16 archived training-star windows plus 8 paired dated contexts, two branches each. 0.35 base objective plus 2x robust physical objective, no action contrast.',
            validation='Step 1 and every 100. At each stage select by mean direct and anchored weighted scaled MSE plus 0.05 archive subgoal scaled MSE. Stage 1 archive validation only. Stage 2 archive and dated validation weighted equally. Stage 1 differs from original latent selection. No test score used.',
            cache_sha256=dict(archive=original['archived_tactical_cache_sha256'],multiday=original['augmented_data_sha256']),
            weather_dates=original['weather_archive_dates'],scales=scale.tolist(),weights=weights.tolist())
    write_json(path/'protocol.json',protocol)
    chosen={}
    for phase,steps,lr in STAGES:
        target=path/f'{phase}.pt'
        opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=lr,weight_decay=1e-4)
        src_rng=np.random.default_rng(seed)
        extra_rng=np.random.default_rng(seed+1)
        pair_index=pair_rows(dated['train']['pair_index'])
        valid={'archive':teacher['validation']}
        if phase=='multiday':
            valid['dated']=dated['validation']['batch']
        best=float('inf')
        history=[]
        ts=time.perf_counter()
        draw_hash=sha256()
        for step in range(1,steps+1):
            model.train()
            if phase=='teacher':
                ix=torch.from_numpy(src_rng.integers(len(teacher['train'].actions),size=BATCH))
                batch=map_batch(lambda x:x[ix],teacher['train'])
            else:
                batch=sample_batch(star,dated['train']['batch'],src_rng,extra_rng,BATCH//2,pair_index)
            for tensor in (batch.actions,batch.physics_future,batch.tactical_subgoal):
                draw_hash.update(tensor.numpy().tobytes())
            loss=model.loss(batch)[0] if is_jepa else supervised_loss(model,batch)
            if phase=='multiday':
                aux,_=physical_objective(model,batch,scale,weights,BATCH//2,False)
                loss=.35*loss+2*aux
            if not torch.isfinite(loss):
                raise ValueError('Non-finite objective')
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step()
            if is_jepa:
                model.update_target_encoder()
            if step==1 or step%100==0 or step==steps:
                stats=validation(model,valid,scale,weights)
                history.append(dict(step=step,loss=float(loss.detach()),validation=stats,
                                    seconds=time.perf_counter()-ts))
                if stats['selection_score']<best:
                    best=stats['selection_score']
                    atomic_save(dict(config=asdict(CONFIG),state_dict=model.state_dict(),seed=seed,arm=arm,
                        model_source_sha256=source_hashes['world/sail_jepa.py'],selected_step=step,
                        protocol_sha256=sha(path/'protocol.json'),validation=stats),target)
                write_json(path/f'{phase}.json',history)
                print(f'{arm} {seed} {phase} {step}/{steps} val={stats["selection_score"]:.5f} best={best:.5f} elapsed={history[-1]["seconds"]:.1f}s',flush=True)
        ckpt=load_saved(target)
        chosen[phase]=dict(step=ckpt['selected_step'],score=best,minibatches_sha256=draw_hash.hexdigest())
        model.load_state_dict(ckpt['state_dict'])
    atomic_save(ckpt,path/'model.pt')
    metrics=test_results(model,teacher['test'],dated['test'])
    summary=dict(arm=arm,seed=seed,init_sha256=init,selection=chosen,sha256=sha(path/'model.pt'),metrics=metrics)
    write_json(path/'heldout.json',summary)
    return summary


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output',type=Path,default=ROOT)
    parser.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    parser.add_argument('--workers',type=int,default=3)
    args=parser.parse_args()
    args.output.mkdir(parents=True,exist_ok=True)
    jobs=[(args.output,seed,arm) for seed in args.seeds for arm in ('supervised','jepa')]
    with ProcessPoolExecutor(args.workers,mp_context=mp.get_context('spawn')) as pool:
        rows=list(pool.map(train_one,jobs))
    for a,b in zip(rows[::2],rows[1::2]):
        assert a['seed']==b['seed'] and a['init_sha256']==b['init_sha256']
        for k in ('teacher','multiday'):
            assert a['selection'][k]['minibatches_sha256']==b['selection'][k]['minibatches_sha256']
    aggregate={}
    for arm in ('supervised','jepa'):
        arm_rows=[r for r in rows if r['arm']==arm]
        values={}
        for task in ('direct','paired_difference'):
            table=[(r['metrics']['heldout_dates']['direct'] if task=='direct' else r['metrics'][task])[3] for r in arm_rows]
            values[task]={k:dict(mean=float(np.mean([row[k] for row in table])),seeds=[row[k] for row in table])
                          for k in ('position_m','heave_m','roll_deg','pitch_deg')}
        aggregate[arm]=values
    write_json(args.output/'comparison.json',dict(seeds=args.seeds,initialization_and_minibatches_matched=True,
        horizon_s=20,per_arm=aggregate,summary=[{k:v for k,v in row.items() if k!='metrics'} for row in rows]))

if __name__=='__main__':
    main()
