"""Fit the causal residual pilot. A comparison group and its nine branches are indivisible."""
from __future__ import annotations
from dataclasses import asdict
from pathlib import Path
import argparse, hashlib, json, time
import numpy as np
import torch
from world.sail_jepa_v2 import SailJEPAV2,V2Batch,V2Config
from world.sail_jepa_data import ROUTE_SPLIT
from scripts.prepare_sail_jepa_star_archive_days import DAYS
from scripts.benchmark_greybox_routes import write_json

ROOT=Path("runs/sail-v2-20261219")
VARIANTS={'jepa':{},'supervised':{'use_jepa':False},'no_imu':{'use_imu':False},
          'no_ranking':{'use_ranking':False},'no_film':{'use_film':False},'absolute':{'use_residual':False}}
SPLITS=('train','validation','test')
def verify(ok,reason):
    if not ok: raise ValueError(reason)
def digest(path):
    with open(path,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def sha_model(model):
    h=hashlib.sha256()
    for k,t in sorted(model.state_dict().items()):h.update(k.encode());h.update(t.detach().cpu().contiguous().numpy().tobytes())
    return h.hexdigest()
def read_split(folder,split):
    file=folder/f'{split}.npz'
    with np.load(file,allow_pickle=False) as data:
        raw={k:data[k] for k in data.files}
    return raw

def forward_days():
    return dict(train=[day for day in DAYS['train'] if day<'2026-11-24'],
                validation=['2026-11-24'],test=list(DAYS['test']))

def create_forward_subset(source,dest):
    """Fixed chronological sensitivity analysis, with the original test groups intact."""
    verify(source.resolve()!=dest.resolve(),'Cannot change the parent study')
    inv=check_splits(source)
    design=forward_days()
    verify(max(design['train'])<min(design['validation']) and
           max(design['validation'])<min(design['test']), 'Overlapping dates')
    dest.mkdir(parents=True,exist_ok=True)
    for split in SPLITS:
        raw=read_split(source,split)
        path=dest/f'{split}.npz'
        if split=='test':
            path.write_bytes((source/'test.npz').read_bytes())
        else:
            keep=np.isin(raw['day'],design[split])
            np.savez_compressed(path,**{k:v[keep] for k,v in raw.items()})
    write_json(dest/'chronological.json',dict(dates=design,parent_inventory=inv))

def check_splits(folder):
    expected_days=DAYS
    if (folder/'chronological.json').exists():
        expected_days=forward_days()
        mark=json.loads((folder/'chronological.json').read_text())
        verify(mark['dates']==expected_days and mark['parent_inventory']['test']['sha256']==digest(folder/'test.npz'),
               'Chronological protocol or test mismatch')
    observed=set(); ids=set(); result={}
    for split in SPLITS:
        raw=read_split(folder,split)
        n=len(raw['commands'])
        routes=[Path(str(s)).stem for s in raw['route']]
        days=[str(s)[:10] for s in raw['day']]
        verify(len(routes)==len(days)==n and n>0,'Missing split metadata')
        verify(set(routes)==set(ROUTE_SPLIT[split]) and set(days)==set(expected_days[split]),f'Unexpected {split} routes/dates')
        verify(set(zip(routes,days))=={(r,d) for r in ROUTE_SPLIT[split] for d in expected_days[split]},'Missing route and date combination')
        verify(raw['commands'].shape==(n,9,2) and raw['imu'].shape==(n,150,6),'Mismatched command or IMU axis')
        verify(np.max(abs(raw['commands']))<=np.deg2rad(15)+1.e-6,'Invalid command')
        for k in ('nominal','target','cost','nominal_cost','commands','direction','previous','imu','telemetry','weather','bathymetry','route_context','future_telemetry'):
            verify(np.isfinite(raw[k]).all(),f'Nonfinite {split} {k}')
        for j in range(n):
            key=hashlib.sha256(raw['telemetry'][j].tobytes()+raw['imu'][j].tobytes()).hexdigest()
            verify(key not in observed,'Duplicate sensor history')
            observed.add(key)
            if 'group_id' in raw:
                group=str(raw['group_id'][j]);verify(group not in ids,'Duplicate branch group ID');ids.add(group)
        result[split]=dict(n_groups=n,branches=n*9,within_state_pairs=n*36,routes=sorted(set(routes)),
                           dates=sorted(set(days)),tactical_n=int(raw['tactical_valid'].sum()),sha256=digest(folder/f'{split}.npz'))
    return result
def load_model(path,device='cpu'):
    book=torch.load(path,map_location='cpu',weights_only=True)
    model=SailJEPAV2(V2Config(**book['config']))
    model.load_state_dict(book['model'],strict=True)
    return model.eval().to(device)

def inputs(folder,split,device):
    return V2Batch.from_mapping(read_split(folder,split),device=device)
@torch.inference_mode()
def selection(model,b,scale):
    model.eval()
    pred=model(b)
    err=((pred.mean-b.target)/scale).square().mean().sqrt()
    i,j=torch.triu_indices(9,9,1,device=scale.device)
    gap=b.cost[:,i]-b.cost[:,j]
    diff=pred.scores[:,i]-pred.scores[:,j]
    concord=torch.where(diff.abs()<=1.e-6,.5,(gap*diff>0).float())[gap.abs()>1.e-6].mean()
    return float((err+.5*(1.-concord)).cpu())
def train(variant,seed,device,folder,output,epochs,batch_size,inventory):
    torch.manual_seed(seed)
    kw=VARIANTS[variant]
    model=SailJEPAV2(V2Config(**kw))
    initial=sha_model(model)
    b=inputs(folder,'train',device)
    val=inputs(folder,'validation',device)
    model.to(device).train()
    model.fit_normalizers(b,split='train')
    scale=(b.target-b.nominal).square().mean((0,1)).sqrt().clamp_min(.005)
    opt=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=.0008,weight_decay=.001)
    schedule=torch.optim.lr_scheduler.CosineAnnealingLR(opt,epochs,eta_min=.00008)
    rng=np.random.default_rng(seed)
    order=hashlib.sha256()
    ou=output/f'{variant}_{seed}'
    ou.mkdir(parents=True,exist_ok=True)
    best=float('inf');data=[];start=time.monotonic()
    for epoch in range(1,epochs+1):
        model.train(); permutation=rng.permutation(len(b));order.update(permutation.tobytes())
        losses=[]
        for idx in np.array_split(permutation, int(np.ceil(len(b)/batch_size))):
            small=b.index(torch.tensor(idx,device=device))
            opt.zero_grad(set_to_none=True)
            loss,metrics=model.loss(small)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
            opt.step();model.update_target_encoder()
            losses.append(torch.stack([loss.detach(),*(x.detach() for x in metrics.values())]))
        schedule.step()
        if epoch==1 or epoch%4==0 or epoch==epochs:
            score=selection(model,val,scale)
            verify(np.isfinite(score),f'{variant} validation diverged')
            values=torch.stack(losses).mean(0).cpu().tolist()
            data.append(dict(epoch=epoch,selection=score,**dict(zip(['loss',*metrics],values))))
            if score<best:
                best=score;best_epoch=epoch
                torch.save(dict(model=model.state_dict(),config=asdict(model.config),variant=variant,seed=seed,epoch=epoch,
                                validation_score=score,training_sha256=inventory['train']['sha256']),ou/'best.tmp')
                (ou/'best.tmp').replace(ou/'best.pt')
    receipt=dict(variant=variant,seed=seed,epochs=epochs,batch_size=batch_size,device=device,
                 minibatch_sha256=order.hexdigest(),initial_sha256=initial,selected_epoch=best_epoch,validation_score=best,
                 seconds=time.monotonic()-start,trained_sha256=digest(ou/'best.pt'),history=data)
    write_json(ou/'fit.json',receipt)
    print(variant,seed,'best',best_epoch,'val',round(best,5),'wall',round(receipt['seconds'],1),flush=True)
    return {k:v for k,v in receipt.items() if k!='history'}
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root',type=Path,default=ROOT)
    parser.add_argument('--device',choices=('cpu','cuda'),default='cpu')
    parser.add_argument('--epochs',type=int,default=48)
    parser.add_argument('--batch-size',type=int,default=24)
    parser.add_argument('--forward-from',type=Path,help='Parent study for the fixed 19–23 Nov training sensitivity analysis')
    args=parser.parse_args()
    if args.forward_from:
        create_forward_subset(args.forward_from/'data',args.root/'data')
    torch.set_num_threads(1)
    if args.device=='cuda':
        verify(torch.cuda.is_available(),'Requested CUDA is unavailable')
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
        torch.backends.cuda.matmul.allow_tf32=False
    inv=check_splits(args.root/'data')
    out=args.root/'training';out.mkdir(parents=True,exist_ok=True)
    arms=[(v,s) for s in (42,43,44) for v in VARIANTS if s==42 or v in ('jepa','supervised')]
    design=dict(validation_rule='Minimize standardised four-stage physical RMSE + 0.5 * (1 - within-group agreement). Scales use training residuals only.',
                variants=VARIANTS,arms=arms,inventory=inv,epochs=args.epochs,batch_size=args.batch_size,
                sources={str(p):digest(p) for p in (Path(__file__),Path('world/sail_jepa_v2.py'),Path('world/sail_jepa.py'),Path('scripts/sail_v2_data.py'),Path('scripts/prepare_sail_v2.py'))})
    write_json(out/'design.json',design)
    records=[]
    for arm,seed in arms:
        rec=train(arm,seed,args.device,args.root/'data',out,args.epochs,args.batch_size,inv)
        records.append(rec)
        write_json(out/'runs.json',records)
    for seed in (42,43,44):
        couple=[r for r in records if r['seed']==seed and r['variant'] in ('jepa','supervised')]
        for k in ('minibatch_sha256','initial_sha256'):verify(len({r[k] for r in couple})==1,'Mismatched comparison '+k)
    verify(inv==check_splits(args.root/'data'),'Data mutated during training')
    write_json(out/'fit_verified.json',dict(complete=True,torch=str(torch.__version__),runs=records,design_sha256=digest(out/'design.json')))
if __name__=='__main__':main()
