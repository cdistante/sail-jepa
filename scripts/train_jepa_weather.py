"""Matched archive-weather / diverse-weather JEPA training and residual fitting."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from scripts.benchmark_greybox_routes import sha, write_json
from scripts.prepare_jepa_weather import ROOT
from scripts.train_jepa_routes import objective
from world.jepa_route_methods import build_model
from world.jepa_methods import MODELS, raster
from world.jepa_dynamics import context_latent, fit_head, predict_head


class Windows:
    def __init__(self, split, weather='diverse'):
        manifest=json.loads((ROOT/'data/manifest.json').read_text())
        sources=[r for r in manifest['sources'] if r['split']==split and r['unaugmented']==(weather=='archive' and split=='train')]
        assert sources
        for r in sources: assert sha(r['path'])==r['sha256']
        parts=[dict(np.load(r['path'])) for r in sources]
        self.data={k:np.concatenate([d[k] for d in parts]) for k in parts[0]}

    def batch(self,rng,n=32,indices=None,augment=True):
        indices=rng.integers(len(self.data['states']),size=n) if indices is None else indices
        s=torch.from_numpy(self.data['states'][indices].copy())
        e=torch.from_numpy(self.data['env'][indices].copy())
        a=torch.from_numpy(self.data['actions'][indices,:32].copy())
        anchor=s[:,15,:2].clone()
        if augment: anchor+=torch.from_numpy(rng.uniform(-32,32,anchor.shape).astype(np.float32))
        s[:,:,:2]-=anchor[:,None]
        return raster(s,e,torch.zeros(len(s),2)),a,s


def latent_dataset(model,arm,data):
    values=[]
    with torch.no_grad():
        for start in range(0,len(data.data['states']),32):
            batch=data.batch(np.random.default_rng(1),indices=np.arange(start,min(start+32,len(data.data['states']))),augment=False)
            values.append(context_latent(model,arm,batch[0]).numpy())
    return np.concatenate(values)


def train(job):
    arm,weather,steps=job
    dest=ROOT/'models'/f'{arm}_{weather}';dest.mkdir(parents=True,exist_ok=True)
    if (dest/'head.json').exists():return json.loads((dest/'head.json').read_text())['summary']
    torch.manual_seed(42);torch.set_num_threads(1)
    model=build_model(arm)
    trainset,valset=Windows('train',weather),Windows('validation')
    rng=np.random.default_rng(42)
    validation=[valset.batch(np.random.default_rng(s),32) for s in (310,311)]
    logs=[];began=perf_counter()
    for stage in (['pretrain','dynamics'] if arm=='levjepa' else ['joint']):
        if stage=='dynamics':model.encoder.requires_grad_(False);model.projector.requires_grad_(False)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad],lr=3e-4,weight_decay=1e-4)
        best,best_state=float('inf'),None
        for step in range(steps):
            model.train(stage!='dynamics')
            lr=3e-4*min(1.,(step+1)/100)*(.1+.9*(1+np.cos(np.pi*step/steps))/2)
            for group in optimizer.param_groups:group['lr']=lr
            loss,_=objective(model,arm,trainset.batch(rng),stage)
            assert torch.isfinite(loss)
            optimizer.zero_grad();loss.backward();torch.nn.utils.clip_grad_norm_(model.parameters(),1.);optimizer.step()
            if (step+1)%250==0 or step==steps-1:
                model.eval()
                with torch.random.fork_rng(),torch.no_grad():
                    torch.manual_seed(12345)
                    score=float(torch.stack([objective(model,arm,b,stage)[0] for b in validation]).mean())
                logs.append(dict(stage=stage,step=step+1,validation_loss=score,seconds=perf_counter()-began))
                write_json(dest/'training.json',logs)
                if score<best:best=score;best_state={k:v.detach().clone() for k,v in model.state_dict().items()}
                print(arm,weather,stage,step+1,score,flush=True)
        model.load_state_dict(best_state)
    model.eval().requires_grad_(False)
    torch.save(dict(arm=arm,weather=weather,model=model.state_dict(),seed=42,steps=steps,
        manifest_sha256=sha(ROOT/'data/manifest.json'),trainer_sha256=sha(__file__),training_seconds=perf_counter()-began),dest/'model.pt')
    z=latent_dataset(model,arm,trainset)
    b=trainset.data['basis'][:,15];y=trainset.data['residual_loads'][:,15]
    head=fit_head(z,b,y)
    # The null model has the same physical bases and labels, without any latent.
    calibration=(b*y).sum(0)/(b*b).sum(0)
    weights=np.array(head['weights'])
    rounded=np.round(weights,6)
    candidate=dict(head,weights=rounded.tolist())
    metrics={}
    for split,data in [('train',trainset),('validation',valset)]:
        latent=z if split=='train' else latent_dataset(model,arm,data)
        basis=data.data['basis'][:,15];target=data.data['residual_loads'][:,15]
        pred=basis*predict_head(head,latent);simple=basis*calibration
        distilled=basis*predict_head(candidate,latent)
        metrics[split]=dict(nominal_rmse=np.sqrt(np.mean(target**2,0)).tolist(),
            jepa_rmse=np.sqrt(np.mean((pred-target)**2,0)).tolist(),
            calibration_rmse=np.sqrt(np.mean((simple-target)**2,0)).tolist(),
            distillation_max_load_error=float(np.max(np.abs(distilled-pred))),
            coefficient_min=predict_head(head,latent).min(0).tolist(),coefficient_max=predict_head(head,latent).max(0).tolist())
    # Fixed pre-test precision rule: preserve residual loads within 1e-5 N/Nm.
    accepted=metrics['validation']['distillation_max_load_error']<=1e-5
    deployed=candidate if accepted else head
    constant=bool(np.all(np.array(deployed['weights'])[1:]==0))
    summary=dict(arm=arm,weather=weather,constant_after_validated_distillation=constant,
        coefficients=np.array(deployed['weights'])[0].tolist(),calibration=calibration.tolist(),
        context_max_abs_weight=float(abs(weights[1:]).max()),rounding_accepted=accepted)
    write_json(dest/'head.json',dict(raw=head,deployed=deployed,summary=summary,metrics=metrics,
        selection='Ridge 0.1 fixed in advance; unpenalized intercept. Round weights to 1e-6 only if validation max load error <=1e-5. No test selection.',
        architecture='JEPA context -> bounded nonnegative coefficients -> nominal surge/sway/yaw damping bases -> 6DOF loads inside each NMPC substep',
        basis_prior='Known damping functional forms; deliberately matched context-free baseline. Synthetic mismatch is in this family.'))
    return summary


def main():
    p=argparse.ArgumentParser();p.add_argument('--steps',type=int,default=2000);p.add_argument('--workers',type=int,default=4);p.add_argument('--arms',nargs='+',default=list(MODELS));args=p.parse_args()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        jobs=[(a,w,args.steps) for a in args.arms for w in ('diverse','archive')]
        for f in as_completed([pool.submit(train,j) for j in jobs]):print(json.dumps(f.result()),flush=True)


if __name__=='__main__':main()
