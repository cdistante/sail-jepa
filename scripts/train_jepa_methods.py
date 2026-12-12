"""Train compact JEPA adaptations on matched, trajectory-disjoint simulator data."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from world.jepa_methods import MODELS, raster, sigreg
from scripts.prepare_jepa_methods_data import ROOT, sha


class Sequences:
    def __init__(self, split):
        self.episodes = [dict(np.load(p)) for p in sorted((ROOT/'data').glob(split+'_*.npz'))]
        if not self.episodes:
            raise ValueError('Missing split '+split)

    def batch(self, rng, n=32, frames=33):
        states, environments, actions = [], [], []
        for _ in range(n):
            e = self.episodes[int(rng.integers(len(self.episodes)))]
            start = int(rng.integers(len(e['states'])-frames))
            states.append(e['states'][start:start+frames])
            environments.append(e['env'][start:start+frames])
            actions.append(e['actions'][start:start+frames-1])
        s, e, a = map(lambda x: torch.from_numpy(np.array(x)), (states, environments, actions))
        # A fixed random local origin preserves motion while preventing a shortcut
        # in which every current-frame position is always exactly zero.
        anchor = s[:, 15, :2]+torch.from_numpy(rng.uniform(-48, 48, size=(n, 2)).astype(np.float32))
        local = s.clone()
        local[:, :, :2] -= anchor[:, None]
        return raster(local, e, torch.zeros(n, 2)), a, local


def objective(model, arm, batch, stage):
    images, actions, _ = batch
    if arm == 'lewam':
        # Train the same 20..40s remaining horizons used by the chunked planner.
        # History is at t-2,t; clean controls act at t,t+1, target is t+2.
        z = model.encoder(images[:, 13:26])
        history, target = z[:, [0, 2]], z[:, 4]
        remaining = torch.randint(4, 9, (len(z),), device=z.device)
        goal = z[torch.arange(len(z), device=z.device), remaining+2]
        a = actions[:, 15:19]
        noise, time = torch.randn_like(a), torch.rand(len(a), device=a.device)
        noisy = (1-time[:, None, None])*noise+time[:, None, None]*a
        pred, velocity = model(history, a[:, :2], noisy, goal, time, remaining.float()/8)
        dyn, flow, reg = F.mse_loss(pred, target), F.mse_loss(velocity, a-noise), sigreg(z)
        return dyn+flow+.04*reg, dict(dynamics=dyn, flow=flow, sigreg=reg)
    if arm == 'levjepa':
        if stage == 'pretrain':
            return model.pretrain_loss(images[:, :16])
        with torch.no_grad():
            z = torch.stack([model.encode(images[:, j:j+16]) for j in range(3)], 1)
        pred = model.predict(z[:, :-1], actions[:, 15:17])
        loss = F.mse_loss(pred, z[:, 1:])
        inv = F.mse_loss(model.inverse(torch.cat((z[:, :-1], z[:, 1:]), -1)), actions[:, 15:17])
        return loss+inv, dict(dynamics=loss, inverse=inv)
    # Identical local observations/actions; H upper levels see twice the stride.
    return model.loss(images[:, 15:24], actions[:, 15:23])


def train(arm, steps, batch_size):
    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = MODELS[arm]()
    trainset, valset = Sequences('train'), Sequences('validation')
    val = valset.batch(np.random.default_rng(20261207), 64)
    rng = np.random.default_rng(42)
    dest = ROOT/'models'/arm
    dest.mkdir(parents=True, exist_ok=True)
    stages = ['pretrain', 'dynamics'] if arm == 'levjepa' else ['joint']
    log, began = [], perf_counter()
    for stage in stages:
        if stage == 'dynamics':
            model.encoder.requires_grad_(False)
            model.projector.requires_grad_(False)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
        best, best_state = float('inf'), None
        for step in range(steps):
            model.train(stage != 'dynamics')
            lr = 3e-4*min(1., (step+1)/50)*(.1+.9*(1+np.cos(np.pi*step/steps))/2)
            for group in optimizer.param_groups:
                group['lr'] = lr
            loss, metrics = objective(model, arm, trainset.batch(rng, batch_size), stage)
            if not torch.isfinite(loss):
                raise ValueError('Non-finite training loss')
            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if (step+1) % 100 == 0 or step == steps-1:
                model.eval()
                with torch.random.fork_rng(), torch.no_grad():
                    torch.manual_seed(12345)
                    value, vm = objective(model, arm, val, stage)
                entry = dict(stage=stage, step=step+1, train_loss=float(loss.detach()), validation_loss=float(value),
                             validation={k:float(v) for k,v in vm.items()}, seconds=perf_counter()-began)
                log.append(entry)
                if float(value) < best:
                    best = float(value)
                    best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
                (dest/'training.json').write_text(json.dumps(log, indent=2)+'\n')
                print(arm, stage, step+1, round(float(value), 5), flush=True)
        model.load_state_dict(best_state)
    checkpoint = dict(arm=arm, model=model.state_dict(), seed=42, steps_per_stage=steps, batch_size=batch_size,
                      manifest_sha256=sha(ROOT/'data/manifest.json'), source_sha256=sha('world/jepa_methods.py'),
                      adaptation='Compact maritime raster model; validation-selected; no real camera/boat data',
                      validation=log, training_seconds=perf_counter()-began)
    torch.save(checkpoint, dest/'model.pt')
    return model


def encode_sequence(model, arm, images):
    if arm == 'levjepa':
        return torch.stack([model.encode(images[:, j:j+16]) for j in range(9)], 1)
    return model.encoder(images[:, 15:24])


def probe(arm):
    saved = torch.load(ROOT/'models'/arm/'model.pt', weights_only=False)
    model = MODELS[arm]()
    model.load_state_dict(saved['model'])
    model.eval()
    def sample(split, count, seed):
        rng = np.random.default_rng(seed)
        data = Sequences(split)
        zs, ys, predictions, acts = [], [], [], []
        with torch.no_grad():
            for _ in range(count):
                images, a, s = data.batch(rng, 32)
                z = encode_sequence(model, arm, images)
                y = torch.cat((s[:, 15:24, :2]/128,
                               s[:, 15:24, 5:6].sin(), s[:, 15:24, 5:6].cos(),
                               s[:, 15:24, 6:8]), -1)
                if arm == 'lewam':
                    h = model.encoder(images[:, [13, 15]])
                    for j in range(0, 4, 2):
                        p = model.transition(h, a[:, 15+j:17+j])
                        h = torch.stack((h[:, -1], p), 1)
                else:
                    p = z[:, 0]
                    for j in range(4):
                        p = model.predict(p, a[:, 15+j])
                zs.append(z); ys.append(y); predictions.append(p); acts.append(a[:, 15])
        return tuple(torch.cat(v).numpy() for v in (zs, ys, predictions, acts))
    train_z, train_y, _, _ = sample('train', 32, 800)
    z, y, pred, _ = sample('test', 16, 801)
    X = train_z.reshape(-1, train_z.shape[-1]).astype(np.float64)
    Y = train_y.reshape(-1, 6).astype(np.float64)
    X = np.c_[X, np.ones(len(X))]
    weights = np.linalg.solve(X.T@X+np.eye(X.shape[1])*.1, X.T@Y)
    def decode(v):
        return np.c_[v, np.ones(len(v))]@weights
    scale = np.array([128, 128, 1, 1, 1, 1])
    def errors(v):
        mse = ((v-y[:, 4])*scale)**2
        return dict(position_rmse_m=float(np.sqrt(mse[:, :2].sum(1).mean())),
                    heading_vector_mse=float(mse[:, 2:4].mean()), velocity_rmse_mps=float(np.sqrt(mse[:, 4:].mean())))
    eigen = np.linalg.eigvalsh(np.cov(z[:, 0].T)).clip(1e-12)
    prob = eigen/eigen.sum()
    result = dict(arm=arm, horizon_seconds=20, test_windows=len(z),
                  test_split='Behaviour-disjoint development probe on the training route; inspected during input-design debugging, not an untouched test',
                  learned=errors(decode(pred)), latent_persistence=errors(decode(z[:, 0])),
                  observed_future_encoder=errors(decode(z[:, 4])),
                  physical_persistence=errors(y[:, 0]),
                  latent_prediction_mse=float(np.mean((pred-z[:, 4])**2)),
                  latent_persistence_mse=float(np.mean((z[:, 0]-z[:, 4])**2)),
                  effective_rank=float(np.exp(-(prob*np.log(prob)).sum())),
                  mean_latent_std=float(z[:, 0].std(0).mean()),
                  parameters=sum(p.numel() for p in model.parameters()), checkpoint_sha256=sha(ROOT/'models'/arm/'model.pt'))
    (ROOT/'models'/arm/'probe.json').write_text(json.dumps(result, indent=2)+'\n')
    print(json.dumps(result), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--steps', type=int, default=1500)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--probe-only', action='store_true')
    args = parser.parse_args()
    torch.set_num_threads(1)
    for arm in args.arms:
        if not args.probe_only:
            train(arm, args.steps, args.batch_size)
        probe(arm)
