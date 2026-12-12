"""Route-balanced training with physical-state anchoring and 40 s rollouts."""
import argparse
import json
from pathlib import Path
from time import perf_counter
import numpy as np
import torch
from torch.nn import functional as F
from world.jepa_methods import MODELS, raster, sigreg
from world.jepa_route_methods import build_model, physical_targets
from scripts.prepare_jepa_route_data import ROOT, sha
from scripts.benchmark_greybox_routes import write_json
from scripts.train_jepa_methods import objective as original_objective


class Sequences:
    def __init__(self, split):
        manifest = json.loads((ROOT/'data/manifest.json').read_text())
        self.episodes = []
        for item in manifest['sources']:
            if item['split'] != split:
                continue
            assert sha(item['output']) == item['output_sha256']
            data = dict(np.load(item['output']))
            # Starts identify full 33-frame windows; no trajectory boundaries.
            starts = np.arange(len(data['states'])-33)
            x = data['states'][starts+15]
            data['strata'] = [starts[(x[:, 6] < .05)], starts[(abs(x[:, 11]) > .02)], starts]
            self.episodes.append(data)
        assert self.episodes

    def batch(self, rng, n=32):
        states, environments, actions = [], [], []
        for _ in range(n):
            episode = self.episodes[int(rng.integers(len(self.episodes)))]
            stratum = episode['strata'][int(rng.choice(3, p=[.2, .2, .6]))]
            if not len(stratum):
                stratum = episode['strata'][2]
            start = int(rng.choice(stratum))
            states.append(episode['states'][start:start+33])
            environments.append(episode['env'][start:start+33])
            actions.append(episode['actions'][start:start+32])
        s, e, a = map(lambda value: torch.from_numpy(np.array(value)), (states, environments, actions))
        origin = s[:, 15, :2]+torch.from_numpy(rng.uniform(-32, 32, (n, 2)).astype(np.float32))
        s[:, :, :2] -= origin[:, None]
        return raster(s, e, torch.zeros(n, 2)), a, s


def encode_sequence(model, arm, images):
    if arm == 'levjepa':
        b = len(images)
        clips = torch.stack([images[:, j:j+16] for j in range(9)], 1)
        return model.encode(clips.flatten(0, 1)).reshape(b, 9, -1)
    return model.encoder(images[:, 15:24])


def objective(model, arm, batch, stage):
    images, actions, states = batch
    if stage == 'pretrain':
        base, metrics = model.pretrain_loss(images[:, :16])
        # Full-view anchoring preserves the current physical state; the original
        # 95%-drop global/local JEPA objective remains in the same update.
        z = model.encode(images[:, :16])
        anchor = F.mse_loss(model.physical_readout(z), physical_targets(states[:, 15]))
        return base+5*anchor, dict(metrics, physical_anchor=anchor)
    if arm == 'levjepa':
        with torch.no_grad():
            z = encode_sequence(model, arm, images)
        one = F.mse_loss(model.predict(z[:, :-1], actions[:, 15:23]), z[:, 1:])
        inverse = F.mse_loss(model.inverse(torch.cat((z[:, :-1], z[:, 1:]), -1)), actions[:, 15:23])
        base, metrics = one+inverse, dict(dynamics=one, inverse=inverse)
    else:
        base, metrics = original_objective(model, arm, batch, stage)
        z = encode_sequence(model, arm, images)
    targets = physical_targets(states[:, 15:24])
    anchor = F.mse_loss(model.physical_readout(z), targets)
    predictions, indices = [], []
    if arm == 'lewam':
        history = model.encoder(images[:, [13, 15]])
        for j in range(0, 8, 2):
            p = model.transition(history, actions[:, 15+j:17+j])
            history = torch.stack((history[:, -1], p), 1)
            predictions.append(p); indices.append(j+2)
    else:
        p = z[:, 0]
        for j in range(8):
            p = model.predict(p, actions[:, 15+j])
            predictions.append(p); indices.append(j+1)
    prediction = torch.stack(predictions, 1)
    multistep = F.mse_loss(prediction, z[:, indices])
    physical = F.mse_loss(model.physical_readout(prediction), targets[:, indices])
    total = base+5*anchor+multistep+5*physical
    metrics.update(physical_anchor=anchor, multistep=multistep, physical_forecast=physical)
    if arm == 'h_jepa':
        p = model.upper_encoder(z[:, 0]); upper_predictions = []
        for j in range(0, 8, 2):
            macro = model.action_encoder(actions[:, 15+j:17+j].flatten(1))
            p = model.upper_predictor(p, macro)
            upper_predictions.append(p)
        upper = F.mse_loss(torch.stack(upper_predictions, 1), model.upper_encoder(z[:, 2::2]))
        metrics['upper_multistep'] = upper
        total = total+upper
    return total, metrics


def train(arm, steps, batch_size):
    torch.manual_seed(42); torch.set_num_threads(1)
    model = build_model(arm)
    trainset, valset = Sequences('train'), Sequences('validation')
    rng = np.random.default_rng(42)
    val = [valset.batch(np.random.default_rng(seed), 32) for seed in (310, 311, 312, 313)]
    dest = ROOT/'models'/arm; dest.mkdir(parents=True, exist_ok=True)
    stages = ['pretrain', 'dynamics'] if arm == 'levjepa' else ['joint']
    logs, started = [], perf_counter()
    for stage in stages:
        if stage == 'dynamics':
            model.encoder.requires_grad_(False); model.projector.requires_grad_(False)
        optimizer = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=3e-4, weight_decay=1e-4)
        best, best_state = float('inf'), None
        for step in range(steps):
            model.train(stage != 'dynamics')
            lr = 3e-4*min(1., (step+1)/100)*(.1+.9*(1+np.cos(np.pi*step/steps))/2)
            for group in optimizer.param_groups: group['lr'] = lr
            loss, metrics = objective(model, arm, trainset.batch(rng, batch_size), stage)
            assert torch.isfinite(loss)
            optimizer.zero_grad(); loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.)
            optimizer.step()
            if (step+1) % 250 == 0 or step == steps-1:
                model.eval()
                with torch.random.fork_rng(), torch.no_grad():
                    torch.manual_seed(12345)
                    measurements = [objective(model, arm, b, stage) for b in val]
                value = float(torch.stack([v for v, _ in measurements]).mean())
                vm = {k:float(torch.stack([m[k] for _, m in measurements]).mean()) for k in measurements[0][1]}
                entry = dict(stage=stage, step=step+1, train_loss=float(loss.detach()), validation_loss=value,
                             validation=vm, seconds=perf_counter()-started)
                logs.append(entry); write_json(dest/'training.json', logs)
                if value < best:
                    best = value; best_state = {k:v.detach().clone() for k,v in model.state_dict().items()}
                print(arm, stage, step+1, round(value, 6), flush=True)
        model.load_state_dict(best_state)
    torch.save(dict(arm=arm, model=model.state_dict(), seed=42, steps_per_stage=steps, batch_size=batch_size,
        manifest_sha256=sha(ROOT/'data/manifest.json'), source_sha256=sha('world/jepa_methods.py'),
        route_source_sha256=sha('world/jepa_route_methods.py'), trainer_sha256=sha(__file__),
        validation=logs, training_seconds=perf_counter()-started), dest/'model.pt')
    if arm == 'h_jepa':
        pairs = []
        for episode in trainset.episodes:
            a = episode['actions']; count = (len(a)-1)//2*2
            pairs.append(a[:count].reshape(-1, 4)[::max(1, count//8000)])
        with torch.no_grad(): macro = model.action_encoder(torch.from_numpy(np.concatenate(pairs)))
        torch.save(dict(lo=torch.quantile(macro, .02, dim=0), hi=torch.quantile(macro, .98, dim=0),
                        mean=macro.mean(0), std=macro.std(0).clamp_min(.01)), dest/'macro_prior.pt')


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--arms', nargs='+', choices=MODELS, default=list(MODELS))
    parser.add_argument('--steps', type=int, default=6000)
    parser.add_argument('--batch-size', type=int, default=32)
    args = parser.parse_args()
    for arm in args.arms: train(arm, args.steps, args.batch_size)
