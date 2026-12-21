"""Fit independent tactical heads, seal validation choices, then evaluate once.

Run with python -m scripts.fit_tack_pairs --stage fit followed by --stage evaluate.
The default 'all' runs both in that order. Never mutates the base study. Both
branches are kept together. Displacement labels are used only by the loss,
validation, and post-seal evaluation. The predictor receives no route or date ID.
"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from scripts.train_sail_v2 import digest, load_model, verify
from world.sail_jepa import ObservationBatch
from world.paired_tack_model import ARMS, HORIZONS, VERSION, PairedTackHead, load_head, pair_loss, progress_gap


BASE = Path('runs/sail-v2-20261219')
ROOT = BASE / 'tack-pairs'
STUDY = BASE / 'study'
SEED = 42
EPOCHS = 72
BATCH = 64
EPS_M = 1.e-6
SPEED_GAP = .04
FEATURES = ('heading_rad', 'wind_from_rad', 'wind_ne', 'current_ne', 'yaw_rad')
PUBLIC = ('group_id', 'telemetry', 'weather', 'bathymetry', 'imu', 'direction', 'variant', 'route', 'day')
SOURCES = (Path('scripts/fit_tack_pairs.py'), Path('world/paired_tack_model.py'),
           Path('world/sail_jepa_v2.py'), Path('world/sail_jepa.py'), Path('scripts/train_sail_v2.py'))


def read(path):
    return json.loads(path.read_text())


def store(path, payload):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(payload, indent=2, allow_nan=False) + '\n')
    tmp.replace(path)


def encoder_path(study, arm):
    return study / 'training' / f'{arm}_{SEED}' / 'best.pt'


def design(root, study):
    """Fingerprint train and validation files only, without opening test data."""
    plan = read(root / 'data' / 'plan.json')
    base = study / 'training'
    old = read(base / 'design.json')
    seal = read(base / 'fit_verified.json')
    verify(seal['complete'] and seal['design_sha256'] == digest(base / 'design.json'), 'Unsealed study')
    for src in ('world/sail_jepa_v2.py', 'world/sail_jepa.py'):
        verify(old['sources'][src] == digest(src), 'Frozen encoder source mismatch')
    verify(plan['horizon_s'] == list(HORIZONS), 'Wrong displacement horizons')
    parents = {}
    for arm in ('jepa', 'supervised'):
        run, = (r for r in seal['runs'] if r['variant'] == arm and r['seed'] == SEED)
        path = encoder_path(study, arm)
        parents[arm] = digest(path)
        verify(parents[arm] == run['trained_sha256'], 'Changed frozen checkpoint')
        book = torch.load(path, weights_only=True, map_location='cpu')
        verify(book['variant'] == arm and book['seed'] == SEED and
               book['config']['use_jepa'] == (arm == 'jepa') and
               book['training_sha256'] == old['inventory']['train']['sha256'], 'Wrong encoder identity')
    splits = {}
    for split in ('train', 'validation'):
        parent = digest(study / 'data' / f'{split}.npz')
        verify(parent == plan['parent_npz_sha256'][split] == old['inventory'][split]['sha256'],
               'Parent observations changed')
        splits[split] = dict(parent_sha256=parent, pairs_sha256=digest(root / 'data' / f'{split}.npz'))
    return dict(seed=SEED, arms=list(ARMS), epochs=EPOCHS, minibatch=BATCH, threads=1,
                horizons_s=list(HORIZONS), torch=str(torch.__version__), splits=splits,
                parent_encoders=parents, parent_seal_sha256=digest(base / 'fit_verified.json'),
                plan_sha256=digest(root / 'data' / 'plan.json'),
                sources={str(s): digest(s) for s in SOURCES},
                inputs='Frozen context z if enabled, two global candidate headings, archived wind-from bearing, '
                       'wind and current NE vectors, measured yaw. No future measurements, outcome or phase.',
                masks='A group is used only if both continuations remain valid to 600 s.',
                loss='Mean velocity MSE + 0.5 x within-group velocity difference MSE + 0.02 x '
                     'Bradley-Terry loss above 0.04 m/s absolute true progress gap, temperature 0.10 m/s.',
                optimizer='AdamW, lr 0.0025 with cosine annealing to 0.0001, wd 0.002, gradient norm <= 1.',
                selection='Earliest minimum of the stated pair loss on validation. Every epoch is eligible.',
                calibration='Validation only at 600 s. Fraction correctly ordered among |true gap| >= 24 m. '
                            'Predicted ties within 1e-6 m get half credit. Gate requires n >= 30 and fraction >= 0.70.',
                test_plan='Evaluate sealed checkpoints once against paired held-out displacements, all and by '
                          'scenario. RMSE, agreement and regret concern along-goal projected travel.')


def arrays(path, keys):
    with np.load(path, allow_pickle=False) as archive:
        return {key: archive[key] for key in keys}


def group_data(root, study, split):
    """Load only allowed parent channels. No parent observations after decision time."""
    if split == 'test':
        check_seal(root, study)
    primary = arrays(study / 'data' / f'{split}.npz', PUBLIC)
    twin = arrays(root / 'data' / f'{split}.npz', (*FEATURES, 'group_id', 'valid', 'displacement_m'))
    n = len(primary['group_id'])
    verify(n == len(set(primary['group_id'])) and np.array_equal(primary['group_id'], twin['group_id']),
           'Tactical groups do not match the frozen parent order')
    verify(twin['valid'].dtype == np.bool_ and twin['valid'].shape == (n, 2), 'Invalid validity mask')
    verify(twin['displacement_m'].shape == (n, 2, 3, 2), 'Expect two 3-horizon paths per context')
    keep = twin['valid'].all(1)
    verify(keep.any(), 'No valid pair')
    for k in ('direction', 'telemetry', 'weather', 'bathymetry', 'imu'):
        verify(np.isfinite(primary[k][keep]).all(), 'Missing observation ' + k)
    np.testing.assert_allclose(np.linalg.norm(primary['direction'], axis=-1), 1., atol=1e-5)
    # Confirm that yaw equals the public final sensor reading with 2π wrap.
    np.testing.assert_allclose(np.sin(twin['yaw_rad']), primary['telemetry'][:, -1, 5], atol=2e-6)
    np.testing.assert_allclose(np.cos(twin['yaw_rad']), primary['telemetry'][:, -1, 6], atol=2e-6)
    group = {k: v[keep] for k, v in {**primary, **twin}.items()}
    verify(np.isfinite(group['displacement_m']).all(), 'Invalid displacement label')
    return group, dict(all_groups=n, valid_pairs=int(keep.sum()), excluded=int((~keep).sum()),
                       routes=sorted(set(map(str, primary['route']))), dates=sorted(set(map(str, primary['day']))))


def tensor(x):
    return torch.as_tensor(x, dtype=torch.float32)


@torch.no_grad()
def encode(model, group):
    if model is None:
        return torch.zeros(len(group['group_id']), 64)
    results = []
    for start in range(0, len(group['group_id']), 128):
        indices = slice(start, start+128)
        telemetry, weather, bathy, imu = (tensor(group[k][indices]) for k in ('telemetry', 'weather', 'bathymetry', 'imu'))
        n = len(telemetry)
        available = torch.ones(n, dtype=torch.bool)
        obs = ObservationBatch(telemetry, weather, bathy, torch.zeros(n, 1, 8), (~available)[:, None],
                               weather[:, 8].flatten(1).ne(0).any(1), available, ~available)
        results.append(model.encode(obs, imu))
    return torch.cat(results)


def tensors(model, group):
    x = (encode(model, group), *(tensor(group[k]) for k in FEATURES))
    return x, tensor(group['displacement_m']), tensor(group['direction'])


def agreement(estimate, truth, threshold_m):
    keep = (truth.abs() >= threshold_m) if threshold_m else (truth.abs() > EPS_M)
    correct = torch.where(estimate.abs() <= EPS_M, .5, (truth * estimate > 0).float())
    n = int(keep.sum())
    return dict(confidence=float(correct[keep].sum()) / n if n else 0., groups=n)


def calibration(estimate, truth, direction):
    predicted, actual = (progress_gap(x.double(), direction.double())[:, -1] for x in (estimate, truth))
    return agreement(predicted, actual, 24.)


def fit_one(out, arm, model, training, validation):
    x, y, d = tensors(model, training)
    vx, vy, vd = tensors(model, validation)
    torch.manual_seed(SEED)
    head = PairedTackHead(arm)
    head.fit_normalizers(*x, split='train')
    opt = torch.optim.AdamW(head.parameters(), lr=.0025, weight_decay=.002)
    cos = torch.optim.lr_scheduler.CosineAnnealingLR(opt, EPOCHS, eta_min=.0001)
    generator = torch.Generator().manual_seed(SEED)
    order = hashlib.sha256()
    history = []
    best = float('inf')
    for epoch in range(1, EPOCHS+1):
        head.train()
        permutation = torch.randperm(len(y), generator=generator)
        order.update(permutation.numpy().tobytes())
        for batch in permutation.split(BATCH):
            opt.zero_grad(set_to_none=True)
            estimate = head(*(v[batch] for v in x))
            loss = pair_loss(estimate, y[batch], d[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(head.parameters(), 1., error_if_nonfinite=True)
            opt.step()
        cos.step()
        with torch.no_grad():
            head.eval()
            score = float(pair_loss(head(*vx), vy, vd))
        verify(np.isfinite(score), 'Nonfinite validation loss')
        history.append(score)
        if score < best:
            best, chosen = score, epoch
            torch.save(dict(version=VERSION, arm=arm, horizons_s=HORIZONS, state=head.state_dict(),
                            seed=SEED, selected_epoch=chosen, design_sha256=digest(out / 'design.json')),
                       out / f'{arm}.tmp')
            (out / f'{arm}.tmp').replace(out / f'{arm}.pt')
    saved = load_head(out / f'{arm}.pt')
    with torch.inference_mode():
        pred = saved(*vx)
        verify(float(pair_loss(pred, vy, vd)) == best, 'Selected checkpoint does not reproduce validation')
        cal = calibration(pred, vy, vd)
    return dict(epoch=chosen, validation_loss=best, history=history,
                sha256=digest(out/f'{arm}.pt'), minibatch_sha256=order.hexdigest()), cal


def fit(root, study):
    out = root / 'fit'
    out.mkdir(parents=True, exist_ok=True)
    verify(not (out / 'fit.json').exists(), 'Refusing to overwrite sealed tactical heads')
    plan = design(root, study)
    if (out/'design.json').exists():
        verify(read(out/'design.json') == plan, 'Unsealed run with a different design')
    store(out / 'design.json', plan)
    data, inventory, stats, gate = {}, {}, {}, {}
    for s in ('train', 'validation'):
        data[s], inventory[s] = group_data(root, study, s)
    for k in ('group_id', 'route', 'day'):
        verify(set(data['train'][k]).isdisjoint(data['validation'][k]), 'Train/validation overlap in ' + k)
    for arm in ARMS:
        model = None if arm == 'features' else load_model(encoder_path(study, arm)).requires_grad_(False)
        stats[arm], gate[arm] = fit_one(out, arm, model, data['train'], data['validation'])
        print(arm, 'epoch', stats[arm]['epoch'], 'validation', gate[arm], flush=True)
    verify(len({run['minibatch_sha256'] for run in stats.values()}) == 1, 'Unpaired training order')
    verify(design(root, study) == plan, 'Study or design changed during fit')
    store(out / 'calibration.json', gate)
    store(out / 'fit.json', dict(complete=True, design_sha256=digest(out/'design.json'),
                                 calibration_sha256=digest(out/'calibration.json'),
                                 groups=inventory, models=stats))


def check_seal(root, study):
    out = root / 'fit'
    seal = read(out / 'fit.json')
    verify(seal['complete'] and seal['design_sha256'] == digest(out/'design.json')
           and seal['calibration_sha256'] == digest(out/'calibration.json'), 'Missing or altered fit seal')
    verify(read(out/'design.json') == design(root, study), 'Protocol changed after selection')
    for arm in ARMS:
        verify(digest(out/f'{arm}.pt') == seal['models'][arm]['sha256'], 'A selected checkpoint changed')
    return seal



def accuracy(pred, truth, direction):
    """RMSE is over paired groups. Tied choices receive half the regret."""
    pred, truth, direction = pred.double(), truth.double(), direction.double()
    gap = progress_gap(truth, direction)
    guess = progress_gap(pred, direction)
    error = pred - truth
    out = []
    for i, dt in enumerate(HORIZONS):
        e = error[:, :, i]
        projection = (e * direction[:, None]).sum(-1)
        v, target = guess[:, i], gap[:, i]
        decision = torch.where(v.abs() <= EPS_M, 0., v.sign())
        regret = .5 * (target.abs() - target * decision)
        pair_error = e[:, 0] - e[:, 1]
        absolute = agreement(v, target, 0.)
        relevant = agreement(v, target, dt*SPEED_GAP)
        out.append(dict(horizon_s=dt, groups=len(v),
                        position_rmse_m=float(e.square().sum(-1).mean().sqrt()),
                        progress_rmse_m=float(projection.square().mean().sqrt()),
                        pair_position_rmse_m=float(pair_error.square().sum(-1).mean().sqrt()),
                        pair_progress_rmse_m=float((v-target).square().mean().sqrt()),
                        zero_gap_rmse_m=float(target.square().mean().sqrt()),
                        non_tied=absolute['groups'], agreement_pct=100*absolute['confidence'] if absolute['groups'] else None,
                        separated_groups=relevant['groups'], separated_gap_m=dt*SPEED_GAP,
                        separated_pct=100*relevant['confidence'] if relevant['groups'] else None,
                        mean_regret_m=float(regret.mean())))
    return out


def render(result):
    info, rows = result['inventory'], result['rows']
    names = dict(jepa='Frozen JEPA', supervised='Frozen supervised', features='Directional features')
    def pct(v):
        return f'{v:.2f}' if v is not None else '—'
    lines = ['# Paired tactical forecasts on held-out contexts', '',
             f"Route — {', '.join(info['routes'])}. Dates — {', '.join(info['dates'])}.",
             f"Both branches were valid through 600 s for {info['valid_pairs']} of {info['all_groups']} contexts. "
             f"Excluded contexts — {info['excluded']}. A pair shares its initial state, public fields, "
             "plant perturbation and waypoint direction. The two requested headings are on opposite sides "
             "of the archived wind bearing. Their heading-tracking policy uses the same bounded 3×3 "
             "Fossen command grid with five-second decisions.", '',
             '## Validation gate frozen before test evaluation', '',
             'A model is eligible to advise the guide when at least 30 validation pairs have actual '
             '600 s progress gaps of at least 24 m and agreement on those pairs is at least 70%. '
             'The empirical hit fraction is a group statistic. It does not estimate the safety of a maneuver.', '',
             '| Input | Validation pairs | Agreement (%) | Eligible |',
             '|---|---:|---:|---|']
    for name in ARMS:
        item = result['validation_gate'][name]
        eligible = 'Yes' if item['groups'] >= 30 and item['confidence'] >= .70 else 'No'
        lines.append(f"| {names[name]} | {item['groups']} | {100*item['confidence']:.2f} | {eligible} |")
    lines += ['', '## Displacement and progress ranking', '',
              'Position RMSE uses horizontal distance across both branches. Gap RMSE uses predicted minus '
              'actual branch differences in travel projected along the original waypoint direction. '
              'Agreement excludes true ties within 10⁻⁶ m and gives predicted ties half credit. '
              'Separated pairs have at least 0.04 m/s difference in average progress. Regret is the '
              'mean progress lost to the better of the two branches, splitting tied choices equally.', '',
              '| Horizon (s) | Input | Position RMSE (m) | Gap RMSE (m) | Zero-gap RMSE (m) | Agreement (%) | Separated n | Separated (%) | Regret (m) |',
              '|---:|---|---:|---:|---:|---:|---:|---:|---:|']
    for row in sorted(rows, key=lambda x:x['horizon_s']):
        if row['condition'] == 'all':
            lines.append(f"| {row['horizon_s']} | {names[row['arm']]} | {row['position_rmse_m']:.2f} | "
                         f"{row['pair_progress_rmse_m']:.2f} | {row['zero_gap_rmse_m']:.2f} | "
                         f"{pct(row['agreement_pct'])} | {row['separated_groups']} | {pct(row['separated_pct'])} | "
                         f"{row['mean_regret_m']:.2f} |")
    lines += ['', '## Interpretation', '',
              'All three heads share directional inputs and use one training seed. Two also receive a '
              '64-dimensional frozen embedding of the onboard sensor proxies and maps. The directional '
              'control excludes those histories. The supervision is synthetic and uses locally held '
              'weather. These are paired continuations of existing held-out contexts, not independent '
              'voyages. The main study split holds out route IDs and dates but interleaves calendar '
              'time and can share sea areas. Neither operational issue timestamps nor onboard measurement '
              'accuracy have been verified. Deployment may query different heading pairs and its safety '
              'and corridor rules can veto advice. Forecast accuracy alone does not establish route gains.', '']
    return '\n'.join(lines)


@torch.inference_mode()
def evaluate(root, study):
    out = root / 'fit'
    verify(not (out / 'held_out.json').exists(), 'Held-out results already sealed')
    seal = check_seal(root, study)
    # This is the first place that examines the branch manifest and test files.
    manifest = read(root / 'data' / 'manifest.json')
    spec = read(out/'design.json')
    verify(manifest['plan_sha256'] == spec['plan_sha256'], 'Data-generation design changed')
    for split in ('train', 'validation', 'test'):
        verify(manifest['splits'][split]['sha256'] == digest(root/'data'/f'{split}.npz'),
               'Mismatched paired data receipt')
    source_sha = digest(study/'data'/'test.npz')
    verify(source_sha == read(root/'data'/'plan.json')['parent_npz_sha256']['test']
           == read(study/'training'/'design.json')['inventory']['test']['sha256'], 'Wrong parent test contexts')
    group, inventory = group_data(root, study, 'test')
    verify(inventory['valid_pairs'] == manifest['splits']['test']['valid_pairs'], 'Wrong test mask')
    for s in ('train', 'validation'):
        for k in ('dates', 'routes'):
            verify(set(inventory[k]).isdisjoint(seal['groups'][s][k]), 'Overlapping test ' + k)
    predictions = {}
    rows = []
    for arm in ARMS:
        model = None if arm == 'features' else load_model(encoder_path(study, arm)).requires_grad_(False)
        x, y, d = tensors(model, group)
        head = load_head(out/f'{arm}.pt')
        verify(head.arm == arm, 'Wrong tactical head arm')
        prediction = head(*x)
        verify(bool(torch.isfinite(prediction).all()), 'Nonfinite displacement predictions')
        predictions[arm] = prediction.numpy()
        for condition in ['all', *sorted(set(map(str, group['variant'])))]:
            use = torch.ones(len(y), dtype=torch.bool) if condition == 'all' else torch.tensor(group['variant'] == condition)
            rows.extend(dict(arm=arm, condition=condition, **r) for r in accuracy(prediction[use], y[use], d[use]))
    with (out / 'predictions.tmp').open('wb') as stream:
        np.savez_compressed(stream, group_id=group['group_id'], **predictions)
    (out / 'predictions.tmp').replace(out / 'predictions.npz')
    verify(check_seal(root, study) == seal, 'Seal changed during evaluation')
    result = dict(inventory=inventory, rows=rows, validation_gate=read(out/'calibration.json'),
                  fit_sha256=digest(out/'fit.json'), predictions_sha256=digest(out/'predictions.npz'),
                  parent_test_sha256=source_sha, pair_test_sha256=manifest['splits']['test']['sha256'],
                  manifest_sha256=digest(root/'data'/'manifest.json'))
    (out/'held_out.md').write_text(render(result), encoding='utf-8')
    store(out / 'held_out.json', result)
    print('Saved sealed tactical evaluation', out / 'held_out.md')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--study', type=Path, default=STUDY)
    parser.add_argument('--stage', choices=('fit', 'evaluate', 'all'), default='all')
    args = parser.parse_args()
    torch.set_num_threads(1)
    if args.stage in ('fit', 'all'):
        fit(args.root, args.study)
    if args.stage in ('evaluate', 'all'):
        evaluate(args.root, args.study)


if __name__ == '__main__':
    main()

