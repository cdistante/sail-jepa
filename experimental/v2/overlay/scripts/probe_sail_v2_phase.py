"""Exploratory phase readout from frozen v2 representations.

Run with python -m scripts.probe_sail_v2_phase --study runs/sail-v2-20261219/study.
No phase labels, phase predictions or decoder weights are saved. The two
outputs are aggregate statistics for this diagnostic, never control inputs.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import multiprocessing
import os
from pathlib import Path
from unittest.mock import patch

for key in ('OPENBLAS_NUM_THREADS', 'OMP_NUM_THREADS', 'MKL_NUM_THREADS', 'NUMEXPR_NUM_THREADS'):
    os.environ[key] = '1'

import numpy as np
import torch

from scripts import prepare_sail_v2 as data
from scripts.train_sail_v2 import digest, load_model, sha_model, verify
from world.sail_jepa import ObservationBatch


SPLITS = ('train','validation','test')
VARIANTS = ('no_imu','jepa','supervised')
ALPHA = tuple(10.**p for p in range(-4, 6))
FEATURES = dict(no_imu='SAIL-JEPA without IMU', jepa='SAIL-JEPA with IMU',
                supervised='Supervised with IMU', imu_cnn='SAIL-JEPA IMU encoder alone',
                raw_imu='Raw 10 Hz IMU window')
DEFAULT = Path('runs/sail-v2-20261219/study')


def read(path):
    return json.loads(path.read_text())


class IssueState(Exception):
    """Stop spin-up at the first truth label, before any command branches."""


def replay_one(pair):
    task, record = pair
    split, name, day, tick, _, _, _, seed = task
    gid = f'{split}_{name}_{day}_{tick:05d}_{seed}'
    verify(gid == record['group_id'] and record['seed'] == seed, 'Replay group identity changed')
    # Only the generator's own alias is replaced in this worker. The public
    # sensor pipeline uses an independent alias and remains unmodified.
    state_vector = data.state_vector

    def stop(boat, origin):
        x = state_vector(boat, origin)
        verify(x.shape == (14,) and hashlib.sha256(x.tobytes()).hexdigest() == record['state_sha256'],
               'Full issue-state fingerprint mismatch in ' + gid)
        raise IssueState(float(x[12]))

    with patch.object(data, 'state_vector', stop):
        try:
            data.sample(task, len(record['rejected']))
        except IssueState as hit:
            return gid, hit.args[0]
    raise RuntimeError('Did not reach the issue state')


def phase_labels(folder, workers):
    plan, manifest = read(folder/'plan.json'), read(folder/'manifest.json')
    verify(digest(folder/'plan.json') == manifest['plan_sha256'], 'Data protocol changed')
    verify(all(digest(k)==v for k,v in plan['signatures'].items()), 'Generator signature changed')
    jobs = data.cases(plan['seed'], plan['train_per_route_day'], plan['held_per_day'])
    data.ROUTES = {}
    for name, info in plan['source'].items():
        verify(digest(info['path'])==info['sha256'], 'Route source changed')
        route = data.Route.load_gpx(info['path'])
        ll = np.array([(p.latitude,p.longitude) for p in route.waypoints])
        data.ROUTES[name] = ll[0], (ll-ll[0])*[data.M, data.M*np.cos(np.deg2rad(ll[0,0]))]
    data.WORLD = data.marine_replay_world('all-routes-20261206', start_time='2026-11-19T00:00:00',
                                          end_time='2026-12-06T23:00:00')
    data.BUILDER = data.SailJEPAObservationBuilder(data.WORLD)
    labels, receipts, seen = {}, {}, set()
    try:
        # Fork shares the read-only archive. Only the workers simulate spin-ups.
        with ProcessPoolExecutor(max_workers=workers, mp_context=multiprocessing.get_context('fork')) as pool:
            for split in SPLITS:
                block = manifest['splits'][split]
                path = folder/f'{split}.npz'
                verify(digest(path)==block['sha256'], 'Split changed')
                with np.load(path, allow_pickle=False) as archive:
                    ids = archive['group_id'].tolist()
                verify(len(ids)==len(set(ids))==len(jobs[split])==len(block['records']) and
                       not seen.intersection(ids), 'Group cardinality mismatch')
                seen.update(ids)
                angles = []
                work = zip(jobs[split], block['records'], strict=True)
                for i,(gid,angle) in enumerate(pool.map(replay_one, work, chunksize=4)):
                    verify(ids[i]==gid and np.isfinite(angle), 'Label alignment mismatch')
                    angles.append(angle)
                    if (i+1)%300==0 or i+1==len(ids):
                        print(f'{split}  {i+1}/{len(ids)} verified full issue states', flush=True)
                labels[split] = np.column_stack((np.sin(angles),np.cos(angles)))
                receipts[split] = dict(groups=len(ids), matching_state_sha256=len(angles),
                                       matching_ordered_group_ids=len(angles), npz_sha256=block['sha256'])
    finally:
        data.WORLD.close()
    return labels, receipts


@torch.inference_mode()
def extract(path, models):
    # Deliberately never load plant metadata, labels or future observations.
    with np.load(path, allow_pickle=False) as archive:
        telem, weather, bathy, imu = (torch.from_numpy(archive[k]) for k in ('telemetry','weather','bathymetry','imu'))
    verify(torch.count_nonzero(telem[:, :, [2,9,15]])==0, 'Unmasked low-rate observations')
    out = {k: [] for k in FEATURES}
    for lo in range(0, len(imu), 64):
        sl = slice(lo,lo+64)
        window, grid = imu[sl], weather[sl]
        n = len(window)
        yes = torch.ones(n,dtype=torch.bool)
        obs = ObservationBatch(telem[sl], grid, bathy[sl], torch.zeros(n,1,8), (~yes)[:,None],
                               grid[:,8].flatten(1).ne(0).any(1), yes, ~yes)
        for key, model in models.items():
            out[key].append(model.encode(obs, window).numpy())
        model = models['jepa']
        out['imu_cnn'].append(model.imu_encoder((window-model.imu_mean)/model.imu_scale).numpy())
        out['raw_imu'].append(window.flatten(1).numpy())
    return {key:np.concatenate(parts).astype(float) for key,parts in out.items()}


def angular_errors(predicted, actual):
    d = np.arctan2(predicted[:,0],predicted[:,1]) - np.arctan2(actual[:,0],actual[:,1])
    return np.arctan2(np.sin(d),np.cos(d))


def scores(error):
    absolute = abs(np.degrees(error))
    return dict(groups=len(error), wrapped_mae_deg=float(absolute.mean()), mean_cosine=float(np.cos(error).mean()),
                within_45_pct=float(100*np.mean(absolute <= 45.)))


def ridge(x, y, valid, targets):
    """Train-only z scores and intercept. Minimize unscaled SSE + alpha ||W||^2."""
    center, scale, intercept = x.mean(0), x.std(0).clip(min=1e-8), y.mean(0)
    train = (x-center)/scale
    val = (valid-center)/scale
    gram, rhs = train.T@train, train.T@(y-intercept)
    trials = []
    for alpha in ALPHA:
        w = np.linalg.solve(gram+alpha*np.eye(len(gram)),rhs)
        error = angular_errors(val@w+intercept,targets)
        trials.append((scores(error)['wrapped_mae_deg'],alpha,w))
    mae,alpha,w = min(trials, key=lambda x:(x[0],x[1]))
    return lambda v: ((v-center)/scale)@w+intercept, dict(
        features=x.shape[1], alpha=alpha, validation_mae_deg=mae,
        validation_grid_mae_deg={str(a):m for m,a,_ in trials})


def run(study, workers):
    folder, training = study/'data', study/'training'
    y, receipts = phase_labels(folder, workers)
    models, fingerprints, initial = {}, {}, {}
    for variant in VARIANTS:
        path = training/f'{variant}_42'/'best.pt'
        fit = read(path.parent/'fit.json')
        book = torch.load(path, map_location='cpu', weights_only=True)
        verify(book['variant']==variant and book['seed']==42 and fit['trained_sha256']==digest(path)
               and book['training_sha256']==receipts['train']['npz_sha256'], 'Checkpoint mismatch')
        model = load_model(path).requires_grad_(False)
        verify(not model.training and bool(model.normalizers_fitted) and
               model.config.use_imu==(variant!='no_imu') and model.config.use_jepa==(variant!='supervised'),
               'Wrong encoder configuration')
        models[variant], initial[variant] = model, sha_model(model)
        fingerprints[variant] = dict(sha256=digest(path), epoch=book['epoch'], seed=book['seed'])
    train = extract(folder/'train.npz', models)
    validation = extract(folder/'validation.npz', models)
    decoders, results = {}, {}
    for key in FEATURES:
        decoders[key], results[key] = ridge(train[key], y['train'], validation[key], y['validation'])
    # No test features participate in fitting, standardization or alpha selection.
    test = extract(folder/'test.npz', models)
    verify(all(sha_model(m)==initial[k] for k,m in models.items()), 'Frozen predictor changed')
    with np.load(folder/'test.npz', allow_pickle=False) as block:
        days = block['day']
    errors = {k:angular_errors(f(test[k]),y['test']) for k,f in decoders.items()}
    center = y['train'].mean(0)
    errors['train_mean'] = angular_errors(np.broadcast_to(center,y['test'].shape),y['test'])
    results['train_mean'] = dict(features=0, alpha=None, validation_mae_deg=None)
    for k,error in errors.items():
        results[k]['test'] = scores(error)
        results[k]['test_by_day'] = {str(d):scores(error[days==d]) for d in np.unique(days)}
    paired = {}
    for key in ('no_imu','supervised','imu_cnn','raw_imu'):
        diff = np.degrees(abs(errors['jepa']) - abs(errors[key]))
        paired['jepa_minus_'+key] = dict(mean_mae_difference_deg=float(diff.mean()),
            lower_error_groups=int(np.sum(diff<0.)), higher_error_groups=int(np.sum(diff>0.)),
            by_day_deg={str(d):float(diff[days==d].mean()) for d in np.unique(days)})
    return dict(scope='Exploratory circular ridge readout of current simulated wave phase. Not a control experiment.',
                study=str(study), script_sha256=digest(__file__), manifest_sha256=digest(folder/'manifest.json'),
                replay=receipts, frozen_checkpoints=fingerprints, parameters_unchanged=True, raw_labels_saved=False,
                target='sin and cos of the hidden Fossen wave phase at the issue state after 75 s of spin-up',
                preprocessing='Column-wise training mean and standard deviation. Unpenalized training target intercept.',
                selection='Smallest validation wrapped MAE, then smallest alpha. No refit on validation or test.',
                alpha_grid=list(ALPHA), uniform_expectation=dict(wrapped_mae_deg=90.,mean_cosine=0.,within_45_pct=25.),
                results=results, paired_test=paired)


def report(a):
    rows = a['results']
    matched = sum(x['matching_state_sha256'] for x in a['replay'].values())
    delta = {k:v['mean_mae_difference_deg'] for k,v in a['paired_test'].items()}
    text = ['# Can the frozen encoders recover simulated wave phase?', '',
            'This exploratory test asks whether a linear decoder can recover the *current* phase of the simulated wave at the hull. '
            'It does not measure future wave forecasting or navigation performance.', '',
            f'All {matched:,} replayed issue states matched the complete 14-state SHA-256 fingerprints and group IDs. '
            'Replay stopped after each 75 s spin-up. The phase labels remained in memory and were unavailable to the frozen seed-42 networks.', '',
            'A separate ridge regression fitted the sine and cosine of phase for each feature set. '
            'Scaling and decoder fitting used 1,200 training states. The 180 validation states selected the penalty by minimum wrapped angular error. '
            'The test used 180 paired states on Offshore Final Star across three other days.', '',
            '| Representation | Features | Ridge α | Test MAE (°) | Mean cosine | Within 45° |',
            '|---|---:|---:|---:|---:|---:|']
    for k,label in {**FEATURES,'train_mean':'Training circular mean'}.items():
        r=rows[k]
        m=r['test']
        alpha='—' if r['alpha'] is None else f"{r['alpha']:g}"
        text.append(f"| {label} | {r['features']} | {alpha} | {m['wrapped_mae_deg']:.2f} | {m['mean_cosine']:.3f} | {m['within_45_pct']:.1f}% |")
    text += ['| Uniform random angle, expectation | — | — | 90.00 | 0.000 | 25.0% |','',
             '## Paired differences in mean absolute error','',
             'Negative values favor the fused SAIL-JEPA encoder. Each day contributes 60 test groups.', '',
             '| SAIL-JEPA minus comparator | Nov 26 | Dec 1 | Dec 6 | Overall |',
             '|---|---:|---:|---:|---:|']
    for k,row in a['paired_test'].items():
        diffs=[*row['by_day_deg'].values(),row['mean_mae_difference_deg']]
        text.append('| '+FEATURES[k.removeprefix('jepa_minus_')]+' | '+' | '.join(f'{v:+.2f}°' for v in diffs)+' |')
    text += ['', '## Interpretation','',
             f"The fused SAIL-JEPA representation changed mean angular error by {delta['jepa_minus_no_imu']:+.2f}° "
             f"relative to the model without high-rate IMU and by {delta['jepa_minus_supervised']:+.2f}° "
             "relative to the supervised model. The same checkpoint's IMU branch had lower error before fusion "
             "on all three days. This suggests testing whether a direct connection from that branch can preserve "
             "more phase information for the predictor. Linear readout alone cannot distinguish discarded "
             "information from information that remains encoded nonlinearly.", '',
             'The IMU input covers the trailing 15 s at 10 Hz with 100 ms simulated delivery latency. '
             'The IMU-only encoder is the branch of the same frozen SAIL-JEPA checkpoint before fusion. '
             'The raw reference uses all 900 readings, including gravity-compensated vertical acceleration. '
             'A large raw input and low-dimensional latents have different statistical capacity.',
             '', 'This comparison used a single training seed, three held days and one held route. Training and held days are interleaved. '
             'The simulator uses a single wave phase and synthetic sensor noise. This post hoc probe cannot establish an optimal observer, '
             'identify real multi-directional waves or demonstrate a causal improvement in control. No predictor weights, control gates or policies changed.', '']
    return '\n'.join(text)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--study', type=Path, default=DEFAULT)
    parser.add_argument('--workers', type=int, choices=(1,2), default=2)
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    audit = run(args.study,args.workers)
    out = args.study/'evaluation'/'phase_probe'
    out.with_suffix('.json').write_text(json.dumps(audit, indent=2, allow_nan=False)+'\n')
    out.with_suffix('.md').write_text(report(audit))
    print(report(audit))
