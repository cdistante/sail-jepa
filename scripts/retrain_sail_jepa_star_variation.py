"""Fine-tune a frozen SAIL-JEPA checkpoint on weather-varied star windows.

Every arm receives archived star-route tactical examples. Compare a matched
archive-only arm, augmented low-level data, and an additional loss on causal
action contrasts. Select checkpoints using validation alone.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, replace
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from torch.nn import functional as F

from scripts.benchmark_greybox_routes import sha, write_json
from scripts.train_sail_jepa import atomic_save, map_batch
from world.sail_jepa import PHYSICS_FIELDS, SailJEPA, SailJEPAConfig


ROOT = Path('runs/sail-jepa-star-variation-20261209')
ARCHIVE = Path('runs/sail-jepa-20261209')
FROZEN = ARCHIVE / 'variance_regularized/model.pt'
ARMS = ('archive_only', 'augmented', 'augmented_action_contrast')
CHANNEL_WEIGHTS = (2., 2., 3., 1., 3., .75, .75, 1., .75, 1., .5, 1., .5)
CHANNEL_FLOORS = (.05, .05, .03, .03, .01, .2, .2, .1, .05, .05, .05, .02, .02)
TACTICAL_SCALE = (1., 1., .5, .5, .4)


def load_saved(path):
    return torch.load(path, map_location='cpu', weights_only=False)


def load_model(checkpoint):
    model = SailJEPA(SailJEPAConfig(**checkpoint['config']))
    model.load_state_dict(checkpoint['state_dict'])
    return model


def load_archive():
    saved = {split: load_saved(ARCHIVE / f'data/{split}.pt') for split in ('train', 'validation', 'test')}
    start = 0
    star = None
    for source in saved['train']['metadata']['sources']:
        stop = start + source['windows']
        if Path(source['route']).stem == 'offshore_train_spokes':
            star = map_batch(lambda x: x[start:stop], saved['train']['batch'])
        start = stop
    if star is None or start != len(saved['train']['batch'].actions):
        raise ValueError('Could not locate the archived training star in its source manifest')
    return dict(train=star, validation=saved['validation']['batch'], test=saved['test']['batch'])


def with_masks(batch):
    low = batch.low_valid if batch.low_valid is not None else torch.ones_like(batch.actions[..., 0], dtype=torch.bool)
    tactical = batch.tactical_valid if batch.tactical_valid is not None else torch.ones_like(
        batch.tactical_horizon_seconds, dtype=torch.bool,
    )
    return replace(batch, low_valid=low, tactical_valid=tactical)


def pair_rows(pair_index):
    if pair_index.ndim != 1:
        raise ValueError('Pair identifiers must be a one-dimensional tensor')
    values, inverse, counts = torch.unique(pair_index, return_inverse=True, return_counts=True)
    if len(values) == 0 or bool((counts != 2).any()):
        raise ValueError('Every counterfactual pair must contain exactly two branches')
    return torch.argsort(inverse, stable=True).reshape(-1, 2)


def sample_batch(archive, extra, archive_rng, extra_rng, half, paired_rows):
    archived_indices = archive_rng.integers(len(archive.actions), size=half)
    if paired_rows is None:
        extra_indices = extra_rng.integers(len(extra.actions), size=half)
    else:
        extra_indices = paired_rows[extra_rng.integers(len(paired_rows), size=half // 2)].flatten()
    batch = with_masks(map_batch(lambda x: x[archived_indices], archive))
    additional = with_masks(map_batch(lambda x: x[extra_indices], extra))
    return map_batch(lambda *items: torch.cat(items), batch, additional)


def weighted_mean(values, valid):
    return values.masked_fill(~valid, 0.).sum() / valid.sum().clamp_min(1)


def robust_loss(error, scale, weights):
    normalized = error / scale
    loss = F.smooth_l1_loss(normalized, torch.zeros_like(normalized), reduction='none')
    return (loss * weights).sum(dim=-1) / weights.sum()


def forecasts(model, batch):
    z = model.encode(batch.context)
    prior = model.dynamics(z, batch.actions)
    current = model.physics(z)
    decoded = model.physics(prior.mean)
    anchored = decoded - current[:, None] + batch.physics_current[:, None]
    return z, current, prior, decoded, anchored


def physical_objective(model, batch, scale, weights, half, paired):
    _, current, _, decoded, anchored = forecasts(model, batch)
    future = batch.physics_future
    now = robust_loss(current - batch.physics_current, scale, weights).mean()
    predicted = robust_loss(decoded - future, scale, weights)
    increments = robust_loss(anchored - future, scale, weights)
    supervised = .3 * now + .35 * weighted_mean(predicted, batch.low_valid) + .35 * weighted_mean(increments, batch.low_valid)
    contrast = supervised.new_zeros(())
    if paired:
        actual_change = future[half + 1::2] - future[half::2]
        predicted_change = decoded[half + 1::2] - decoded[half::2]
        # Training-set physical scales with a factor fixed for within-context differences.
        contrast = robust_loss(predicted_change - actual_change, .3 * scale, weights).mean()
    return supervised, contrast


@torch.no_grad()
def predictions(model, batch, batch_size):
    model.eval()
    results = {key: [] for key in ('current', 'decoded', 'anchored', 'std', 'latent_coverage', 'tactical')}
    for start in range(0, len(batch.actions), batch_size):
        item = map_batch(lambda x: x[start:start + batch_size], batch)
        z, now, prior, future, anchored = forecasts(model, item)
        target = model.encode(item.low_target, target=True)
        results['latent_coverage'].append(((target - prior.mean).abs() <= 1.644854 * prior.std).float().mean(-1))
        results['current'].append(now)
        results['decoded'].append(future)
        results['anchored'].append(anchored)
        results['std'].append(model.physics_distribution(prior).std)
        results['tactical'].append(model.tactical(z, item.route_context, item.tactical_horizon_seconds).subgoal)
    return {key: torch.cat(values) for key, values in results.items()}


def validation_score(model, validation, scale, weights, batch_size):
    score = {}
    for domain, batch in validation.items():
        outputs = predictions(model, batch, batch_size)
        errors = []
        for key in ('decoded', 'anchored'):
            squared = ((outputs[key] - batch.physics_future) / scale).square()
            errors.append(weighted_mean((squared * weights).sum(-1) / weights.sum(), batch.low_valid))
        score[domain + '_weighted_mse'] = float(torch.stack(errors).mean())
        if domain == 'archive':
            tactical = (outputs['tactical'] - batch.tactical_subgoal) / torch.tensor(TACTICAL_SCALE)
            score['archive_tactical_weighted_mse'] = float(weighted_mean(tactical.square().mean(-1), batch.tactical_valid))
    score['selection_score'] = .5 * (score['archive_weighted_mse'] + score['synthetic_weighted_mse']) + .05 * score['archive_tactical_weighted_mse']
    return score


def rmse_rows(predicted, target, valid):
    scale = torch.tensor([32., 32., 1., 180 / np.pi, 180 / np.pi, 1., 1., 1., 1., 1.,
                          180 / np.pi, 180 / np.pi, 180 / np.pi])
    errors = (predicted - target) * scale
    rows = []
    for step in range(errors.size(1)):
        errors_at_step = errors[valid[:, step], step]
        if len(errors_at_step) == 0:
            continue
        errors_sq = errors_at_step.square()
        rows.append(dict(horizon_seconds=(step + 1) * 5, windows=len(errors_at_step),
            position_m=float(errors_sq[:, :2].sum(-1).mean().sqrt()),
            heave_m=float(errors_sq[:, 2].mean().sqrt()),
            roll_deg=float(errors_sq[:, 3].mean().sqrt()),
            pitch_deg=float(errors_sq[:, 4].mean().sqrt()),
            surge_mps=float(errors_sq[:, 7].mean().sqrt()),
            heave_velocity_mps=float(errors_sq[:, 9].mean().sqrt()),
            pitch_rate_degps=float(errors_sq[:, 11].mean().sqrt()),
            yaw_rate_degps=float(errors_sq[:, 12].mean().sqrt()),
        ))
    return rows


def prediction_scores(outputs, batch):
    metrics = {key: rmse_rows(outputs[key], batch.physics_future, batch.low_valid) for key in ('decoded', 'anchored')}
    valid = batch.tactical_valid
    if bool(valid.any()):
        delta = (outputs['tactical'][valid] - batch.tactical_subgoal[valid]).square()
        metrics['tactical_subgoal'] = dict(windows=len(delta), position_rmse_m=float(delta[:, :2].sum(-1).mean().sqrt() * 1000),
            speed_rmse_mps=float(delta[:, 4].mean().sqrt()))
    with torch.no_grad():
        error = (outputs['decoded'] - batch.physics_future).abs()
        inside = (error <= 1.644854 * outputs['std']).float()
        metrics['nominal_90pct_interval_coverage'] = dict(
            latent_marginal=float(outputs['latent_coverage'][batch.low_valid].mean()),
            heave_marginal=float(inside[..., 2][batch.low_valid].mean()), pitch_marginal=float(inside[..., 4][batch.low_valid].mean()),
        )
    return metrics


def save_checkpoint(path, model, step, history_item, protocol, arm):
    atomic_save(dict(config=asdict(model.config), state_dict=model.state_dict(), selected_step=step,
                     validation=history_item, model_source_sha256=protocol['sources']['world/sail_jepa.py'],
                     data_sha256=protocol['augmented_data_sha256']['train'], arm=arm,
                     protocol_sha256=sha(path.parents[1] / 'protocol.json')), path)


def train_arm(args, arm, frozen, archive, synthetic, scale, weights, protocol):
    model = load_model(frozen)
    optimizer = torch.optim.AdamW((p for p in model.parameters() if p.requires_grad), lr=args.learning_rate, weight_decay=1e-4)
    archive_rng, extra_rng = np.random.default_rng(args.seed), np.random.default_rng(args.seed + 1)
    if arm == 'archive_only':
        extra, pairs = archive['train'], None
    else:
        extra, pairs = synthetic['train']['batch'], pair_rows(synthetic['train']['pair_index'])
    validation = dict(archive=archive['validation'], synthetic=synthetic['validation']['batch'])
    path = args.output_dir / 'models' / f'{arm}.pt'
    began = perf_counter()
    half = args.batch_size // 2
    best = float('inf')
    history = []
    for step in range(1, args.steps + 1):
        model.train()
        batch = sample_batch(archive['train'], extra, archive_rng, extra_rng, half, pairs)
        base, _ = model.loss(batch)
        supervised, contrast = physical_objective(model, batch, scale, weights, half, arm == ARMS[2])
        loss = .35 * base + 2. * supervised + .75 * contrast
        if not bool(torch.isfinite(loss)):
            raise FloatingPointError(f'Nonfinite loss in {arm} at step {step}')
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optimizer.step()
        model.update_target_encoder()
        if step == 1 or step % args.validate_every == 0 or step == args.steps:
            val = validation_score(model, validation, scale, weights, args.batch_size)
            row = dict(step=step, objective=float(loss.detach()), physical=float(supervised.detach()),
                       action_contrast=float(contrast.detach()), validation=val, seconds=perf_counter() - began)
            history.append(row)
            write_json(path.with_suffix('.training.json'), history)
            if val['selection_score'] < best:
                best = val['selection_score']
                save_checkpoint(path, model, step, val, protocol, arm)
            print(f'{arm} step {step}/{args.steps} validation {val["selection_score"]:.4f}, best {best:.4f}.', flush=True)
    return load_saved(path)


def endpoint_evaluation(args, frozen, checkpoints, archive, synthetic):
    archive_future = archive['train'].physics_future
    synthetic_future = synthetic['train']['batch'].physics_future
    domains = {}
    for name in ('archive', 'synthetic'):
        batch = archive['test'] if name == 'archive' else synthetic['test']['batch']
        target, valid = batch.physics_future, batch.low_valid
        mean = (archive_future if name == 'archive' else synthetic_future).mean(dim=0).expand_as(target)
        gathered = dict(training_horizon_mean=rmse_rows(mean, target, valid),
                        current_state_persistence=rmse_rows(batch.physics_current[:, None].expand_as(target), target, valid))
        if name == 'synthetic':
            pairs = pair_rows(synthetic['test']['pair_index'])
            nominal = synthetic['test']['physics_nominal_future']
            gathered['calibrated_fossen_fixed_present_weather'] = rmse_rows(nominal, target, valid)
            contrast = target[pairs[:, 1]] - target[pairs[:, 0]]
            common = valid[pairs[:, 1]] & valid[pairs[:, 0]]
            nominal_difference = nominal[pairs[:, 1]] - nominal[pairs[:, 0]]
            action_effect = dict(true_action_contrast_rms=rmse_rows(torch.zeros_like(contrast), contrast, common),
                                 no_action_conditioning=rmse_rows(torch.zeros_like(contrast), contrast, common),
                                 calibrated_fossen_fixed_present_weather=rmse_rows(nominal_difference, contrast, common))
            pair_metadata = sorted(synthetic['test']['metadata']['pair_records'], key=lambda row: row['pair_index'])
            assert [r['pair_index'] for r in pair_metadata] == torch.unique(synthetic['test']['pair_index']).tolist()
            pair_groups = {maneuver: torch.tensor([r['maneuver'] == maneuver for r in pair_metadata])
                           for maneuver in sorted({r['maneuver'] for r in pair_metadata})}
            action_effect_by_maneuver = {
                maneuver: dict(
                    no_action_conditioning=rmse_rows(torch.zeros_like(contrast[mask]), contrast[mask], common[mask]),
                    calibrated_fossen_fixed_present_weather=rmse_rows(nominal_difference[mask], contrast[mask], common[mask]),
                )
                for maneuver, mask in pair_groups.items()
            }
        for model_name, checkpoint in dict(frozen=frozen, **checkpoints).items():
            model = load_model(checkpoint)
            outputs = predictions(model, batch, args.batch_size)
            gathered[model_name] = prediction_scores(outputs, batch)
            if name == 'synthetic':
                decoded = outputs['decoded']
                predicted = decoded[pairs[:, 1]] - decoded[pairs[:, 0]]
                action_effect[model_name] = rmse_rows(predicted, contrast, common)
                for maneuver, mask in pair_groups.items():
                    action_effect_by_maneuver[maneuver][model_name] = rmse_rows(predicted[mask], contrast[mask], common[mask])
        domains[name] = gathered
    return dict(domains=domains, paired_action_effect=action_effect,
                paired_action_effect_by_maneuver=action_effect_by_maneuver)


def phase_sampling_note(synthetic):
    weather = synthetic['test']['batch'].context.weather
    central_periods = weather[:, 5, weather.shape[-2] // 2, weather.shape[-1] // 2] * 10.
    measured = central_periods[central_periods > 0.]
    return dict(
        sensor_seconds=5., nyquist_hz=.1, minimum_unaliased_period_s=10.,
        test_central_period_min_s=float(measured.min()), test_central_period_max_s=float(measured.max()),
        test_fraction_central_periods_below_nyquist_limit=float((measured < 10.).float().mean()),
        interpretation='Individual wave frequencies above 0.1 Hz cannot be uniquely identified from 5 s samples. '
        'The learned input contains wave period and causal vessel history. The held-weather Fossen comparator also '
        'receives the initial simulator wave state. Reported uncertainty is a marginal diagnostic.',
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=ROOT)
    parser.add_argument('--frozen', type=Path, default=FROZEN)
    parser.add_argument('--steps', type=int, default=600)
    parser.add_argument('--validate-every', type=int, default=100)
    parser.add_argument('--batch-size', type=int, default=32)
    parser.add_argument('--threads', type=int, default=2)
    parser.add_argument('--learning-rate', type=float, default=1e-4)
    parser.add_argument('--seed', type=int, default=42)
    args = parser.parse_args()
    if args.batch_size < 4 or args.batch_size % 4 or min(args.threads, args.steps, args.validate_every) < 1:
        parser.error('Expected positive step/evaluation/thread counts and batch size divisible by four')
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    archive = {split: with_masks(batch) for split, batch in load_archive().items()}
    data_paths = {split: args.output_dir / f'data/{split}.pt' for split in ('train', 'validation', 'test')}
    synthetic = {split: load_saved(path) for split, path in data_paths.items()}
    for content in synthetic.values():
        if content['batch'].tactical_valid is None or bool(content['batch'].tactical_valid.any()):
            raise ValueError('Synthetic low-level windows must mask tactical supervision')
        content['batch'] = with_masks(content['batch'])
        pair_rows(content['pair_index'])
    frozen = load_saved(args.frozen)
    scale = archive['train'].physics_future.flatten(0, 1).std(dim=0).maximum(torch.tensor(CHANNEL_FLOORS))
    weights = torch.tensor(CHANNEL_WEIGHTS)
    protocol = dict(seed=args.seed, batch_size=args.batch_size, steps=args.steps, validate_every=args.validate_every,
        optimizer='AdamW', learning_rate=args.learning_rate, starting_checkpoint=dict(path=str(args.frozen), sha256=sha(args.frozen)),
        sources={path: sha(Path(path)) for path in ('world/sail_jepa.py', 'world/sail_jepa_data.py',
                                                   'scripts/prepare_sail_jepa_star_variation.py', __file__)},
        augmented_data_sha256={split: sha(path) for split, path in data_paths.items()},
        archive_data_sha256={split: sha(ARCHIVE / f'data/{split}.pt') for split in data_paths},
        arms=ARMS, normalization=dict(fields=PHYSICS_FIELDS, scales=scale.tolist(), weights=CHANNEL_WEIGHTS, floors=CHANNEL_FLOORS),
        training='Each arm receives 50% archived star windows with valid tactical labels and 50% additional windows. '
        'The archive-only arm takes additional star archives. The other arms use weather-varied pairs with tactical loss masked. '
        'The action-contrast arm additionally matches within-pair physical differences.',
        selection='Minimize the mean validation roll-out weighted MSE over archive and synthetic domains. Within each domain average '
        'direct and initial-state-anchored errors. Add 0.05 times archived tactical scaled MSE. '
        'Then select the better of both augmented candidates. The archive-only arm is the matched comparison.',
        physics_supervision='Robust normalized present-state, future-state and relative-motion losses. '
        'Zero privileged wave phase in model inputs. No future exogenous inputs to the inference predictor.',
    )
    (args.output_dir / 'models').mkdir(exist_ok=True, parents=True)
    write_json(args.output_dir / 'protocol.json', protocol)
    checkpoints = {arm: train_arm(args, arm, frozen, archive, synthetic, scale, weights, protocol) for arm in ARMS}
    selected = min(ARMS[1:], key=lambda arm: checkpoints[arm]['validation']['selection_score'])
    primary = dict(checkpoints[selected], source_checkpoint_sha256=sha(args.output_dir / 'models' / f'{selected}.pt'))
    atomic_save(primary, args.output_dir / 'model.pt')
    write_json(args.output_dir / 'checkpoint_selection.json', dict(selected=selected, selected_step=primary['selected_step'],
        validation={arm: checkpoint['validation'] for arm, checkpoint in checkpoints.items()},
        frozen_validation=validation_score(load_model(frozen),
            dict(archive=archive['validation'], synthetic=synthetic['validation']['batch']), scale, weights, args.batch_size),
        validation_protocol_sha256=sha(args.output_dir / 'protocol.json'), model_sha256=sha(args.output_dir / 'model.pt')))
    print(f'Deployment checkpoint ready: {args.output_dir / "model.pt"} ({selected}).', flush=True)
    test = endpoint_evaluation(args, frozen, checkpoints, archive, synthetic)
    write_json(args.output_dir / 'heldout_physics.json', dict(selected=selected, **test, phase_sampling=phase_sampling_note(synthetic)))
    print('Completed held-out physics and action-contrast evaluation.', flush=True)


if __name__ == '__main__':
    main()
