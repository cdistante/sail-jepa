"""Fine-tune SAIL-JEPA on dated, time-varying archived conditions over the star."""

from __future__ import annotations

import argparse
from datetime import date
import json
from pathlib import Path

import torch

from scripts.benchmark_greybox_routes import sha, write_json
from scripts.train_sail_jepa import atomic_save, map_batch
from scripts.retrain_sail_jepa_star_variation import (
    ARCHIVE, ARMS, CHANNEL_FLOORS, CHANNEL_WEIGHTS, FROZEN, ROOT,
    endpoint_evaluation, load_archive, load_model, load_saved, pair_rows,
    phase_sampling_note, prediction_scores, predictions, rmse_rows, train_arm,
    validation_score, with_masks,
)
from world.sail_jepa import PHYSICS_FIELDS


DEST = ROOT / 'multiday'
LAST_WARM_START_TRAIN_DAY = date(2026, 11, 22)


def pair_dates(content):
    records = sorted(content['metadata']['pair_records'], key=lambda row: row['pair_index'])
    if [r['pair_index'] for r in records] != torch.unique(content['pair_index']).tolist():
        raise ValueError('Day metadata does not match the paired cache rows')
    possible_keys = ('day', 'launch_day', 'weather_day', 'archive_day', 'weather_date', 'date_utc')
    for key in possible_keys:
        if all(key in row for row in records):
            return [date.fromisoformat(str(row[key])[:10]).isoformat() for row in records]
    raise ValueError('Missing date metadata in multiday paired weather cache')


def check_dates(data):
    days = {split: sorted(set(pair_dates(content))) for split, content in data.items()}
    train_days = set(days['train'])
    validation_days = set(days['validation'])
    test_days = set(days['test'])
    if train_days & validation_days or train_days & test_days or validation_days & test_days:
        raise ValueError('Weather archive dates overlap across train, validation and test')
    if any(date.fromisoformat(day) <= LAST_WARM_START_TRAIN_DAY for day in validation_days | test_days):
        raise ValueError('Held-out weather date overlaps the original checkpoint pretraining calendar')
    return days


def readable_score(values):
    # The shared trainer calls its counterfactual branch "synthetic" because
    # it was introduced for synthetic weather. This run uses archived forcing
    # over simulator trajectories. Expose that distinction in final artifacts.
    return {('dated_replay_weighted_mse' if k == 'synthetic_weighted_mse' else k): v for k, v in values.items()}


def daily_scores(content, checkpoints, training, batch_size):
    dates = pair_dates(content)
    rows = pair_rows(content['pair_index'])
    batch = content['batch']
    means = training.physics_future.mean(dim=0)
    model_outputs = {arm: predictions(load_model(checkpoint), batch, batch_size) for arm, checkpoint in checkpoints.items()}
    scores = {}
    for day in sorted(set(dates)):
        indices = rows[torch.tensor([item == day for item in dates])].flatten()
        sample = map_batch(lambda x: x[indices], batch)
        target, valid = sample.physics_future, sample.low_valid
        scores[day] = dict(
            calibrated_fossen_fixed_present_weather=rmse_rows(content['physics_nominal_future'][indices], target, valid),
            training_horizon_mean=rmse_rows(means.expand_as(target), target, valid),
            current_state_persistence=rmse_rows(sample.physics_current[:, None].expand_as(target), target, valid),
        )
        for arm, outputs in model_outputs.items():
            subset = {key: value[indices] for key, value in outputs.items()}
            scores[day][arm] = prediction_scores(subset, sample)
    return scores


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, default=DEST)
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
    if (args.output_dir / 'model.pt').exists():
        parser.error('Choose a new output directory to preserve the existing deployment checkpoint')
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    archive = {split: with_masks(batch) for split, batch in load_archive().items()}
    data_paths = {split: args.output_dir / f'data/{split}.pt' for split in ('train', 'validation', 'test')}
    manifest_path = args.output_dir / 'data/manifest.json'
    manifest = json.loads(manifest_path.read_text())
    data_digests = {split: sha(path) for split, path in data_paths.items()}
    for split, digest in data_digests.items():
        if manifest['splits'][split]['sha256'] != digest:
            raise ValueError(f'{split} does not match the weather data manifest')
    data = {split: load_saved(path) for split, path in data_paths.items()}
    for content in data.values():
        tactic = content['batch'].tactical_valid
        if tactic is None or bool(tactic.any()):
            raise ValueError('Local dated replay cannot supply six-hour tactical training targets')
        content['batch'] = with_masks(content['batch'])
    days = check_dates(data)
    frozen = load_saved(args.frozen)
    scale = archive['train'].physics_future.flatten(0, 1).std(dim=0).maximum(torch.tensor(CHANNEL_FLOORS))
    weights = torch.tensor(CHANNEL_WEIGHTS)
    source_files = ('world/sail_jepa.py', 'world/sail_jepa_data.py', 'scripts/train_sail_jepa.py',
                    'scripts/prepare_sail_jepa_star_archive_days.py',
                    'scripts/retrain_sail_jepa_star_variation.py', __file__)
    protocol = dict(seed=args.seed, batch_size=args.batch_size, steps=args.steps, validate_every=args.validate_every,
        optimizer='AdamW', learning_rate=args.learning_rate, starting_checkpoint=dict(path=str(args.frozen), sha256=sha(args.frozen)),
        sources={path: sha(Path(path)) for path in source_files},
        augmented_data_sha256=data_digests,
        archived_tactical_cache_sha256={split: sha(ARCHIVE / f'data/{split}.pt') for split in data_paths},
        dated_data_manifest_sha256=sha(manifest_path),
        weather_archive_dates=days, warm_start_train_exposure_through=LAST_WARM_START_TRAIN_DAY.isoformat(),
        arms=ARMS, normalization=dict(fields=PHYSICS_FIELDS, scales=scale.tolist(), weights=CHANNEL_WEIGHTS, floors=CHANNEL_FLOORS),
        training='Every minibatch uses half archived training-star windows. Additional windows come from the same '
        'archived star in the archive-only arm and from dated replay with observed archived forcing in the augmented arms. '
        'Dated rollouts supervise 5–30 s motion. Archived complete star data supervise 10 min–6 h tactical prediction.',
        selection='Minimize 50/50 mean archived validation route and dated-weather validation weighted low-level MSE '
        'with both direct and initial-state-anchored errors. Add 0.05 times archived tactical scaled MSE. '
        'Select deployment among the two augmented variants. Extra training budget is matched to archive-only.',
        internal_shared_trainer_domain_key='synthetic_weighted_mse denotes integrated simulator states under dated archived weather',
    )
    (args.output_dir / 'models').mkdir(exist_ok=True, parents=True)
    write_json(args.output_dir / 'protocol.json', protocol)
    checkpoints = {arm: train_arm(args, arm, frozen, archive, data, scale, weights, protocol) for arm in ARMS[1:]}
    selected = min(ARMS[1:], key=lambda arm: checkpoints[arm]['validation']['selection_score'])
    winner = checkpoints[selected]
    primary = dict(winner, validation=readable_score(winner['validation']), weather_archive_dates=days,
                   source_checkpoint_sha256=sha(args.output_dir / 'models' / f'{selected}.pt'))
    atomic_save(primary, args.output_dir / 'model.pt')
    selection = dict(selected=selected, selected_step=primary['selected_step'], weather_archive_dates=days,
        validation={arm: readable_score(checkpoint['validation']) for arm, checkpoint in checkpoints.items()},
        frozen_validation=readable_score(validation_score(load_model(frozen),
            dict(archive=archive['validation'], synthetic=data['validation']['batch']), scale, weights, args.batch_size)),
        validation_protocol_sha256=sha(args.output_dir / 'protocol.json'), model_sha256=sha(args.output_dir / 'model.pt'))
    write_json(args.output_dir / 'checkpoint_selection.json', selection)
    print(f'Dated weather deployment ready: {args.output_dir / "model.pt"} ({selected}).', flush=True)
    checkpoints[ARMS[0]] = train_arm(args, ARMS[0], frozen, archive, data, scale, weights, protocol)
    selection['validation'][ARMS[0]] = readable_score(checkpoints[ARMS[0]]['validation'])
    write_json(args.output_dir / 'checkpoint_selection.json', selection)
    test = endpoint_evaluation(args, frozen, checkpoints, archive, data)
    test['domains']['heldout_dates'] = test['domains'].pop('synthetic')
    by_day = daily_scores(data['test'], dict(frozen=frozen, **checkpoints), data['train']['batch'], args.batch_size)
    write_json(args.output_dir / 'heldout_physics.json', dict(selected=selected, **test, heldout_date_metrics=by_day,
        weather_archive_dates=days, phase_sampling=phase_sampling_note(data)))
    print('Completed held-out day, physical-state and action-contrast evaluation.', flush=True)


if __name__ == '__main__':
    main()
