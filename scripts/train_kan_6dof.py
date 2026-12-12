"""Fit a bounded six-DOF spline KAN to independent load or transition logs.

Run from the repository root with ``python -m scripts.train_kan_6dof --help``.
The CSV contract and an end-to-end example are in docs/kan_6dof_training.md.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import tempfile

import numpy as np

from world.kan_residual import CHECKPOINT_FORMAT, FEATURE_NAMES, LOAD_NAMES, SplineKANResidual, training_design

SPLITS = ('train', 'validation', 'test')
TWIST_NAMES = FEATURE_NAMES[:6]


def load_dataset(path: Path, targets: str, inertia, max_step: float):
    if targets == 'transitions':
        mass = np.asarray(inertia, dtype=float)
        if mass.shape != (6,) or not np.isfinite(mass).all() or (mass <= 0).any():
            raise ValueError('Transition targets require six positive effective inertias in body order')
        if not np.isfinite(max_step) or max_step <= 0:
            raise ValueError('The nominal integration step must be positive')
        target_names = ('dt_s', *(f'observed_next_{key}' for key in TWIST_NAMES),
                        *(f'nominal_next_{key}' for key in TWIST_NAMES))
    else:
        target_names = LOAD_NAMES
    names = ('episode_id', 'split', *FEATURE_NAMES, *target_names)
    episodes, rows = {}, {split: [] for split in SPLITS}
    with path.open(newline='', encoding='utf-8-sig') as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames or []
        if len(set(headers)) != len(headers):
            raise ValueError('CSV column names must be unique')
        missing = set(names) - set(headers)
        if missing:
            raise ValueError(f'Missing CSV columns: {", ".join(sorted(missing))}')
        for row in reader:
            episode, split = (row[key].strip() for key in ('episode_id', 'split'))
            if not episode or split not in SPLITS or episodes.setdefault(episode, split) != split:
                raise ValueError(f'Row {reader.line_num}: missing episode, invalid split, or episode crosses splits')
            try:
                features = [float(row[key]) for key in FEATURE_NAMES]
                y = np.array([float(row[key]) for key in target_names])
            except (TypeError, ValueError) as error:
                raise ValueError(f'Row {reader.line_num}: invalid numeric field') from error
            if not np.isfinite(features).all() or not np.isfinite(y).all():
                raise ValueError(f'Row {reader.line_num}: nonfinite features or targets')
            if targets == 'transitions':
                dt = y[0]
                if not 0 < dt <= max_step * (1 + 1e-12):
                    raise ValueError(f'Row {reader.line_num}: transition must span one nominal integration substep')
                y = mass * (y[1:7] - y[7:]) / dt
                if not np.isfinite(y).all():
                    raise ValueError(f'Row {reader.line_num}: nonfinite derived load')
            rows[split].append((*features, *y))
    if not all(rows.values()):
        raise ValueError('Provide nonempty train, validation, and test splits from separate episodes')
    datasets = {}
    for split in SPLITS:
        values = np.asarray(rows.pop(split))
        datasets[split] = values[:, :len(FEATURE_NAMES)], values[:, len(FEATURE_NAMES):]
    return datasets, episodes


def fit_model(x, y, intervals=4, ridge=1e-3, limits=None, device='cpu'):
    """Fit cubic edges by ridge regression in the inverse-tanh link space."""
    if not 1 <= intervals <= 64 or not np.isfinite(ridge) or ridge <= 0:
        raise ValueError('Use 1..64 spline intervals and a positive ridge penalty')
    if device not in {'cpu', 'cuda'}:
        raise ValueError('Select cpu or cuda')
    lower, upper = x.min(axis=0), x.max(axis=0)
    peak = np.abs(y).max(axis=0)
    limits = np.maximum(1., peak * 1.25) if limits is None else np.asarray(limits, dtype=float)
    if limits.shape != peak.shape or not np.isfinite(limits).all() or (limits <= peak).any():
        raise ValueError('Each positive load cap must exceed every absolute training target on its axis')
    n_params = 1 + len(FEATURE_NAMES) * (intervals + 3)
    normal = np.eye(n_params) * ridge
    normal[0, 0] = 0.0  # Do not shrink the intercept.
    rhs = np.zeros((n_params, len(LOAD_NAMES)))
    if device == 'cuda':
        import torch
        if not torch.cuda.is_available():
            raise RuntimeError('CUDA requested but unavailable in this PyTorch installation')
        normal = torch.as_tensor(normal, device='cuda')
        rhs = torch.as_tensor(rhs, device='cuda')
    for start in range(0, len(x), 2048):
        end = start + 2048
        design = training_design(x[start:end], lower, upper, intervals)
        target = np.arctanh(y[start:end] / limits)
        if device == 'cuda':
            design = torch.as_tensor(design, device='cuda')
            target = torch.as_tensor(target, device='cuda')
        normal += design.T @ design
        rhs += design.T @ target
    solution = (torch.linalg.solve(normal, rhs).cpu().numpy() if device == 'cuda'
                else np.linalg.solve(normal, rhs))
    coeff = solution[1:].reshape(len(FEATURE_NAMES), intervals + 3, len(LOAD_NAMES))
    return SplineKANResidual(lower, upper, limits, coeff, solution[0])


def metrics(model, x, y):
    squared_error = np.zeros(len(LOAD_NAMES))
    for start in range(0, len(x), 2048):
        batch = slice(start, start + 2048)
        squared_error += np.square(model.predict(x[batch]) - y[batch]).sum(axis=0)
    return dict(rows=len(x), nominal_rmse=np.sqrt(np.mean(y ** 2, axis=0)).tolist(),
                corrected_rmse=np.sqrt(squared_error / len(x)).tolist(),
                rows_outside_training_domain=int(((x < model.lower) | (x > model.upper)).any(axis=1).sum()))


def digest(path):
    with path.open('rb') as stream:
        checksum = hashlib.sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            checksum.update(block)
    return checksum.hexdigest()


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--input', type=Path, required=True, help='Labelled CSV with episode-disjoint splits')
    parser.add_argument('--output', type=Path, required=True, help='Portable array-only NPZ checkpoint')
    parser.add_argument('--metrics', type=Path, help='Default: <output>.metrics.json')
    parser.add_argument('--label-source', required=True, choices=('measured', 'independent-simulator', 'synthetic-fixture'))
    parser.add_argument('--source-description', required=True, help='Identify hull, independent source and campaign')
    parser.add_argument('--targets', choices=('loads', 'transitions'), default='loads')
    parser.add_argument('--effective-inertia', type=float, nargs=6, help='Diagonal effective mass/inertia (kg, kg m^2), transition mode')
    parser.add_argument('--max-step', type=float, default=0.05, help='Actual nominal max integration step in seconds, transition mode')
    parser.add_argument('--intervals', type=int, default=4)
    parser.add_argument('--ridge', type=float, default=1e-3)
    parser.add_argument('--limits', type=float, nargs=6, help='Independent axis limits in N/Nm, or 1.25x training maxima with a floor of 1')
    parser.add_argument('--device', choices=('cpu', 'cuda'), default='cpu')
    args = parser.parse_args(argv)
    report_path = args.metrics or args.output.with_suffix('.metrics.json')
    if len({path.resolve() for path in (args.input, args.output, report_path)}) != 3:
        parser.error('Input, checkpoint, and metrics must be different files')
    if not args.source_description.strip():
        parser.error('--source-description requires a nonempty source identifier')
    datasets, episodes = load_dataset(args.input, args.targets, args.effective_inertia, args.max_step)
    model = fit_model(*datasets['train'], args.intervals, args.ridge, args.limits, args.device)
    scores = {split: dict(metrics(model, *datasets[split]),
                          episodes=sorted(k for k, v in episodes.items() if v == split)) for split in SPLITS}
    args.output.parent.mkdir(exist_ok=True, parents=True)
    report_path.parent.mkdir(exist_ok=True, parents=True)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temp:
        checkpoint = Path(temp) / 'model.npz'
        model.save(checkpoint)
        report = dict(format=CHECKPOINT_FORMAT, label_source=args.label_source, source=args.source_description,
                      targets=args.targets, effective_inertia=args.effective_inertia if args.targets == 'transitions' else None,
                      nominal_max_step_s=args.max_step if args.targets == 'transitions' else None,
                      input_sha256=digest(args.input), checkpoint_sha256=digest(checkpoint),
                      intervals=args.intervals, ridge=args.ridge, load_names=LOAD_NAMES,
                      feature_names=FEATURE_NAMES, limits=model.limits.tolist(),
                      limit_policy='specified' if args.limits else 'training_peak', device=args.device, splits=scores)
        with tempfile.TemporaryDirectory(dir=report_path.parent) as report_temp:
            metrics_file = Path(report_temp) / 'metrics.json'
            metrics_file.write_text(json.dumps(report, indent=2, allow_nan=False) + '\n', encoding='utf-8')
            checkpoint.replace(args.output)
            metrics_file.replace(report_path)
    print(f'Saved {args.output} and {report_path}')


if __name__ == '__main__':
    main()
