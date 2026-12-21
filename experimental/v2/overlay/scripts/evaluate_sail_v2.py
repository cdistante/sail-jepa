"""One held-out evaluation of previously selected SAIL-JEPA v2 checkpoints.

Run from the project root using python -m scripts.evaluate_sail_v2 --root ROOT.
Inputs are ROOT/data and ROOT/training. All analysis files go to ROOT/evaluation.
This script does not train, select models, change weights or roll out guidance.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import dataclass
import json
from pathlib import Path
import tempfile

import numpy as np
import torch

from scripts.collect_sail_ranking import MAXIMUM, SLEW
from scripts.prepare_sail_v2 import commands
from scripts.train_sail_v2 import ROOT, check_splits, digest, load_model, read_split, verify
from world.sail_jepa_nmpc_revised import quadratic_basis, forecast_hessian
from world.sail_jepa_v2 import V2Batch, physical_motion_cost

EPS = 1e-6
NEAR = .24
Z95 = 1.959963984540054
I, J = np.triu_indices(9, 1)
NAMES = dict(physical='Phase-blind Fossen', jepa='SAIL-JEPA v2', supervised='Supervised residual',
             no_imu='Without IMU', no_ranking='Without ranking and contrast',
             no_film='Without FiLM', absolute='Absolute-state prediction',
             persistence='Constant ground velocity')


def _read(path):
    return json.loads(path.read_text())


def _csv(path, rows):
    with path.open('w', newline='') as fp:
        out = csv.DictWriter(fp, fieldnames=list(rows[0]))
        out.writeheader()
        out.writerows(rows)


def _mean(values):
    valid = [x for x in values if x is not None]
    return float(np.mean(valid)) if valid else None


def _rms(values):
    return float(np.sqrt(np.mean(np.square(values))))


def verified_inputs(root):
    folder, training = root / 'data', root / 'training'
    design = _read(training / 'design.json')
    seal = _read(training / 'fit_verified.json')
    verify(seal['complete'] and seal['design_sha256'] == digest(training / 'design.json'), 'Unsealed model design')
    verify(check_splits(folder) == design['inventory'], 'Split fingerprints differ from training')
    for file in ('world/sail_jepa_v2.py', 'world/sail_jepa.py'):
        verify(design['sources'][file] == digest(file), 'Model source changed since training')
    keys = [(x['variant'], x['seed']) for x in seal['runs']]
    verify(len(set(keys)) == len(keys) and set(keys) == set(map(tuple, design['arms'])), 'Incomplete checkpoint set')
    seeds = sorted(seed for name, seed in keys if name == 'jepa')
    verify(seeds and seeds == sorted(seed for name, seed in keys if name == 'supervised'), 'Unpaired controls')
    models = {}
    for trial in seal['runs']:
        method, seed = trial['variant'], trial['seed']
        path = training / f'{method}_{seed}' / 'best.pt'
        verify(digest(path) == trial['trained_sha256'], f'Checkpoint changed: {path}')
        ckpt = torch.load(path, weights_only=True, map_location='cpu')
        verify((ckpt['variant'], ckpt['seed'], ckpt['epoch'], ckpt['training_sha256']) ==
               (method, seed, trial['selected_epoch'], design['inventory']['train']['sha256']),
               f'Invalid checkpoint identity: {path}')
        verify(all(ckpt['config'][k] == v for k, v in design['variants'][method].items()), 'Wrong ablation')
        verify(bool(ckpt['model']['normalizers_fitted']), 'Training scales missing')
        models[method, seed] = path
    for seed in seeds:
        paired = [r for r in seal['runs'] if r['seed'] == seed and r['variant'] in ('jepa', 'supervised')]
        for attr in ('minibatch_sha256', 'initial_sha256'):
            verify(len({r[attr] for r in paired}) == 1, 'Unmatched initialisation or order')
    return design, models, seeds


def grid_coordinates(actions, previous):
    """Use actual reachable coordinates. The middle point need not be zero."""
    controls = np.asarray(actions, dtype=np.float64)
    prev = np.asarray(previous, dtype=np.float64)
    lo, hi = np.maximum(-MAXIMUM, prev - SLEW), np.minimum(MAXIMUM, prev + SLEW)
    verify(np.all(hi > lo), 'Degenerate command intervals')
    reference = np.array([commands(x) for x in prev])
    np.testing.assert_allclose(controls, reference, rtol=0., atol=5e-8)
    coords = (reference - .5 * (hi + lo)[:, None]) / (.5 * (hi - lo)[:, None])
    verify(np.isfinite(coords).all() and np.max(np.abs(coords)) < 1 + 1e-8, 'Invalid grid coordinates')
    return coords


def project(delta, coords):
    from world.sail_v2_nmpc import bounded_correction
    beta, reasons = [], []
    for raw, x in zip(delta, coords, strict=True):
        coeff, reason, _ = bounded_correction(raw, x)
        coeff = np.asarray(coeff, dtype=np.float64)
        verify(coeff.shape == (6,) and np.isfinite(coeff).all(), 'Bad quadratic fit')
        verify(abs(coeff).sum() <= .12 + 1e-9, 'Quadratic cost exceeded the L1 cap')
        verify(np.linalg.eigvalsh(forecast_hessian(coeff)).min() > -1e-8, 'Indefinite correction')
        verify(reason == 'active' or np.count_nonzero(coeff) == 0, 'Nonzero fallback correction')
        beta.append(coeff)
        reasons.append(reason)
    beta = np.stack(beta)
    fitted = np.einsum('naj,nj->na', quadratic_basis(coords), beta)
    return fitted, beta, np.asarray(reasons)


@dataclass
class Forecast:
    state: np.ndarray
    heave_std: np.ndarray | None
    raw: np.ndarray
    bounded: np.ndarray
    beta: np.ndarray
    reasons: np.ndarray
    subgoal: np.ndarray | None


@torch.inference_mode()
def predict(model, batch, coords):
    base = batch.nominal_cost.numpy().astype(float)
    if model is None:
        return Forecast(batch.nominal[:, :, -1].numpy().astype(float), None, base, base,
                        np.zeros((len(batch), 6)), np.full(len(batch), 'physical'), None)
    model.eval()
    out = model(batch)
    delta = out.correction.numpy().astype(float)
    fitted, beta, reasons = project(delta, coords)
    subgoal = model.tactical(out.latent, batch.route_context, batch.tactical_horizon_s).subgoal
    values = (out.mean, out.std, out.scores, subgoal)
    verify(all(bool(torch.isfinite(y).all()) for y in values) and bool((out.std > 0).all()), 'Invalid model outputs')
    return Forecast(out.mean[:, :, -1].numpy().astype(float), out.std[:, :, -1, 2].numpy().astype(float),
                    base + delta, base + fitted, beta, reasons, subgoal.numpy().astype(float))


def ordering(scores, target, allowed):
    """Count ties as half credit. Exclude true ties *before* selecting near pairs."""
    gap = target[:, I] - target[:, J]
    diff = scores[:, I] - scores[:, J]
    keep = (abs(gap) > EPS) & allowed
    agreement = np.where(abs(diff) <= EPS, .5, (gap * diff > 0).astype(float))
    den = keep.sum(1)
    macro = (agreement * keep).sum(1) / np.maximum(den, 1)
    return dict(pairs=int(den.sum()),
                concordance_pct=100 * float(agreement[keep].mean()) if keep.any() else None,
                group_mean_pct=100 * float(macro[den > 0].mean()) if keep.any() else None)


def ranking(scores, target, nominal):
    near = abs(nominal[:, I] - nominal[:, J]) < NEAR
    all_pairs = ordering(scores, target, np.ones_like(near))
    close = ordering(scores, target, near)
    choices = scores.argmin(1)
    regret = target[np.arange(len(choices)), choices] - target.min(1)
    return dict(**all_pairs, near_pairs=close['pairs'], near_pct=close['concordance_pct'],
                regret=float(regret.mean()), top_pct=100 * float(np.mean(regret <= EPS)),
                changed_pct=100 * float(np.mean(choices != nominal.argmin(1))))


def accuracy(error):
    return dict(position_m=32 * _rms(np.linalg.norm(error[..., :2], axis=-1)),
                heave_m=_rms(error[..., 2]), roll_deg=_rms(np.degrees(error[..., 3])),
                pitch_deg=_rms(np.degrees(error[..., 4])))


def metrics(forecast, raw, selected):
    truth = raw['target'][selected, :, -1].astype(float)
    state = forecast.state[selected]
    cost = raw['cost'][selected].astype(float)
    nominal = raw['nominal_cost'][selected].astype(float)
    error = state - truth
    diff = accuracy(error[:, I] - error[:, J])
    zero = accuracy(truth[:, I] - truth[:, J])
    coverage = width = None
    if forecast.heave_std is not None:
        half = Z95 * forecast.heave_std[selected]
        coverage = 100. * float(np.mean(np.abs(error[..., 2]) <= half))
        width = 2. * float(half.mean())
    rank = {}
    for mode in ('raw', 'bounded'):
        vals = ranking(getattr(forecast, mode)[selected], cost, nominal)
        rank.update({mode + '_' + k: v for k, v in vals.items()})
    return dict(groups=len(truth), branches=cost.size, **accuracy(error),
                heave_coverage95_pct=coverage, heave_width95_m=width,
                **{'difference_' + k: v for k, v in diff.items()},
                **{'zero_difference_' + k: v for k, v in zero.items()}, **rank,
                active_pct=100. * float(np.mean(forecast.reasons[selected] == 'active')),
                max_beta_l1=float(abs(forecast.beta[selected]).sum(1).max()))


def tactical_metrics(est, raw, selected):
    t = raw['tactical_subgoal'][selected].astype(float)
    e = est[selected]
    # Heading features are [sin(yaw), cos(yaw)]. Use circular differences.
    dy = np.arctan2(e[:, 2], e[:, 3]) - np.arctan2(t[:, 2], t[:, 3])
    return dict(groups=len(t), position_m=1000 * _rms(np.linalg.norm((e - t)[:, :2], axis=1)),
                heading_deg=_rms(np.degrees(np.arctan2(np.sin(dy), np.cos(dy)))),
                speed_mps=_rms(e[:, 4] - t[:, 4]))


def persistence(raw):
    x = raw['telemetry'].astype(float)
    vel = (x[:, -1, :2] - x[:, -2, :2]) * (32 / 5.)
    goal = vel * raw['tactical_horizon_s'][:, None] / 1000.
    return np.column_stack((goal, x[:, -1, 5:7], np.linalg.norm(vel, axis=1)))


def combine(rows):
    """Each network seed contributes one estimate on the same held-out groups."""
    groups = {}
    for row in rows:
        key = (row['method'], row['condition'], row.get('horizon_s'))
        groups.setdefault(key, []).append(row)
    summary = []
    for (name, condition, horizon), members in groups.items():
        row = dict(method=name, condition=condition, seed_count=sum(x['seed'] is not None for x in members))
        for k in members[0]:
            if k in ('method', 'condition', 'seed'):
                continue
            values = [m[k] for m in members]
            if k in ('groups', 'branches', 'horizon_s', 'bounded_pairs', 'bounded_near_pairs', 'raw_pairs', 'raw_near_pairs'):
                verify(len(set(values)) == 1, 'Comparison subsets are not matched across seeds')
                row[k] = values[0]
            elif k == 'max_beta_l1':
                row[k] = max(values)
            else:
                row[k] = _mean(values)
        summary.append(row)
    return summary


def paired(rows, seeds):
    out = []
    for condition in dict.fromkeys(x['condition'] for x in rows):
        cell = {(r['method'], r['seed']):r for r in rows if r['condition'] == condition}
        for seed in seeds:
            jepa = cell['jepa', seed]
            for ref in ('supervised', 'physical'):
                other = cell[ref, seed if ref != 'physical' else None]
                effect = {}
                for name in ('position_m', 'heave_m', 'roll_deg', 'pitch_deg', 'heave_coverage95_pct',
                             'heave_width95_m', 'difference_position_m', 'raw_concordance_pct',
                             'bounded_concordance_pct', 'bounded_near_pct', 'bounded_regret'):
                    effect[name] = jepa[name] - other[name] if None not in (jepa[name], other[name]) else None
                out.append(dict(condition=condition, seed=seed, first='jepa', second=ref, **effect))
    return out


def evaluate(root):
    design, models, seeds = verified_inputs(root)
    raw = read_split(root / 'data', 'test')
    b = V2Batch.from_mapping(raw)
    coords = grid_coordinates(raw['commands'], raw['previous'])
    # The control penalty cancels between nominal and realized costs for the same action.
    delta = (physical_motion_cost(b.target, b.direction, b.cross0)
             - physical_motion_cost(b.nominal, b.direction, b.cross0))
    max_error = float((delta - (b.cost - b.nominal_cost)).abs().max())
    verify(max_error < 1.e-4, 'Motion cost does not match the rollout labels')
    masks = {'all': np.ones(len(b), dtype=bool)}
    for condition in np.unique(raw['variant']):
        masks[str(condition)] = raw['variant'] == condition
    eligible = raw['tactical_valid'].astype(bool)
    horizons = (300, 600, 900)
    verify(np.isin(raw['tactical_horizon_s'], horizons).all(), 'Unexpected tactical horizon')
    verify(np.isfinite(raw['tactical_subgoal'][eligible]).all(), 'Missing tactical labels')
    rows, tactical, gates = [], [], []
    for (name, seed), checkpoint in {(('physical', None)): None, **models}.items():
        model = load_model(checkpoint) if checkpoint else None
        forecast = predict(model, b, coords)
        goals = forecast.subgoal if model is not None else persistence(raw)
        for condition, mask in masks.items():
            label = dict(method=name, seed=seed, condition=condition)
            rows.append(dict(**label, **metrics(forecast, raw, mask)))
            counts = dict(Counter(forecast.reasons[mask].tolist()))
            gates.append(dict(**label, counts=counts))
            for h in horizons:
                valid = mask & eligible & (raw['tactical_horizon_s'] == h)
                if valid.any():
                    tactical.append(dict(method=name if model else 'persistence', seed=seed,
                                         condition=condition, horizon_s=h,
                                         **tactical_metrics(goals, raw, valid)))
    metadata = dict(test=design['inventory']['test'], paired_seeds=seeds,
                    max_motion_cost_discrepancy=max_error, nominal_near_gap=NEAR, tie_tolerance=EPS,
                    projection_l1_limit=.12, each_seed_evaluated_on_same_groups=True,
                    source_sha256={str(p): digest(p) for p in (Path(__file__), Path('world/sail_v2_nmpc.py'),
                                   Path('world/sail_jepa_nmpc_revised.py'), Path('world/sail_jepa_nmpc.py'))},
                    fit_sha256=digest(root / 'training' / 'fit_verified.json'),
                    design_sha256=digest(root / 'training' / 'design.json'))
    return dict(metadata=metadata, summary=combine(rows), per_seed=rows,
                tactical=combine(tactical), tactical_per_seed=tactical, paired=paired(rows, seeds), gates=gates)


def fmt(value, digits=3):
    return '—' if value is None else f'{value:.{digits}f}'


def report(result):
    info = result['metadata']
    test = info['test']
    rows = result['summary']
    overall = [r for r in rows if r['condition'] == 'all']
    seeds = info['paired_seeds']
    first = seeds[0]
    lines = [
        '# SAIL-JEPA v2 held-out command and forecast evaluation', '',
        f"Test routes — {', '.join(test['routes'])}. Dates — {', '.join(test['dates'])}.",
        f"Each of {test['n_groups']} observed states has nine commands held for 20 s "
        f"({test['branches']} simulated branches). All models use identical observations and commands. "
        "The phase-blind calibrated Fossen model has no hidden wave phase or privileged vertical state.",
        '',
        f"Learned results average metrics across matched seeds {', '.join(map(str, seeds))} for the full "
        f"and supervised models. Ablations use only seed {first}. Counts refer to unique groups or branches. "
        "Branches, pairs and repeated model seeds are not independent voyages.", '',
        '## Forecasts at 20 seconds', '',
        'Position is the root mean squared horizontal distance. The heave interval uses the predicted '
        'Gaussian mean and standard deviation. Width is the average full width. The deterministic baseline '
        'has no predictive interval. Difference error compares changes between commands from the same state.', '',
        '| Model | Position (m) | Heave (m) | Roll (°) | Pitch (°) | Heave 95% coverage | Width (m) | Position difference (m) |',
        '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in overall:
        coverage = '—' if r['heave_coverage95_pct'] is None else fmt(r['heave_coverage95_pct'], 1) + '%'
        lines.append(f"| {NAMES[r['method']]} | {fmt(r['position_m'])} | {fmt(r['heave_m'])} | "
                     f"{fmt(r['roll_deg'])} | {fmt(r['pitch_deg'])} | {coverage} | {fmt(r['heave_width95_m'])} | "
                     f"{fmt(r['difference_position_m'])} |")
    lines += ['', f"Predicting the same position for all commands gives a difference RMSE of "
              f"{fmt(overall[0]['zero_difference_position_m'])} m.", '',
              '## Command ranking', '',
              f"Agreement uses {overall[0]['raw_pairs']} within-state pairs. Actual cost ties within 10⁻⁶ are excluded. "
              f"Predicted ties receive half credit. The near subset includes {overall[0]['raw_near_pairs']} pairs "
              "whose absolute nominal cost gap is below 0.24. Regret is the realized cost of the selected "
              "command minus the lowest realized cost among the nine commands, averaged across states.", '',
              'Raw scores add the full correction to the nominal cost. Bounded scores use the same screened '
              'positive-semidefinite quadratic fit as the controller and revert to nominal when rejected. '
              'Active counts accepted fits. Changed counts changes in the minimum-cost grid command relative '
              'to the physical baseline. The coefficient column is the largest L1 norm across groups and seeds.', '',
              '| Model | Raw (%) | Bounded (%) | Raw near (%) | Bounded near (%) | Raw regret | Bounded regret | Active (%) | Changed (%) | Max ‖β‖₁ |',
              '|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|']
    for r in overall:
        lines.append(f"| {NAMES[r['method']]} | {fmt(r['raw_concordance_pct'], 2)} | "
                     f"{fmt(r['bounded_concordance_pct'], 2)} | {fmt(r['raw_near_pct'], 2)} | "
                     f"{fmt(r['bounded_near_pct'], 2)} | {fmt(r['raw_regret'], 5)} | {fmt(r['bounded_regret'], 5)} | "
                     f"{fmt(r['active_pct'], 1)} | {fmt(r['bounded_changed_pct'], 1)} | {fmt(r['max_beta_l1'], 5)} |")
    lines += ['', '## Matched comparisons', '',
              'Differences are SAIL-JEPA v2 minus the indicated reference. Positive agreement and negative '
              'errors or regret favor SAIL-JEPA v2. Each row uses the same held-out groups.', '',
              '| Seed | Reference | Δ position (m) | Δ heave (m) | Δ roll (°) | Δ pitch (°) | Δ bounded agreement (pp) | Δ bounded regret |',
              '|---:|---|---:|---:|---:|---:|---:|---:|']
    for r in result['paired']:
        if r['condition'] == 'all':
            lines.append(f"| {r['seed']} | {NAMES[r['second']]} | {fmt(r['position_m'], 4)} | "
                         f"{fmt(r['heave_m'], 4)} | {fmt(r['roll_deg'], 4)} | {fmt(r['pitch_deg'], 4)} | "
                         f"{fmt(r['bounded_concordance_pct'], 3)} | {fmt(r['bounded_regret'], 5)} |")
    lines += ['', f'### Matched ablations at seed {first}', '',
              '| Model | Position (m) | Heave (m) | Roll (°) | Pitch (°) | Raw (%) | Bounded (%) | Bounded regret |',
              '|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in result['per_seed']:
        if r['condition'] == 'all' and r['seed'] == first:
            lines.append(f"| {NAMES[r['method']]} | {fmt(r['position_m'])} | {fmt(r['heave_m'])} | "
                         f"{fmt(r['roll_deg'])} | {fmt(r['pitch_deg'])} | {fmt(r['raw_concordance_pct'], 2)} | "
                         f"{fmt(r['bounded_concordance_pct'], 2)} | {fmt(r['bounded_regret'], 5)} |")
    lines += ['', '## Breakdown by plant condition', '',
              '| Condition | Model | Groups | Position (m) | Heave (m) | Roll (°) | Pitch (°) | Bounded (%) | Bounded regret |',
              '|---|---|---:|---:|---:|---:|---:|---:|---:|']
    for r in sorted(rows, key=lambda x: x['condition']):
        if r['condition'] != 'all' and r['method'] in ('physical', 'supervised', 'jepa'):
            lines.append(f"| {r['condition']} | {NAMES[r['method']]} | {r['groups']} | {fmt(r['position_m'])} | "
                         f"{fmt(r['heave_m'])} | {fmt(r['roll_deg'])} | {fmt(r['pitch_deg'])} | "
                         f"{fmt(r['bounded_concordance_pct'], 2)} | {fmt(r['bounded_regret'], 5)} |")
    lines += ['', '## Tactical forecasts', '',
              f"The heading-hold simulation supplies {test['tactical_n']} valid subgoals. Each group has one "
              "assigned horizon. Unsafe continuations are excluded. The constant-velocity reference extrapolates "
              "the last five seconds of ground displacement and holds heading. All entries are RMSE.", '',
              '| Horizon (min) | Model | Groups | Position (m) | Heading (°) | Speed (m/s) |',
              '|---:|---|---:|---:|---:|---:|']
    for r in sorted(result['tactical'], key=lambda x: x['horizon_s']):
        if r['condition'] == 'all':
            lines.append(f"| {r['horizon_s'] // 60} | {NAMES[r['method']]} | {r['groups']} | "
                         f"{fmt(r['position_m'], 1)} | {fmt(r['heading_deg'], 2)} | {fmt(r['speed_mps'])} |")
    lines += ['', '## Scope', '',
              'These tests rank nine feasible commands offline. They do not execute IPOPT, update a slow '
              'online context, select tacks, or demonstrate route completion, safety or faster voyages. '
              'The weather inputs use the latest valid archived fields at prediction time. Historical '
              'publication times are not independently established. The command grids and tactical '
              'continuations use the same locally held bulletin.', '',
              'The CSV files preserve individual seeds, plant conditions and tactical horizons. '
              'The JSON file also records checkpoint and split fingerprints through the training receipts, '
              'the cost audit, and the gate outcomes.', '']
    return '\n'.join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--root', type=Path, default=ROOT)
    parser.add_argument('--output', type=Path, help='Default is ROOT/evaluation')
    args = parser.parse_args()
    torch.set_num_threads(1)
    result = evaluate(args.root)
    out = args.output or args.root / 'evaluation'
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as tmp:
        folder = Path(tmp)
        for filename, key in [('metrics', 'per_seed'), ('summary', 'summary'), ('paired', 'paired'),
                              ('tactical', 'tactical'), ('tactical_per_seed', 'tactical_per_seed')]:
            if result[key]:
                _csv(folder / (filename + '.csv'), result[key])
        (folder / 'report.md').write_text(report(result), encoding='utf-8')
        (folder / 'metrics.json').write_text(json.dumps(result, indent=2, allow_nan=False) + '\n')
        for path in sorted(folder.iterdir(), key=lambda p: p.name == 'metrics.json'):
            path.replace(out / path.name)
    print(f"Held-out evaluation saved to {out / 'report.md'}")


if __name__ == '__main__':
    main()
