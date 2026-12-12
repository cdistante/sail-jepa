"""Synthetic parameter-mismatch identification; NOT calibration on real logs."""
from __future__ import annotations

import argparse
from dataclasses import asdict, replace
import hashlib
import json
from pathlib import Path
import time

import numpy as np

from scripts.train_kan_6dof import fit_model, metrics
from world import BoatAction, Current, Wave, Wind, WorldObservation
from world.casadi_6dof import forcing_vector, state_vector, substep_function
from world.fossen_6dof import BoatState6DOF, Fossen6DOFParameters, Fossen6DOFSaildroneDynamics
from world.kan_residual import FEATURE_NAMES, LOAD_NAMES
from world.kan_symbolic import distill_polynomial, export_functions, spline_function


def demo_plant_parameters():
    p = Fossen6DOFParameters()
    return replace(p, surge_resistance_table=tuple((s, f*1.35) for s, f in p.surge_resistance_table),
                   linear_surge_damping=p.linear_surge_damping*1.35,
                   quadratic_surge_damping=p.quadratic_surge_damping*1.35,
                   linear_sway_damping=p.linear_sway_damping*1.4,
                   quadratic_sway_damping=p.quadratic_sway_damping*1.4,
                   linear_yaw_damping=p.linear_yaw_damping*1.5,
                   quadratic_yaw_damping=p.quadratic_yaw_damping*1.5)


def samples(seed, count):
    """Independent randomized one-substep excitation records per episode.

    Labels come from two actual plant transitions at the same state/forcing;
    no residual formula or held-out route response is used as a training label.
    """
    rng = np.random.default_rng(seed)
    nominal, plant = Fossen6DOFSaildroneDynamics(), Fossen6DOFSaildroneDynamics(demo_plant_parameters())
    _, feature_fn = substep_function()
    x, y = [], []
    dt = nominal.parameters.max_integration_step
    inertia = np.array(nominal.parameters.effective_inertia)
    for _ in range(count):
        state = BoatState6DOF(40., 18., rng.uniform(0, 360), 0.,
                             surge_speed=rng.uniform(-.6, 3.2), sway_speed=rng.uniform(-1., 1.),
                             heave_speed=rng.uniform(-.8, .8), yaw_rate=rng.uniform(-.45, .45),
                             roll_rate=rng.uniform(-.4, .4), pitch_rate=rng.uniform(-.3, .3),
                             heel=rng.uniform(-20, 20), pitch=rng.uniform(-12, 12),
                             heave_m=rng.uniform(-.5, .5), flap=rng.uniform(-20, 20),
                             wave_phase_rad=rng.uniform(0, 2*np.pi))
        a = BoatAction(rng.uniform(-15, 15), rng.uniform(-20, 20))
        direction, speed = rng.uniform(0, 2*np.pi), rng.uniform(3, 12)
        ce, cn = rng.uniform(-.3, .3, 2)
        env = WorldObservation(np.datetime64('2026-11-22'), state,
                               Wind(speed*np.sin(direction), speed*np.cos(direction), speed, np.degrees(direction+np.pi)%360),
                               Wave(rng.uniform(.05, 1.2), rng.uniform(0, 360), rng.uniform(4, 9)),
                               Current(ce, cn, np.hypot(ce, cn), np.degrees(np.arctan2(ce, cn))%360, 0),
                               None, None, None, ())
        vector = state_vector(state, (40, 18))
        forcing = forcing_vector(env, nominal.parameters, 40)
        x.append(np.asarray(feature_fn(vector, np.radians([a.rudder, a.flap]), forcing)).ravel())
        actual = state_vector(plant.step(state, a, env, dt), (40, 18))[6:12]
        predicted = state_vector(nominal.step(state, a, env, dt), (40, 18))[6:12]
        y.append(inertia*(actual-predicted)/dt)
    return np.array(x), np.array(y)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output-dir', type=Path, required=True)
    parser.add_argument('--samples-per-episode', type=int, default=128)
    args = parser.parse_args()
    out = args.output_dir
    out.mkdir(parents=True, exist_ok=True)
    if (out/'training.json').exists():
        raise SystemExit('Choose a fresh training directory')
    data, episodes = {}, {}
    for split, seeds in [('train', range(1001, 1033)), ('validation', range(2001, 2009)), ('test', range(3001, 3009))]:
        chunks = [samples(s, args.samples_per_episode) for s in seeds]
        data[split] = tuple(np.concatenate([c[i] for c in chunks]) for i in (0, 1))
        episodes[split] = list(seeds)
        print(f'{split}: {len(data[split][0])} synthetic transitions', flush=True)
    np.savez_compressed(out/'dataset.npz', **{f'{s}_{a}': d[i] for s, d in data.items() for i, a in enumerate(('x', 'y'))})
    # A large tanh cap reduces artificial interactions introduced by inverse
    # tanh when identifying approximately additive force residuals.
    limits = np.maximum(1., np.abs(data['train'][1]).max(0)*20)
    candidates = []
    for intervals in (4, 8, 12):
        model = fit_model(*data['train'], intervals=intervals, limits=limits)
        scores = metrics(model, *data['validation'])
        active = np.array(scores['nominal_rmse']) > 1e-8
        score = np.mean(np.array(scores['corrected_rmse'])[active]/np.array(scores['nominal_rmse'])[active])
        candidates.append((score, model, scores))
    _, model, _ = min(candidates, key=lambda a: a[0])
    model.save(out/'spline_kan.npz')
    vx, vy = data['validation']
    nominal_rmse = np.sqrt(np.mean(vy**2, axis=0))
    active = nominal_rmse > 1e-8
    selection, selected, representation = [], None, 'exact_piecewise_cubic'
    original_error = np.sqrt(np.mean((model.predict(vx)-vy)**2, axis=0))
    for degree in (3, 5, 7, 9):
        distilled = distill_polynomial(model, degree)
        fidelity = np.sqrt(np.mean((distilled.predict(vx)-model.predict(vx))**2, axis=0))
        error = np.sqrt(np.mean((distilled.predict(vx)-vy)**2, axis=0))
        accepted = bool(np.all(fidelity[active] <= .03*nominal_rmse[active])
                        and np.all(error[active] <= original_error[active]+.03*nominal_rmse[active]))
        selection.append(dict(degree=degree, fidelity_rmse=fidelity.tolist(), truth_rmse=error.tolist(), accepted=accepted))
        if accepted:
            selected, representation = distilled, f'polynomial_degree_{degree}_tanh'
            distilled.save(out/'distilled_kan.json')
            break
    function = selected.casadi_function() if selected else spline_function(model)
    export_functions(function, out/'equations')
    deployed = selected or model
    timing_x = data['test'][0][:100]
    # Warm up both evaluators, then report medians, not unsupported real-time claims.
    function(timing_x[0]); model.predict(timing_x[0])
    times = {}
    for name, predict in [('numpy_spline', model.predict), ('casadi_equations', function)]:
        values = []
        for row in timing_x:
            start = time.perf_counter(); predict(row); values.append(time.perf_counter()-start)
        times[name+'_median_us'] = float(np.median(values)*1e6)
    report = dict(label_source='synthetic-parameter-mismatch', real_measurements=False,
                  description='Randomized one-step records from the same Fossen model family with fixed, disclosed damping perturbations. Not an independent high-fidelity simulator.',
                  nominal_parameters=asdict(Fossen6DOFParameters()), plant_parameters=asdict(demo_plant_parameters()),
                  episodes=episodes, feature_names=FEATURE_NAMES, load_names=LOAD_NAMES,
                  dataset_sha256=hashlib.sha256((out/'dataset.npz').read_bytes()).hexdigest(),
                  intervals=model.intervals, limits=limits.tolist(), representation=representation,
                  selection='Spline intervals and polynomial degree selected on validation only; test used once after selection.',
                  spline_candidates=[dict(intervals=m.intervals, validation=v) for _, m, v in candidates],
                  distillation_candidates=selection, timings=times,
                  spline_metrics={s: metrics(model, *d) for s, d in data.items()},
                  deployed_metrics={s: metrics(deployed, *d) for s, d in data.items()})
    (out/'training.json').write_text(json.dumps(report, indent=2, allow_nan=False)+'\n')
    print(json.dumps(dict(representation=representation, test=report['deployed_metrics']['test'], timings=times), indent=2))


if __name__ == '__main__':
    main()
