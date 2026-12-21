"""Probe forecast-integrated NMPC on matched, held-out sailing states."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_greybox_routes import sha, write_json
from scripts.benchmark_sail_jepa import ChartSafety
from scripts.benchmark_sail_jepa_nmpc import MODEL, REFERENCE, ROOT, load_model
from scripts.prepare_jepa_weather import boat_from_vector
from world._geo import METRES_PER_DEGREE_LATITUDE as M
from world.casadi_6dof import forcing_vector
from world.jepa_dynamics_control import DissipativeNMPC
from world.sail_jepa import ObservationBatch
from world.sail_jepa_data import SailJEPADataset
from world.sail_jepa_nmpc import (
    LOCAL_NODES, ForecastCostConfig, ForecastIntegratedNMPC, fit_local_objective,
    forecast_action_scores, quadratic_basis,
)
from world.sail_jepa_nmpc_kernel import SailJEPANMPCKernel


OFF_GRID = np.array(list(product((-.8, -.4, .4, .8), repeat=2)))
CENTER_NODE = int(np.flatnonzero((LOCAL_NODES == 0).all(axis=1))[0])
MATERIAL_COMMAND_DEG = .01
COST_TOLERANCE = 1e-6


def distribution(values):
    a = np.asarray(values, dtype=float)
    return dict(count=len(a), mean=float(a.mean()), rmse=float(np.sqrt(np.mean(a**2))),
                min=float(a.min()), p50=float(np.quantile(a, .50)), p95=float(np.quantile(a, .95)), max=float(a.max()))


def observation_at(episode, state_index, history):
    packet = episode.observation(state_index, history, state_index)
    return ObservationBatch(**{key: torch.as_tensor(value).unsqueeze(0) for key, value in packet.items()})


@torch.inference_mode()
def evaluate_surrogate(model, kernel, config, observation, previous, direction, baseline, integrated):
    _, _, center, scale = kernel.feasible_coordinates(previous)
    latent = model.encode(observation)
    grid_commands = center + scale * LOCAL_NODES
    scores, progress, uncertainty = forecast_action_scores(model, latent, grid_commands, direction, config)
    fit, fit_error = fit_local_objective(scores, config.cost_limit)
    unconstrained, _ = fit_local_objective(scores, float('inf'))
    points = np.vstack((OFF_GRID, (baseline - center) / scale, (integrated - center) / scale))
    truth, _, _ = forecast_action_scores(model, latent, center + scale * points, direction, config)
    # Anchor both evaluations at the current feasible midpoint. A constant
    # translation of the score cannot change the IPOPT minimizer.
    target = truth - scores[CENTER_NODE]
    deployed_error = quadratic_basis(points) @ fit - target
    raw_error = quadratic_basis(points) @ unconstrained - target
    forecast_span = float(np.ptp(scores))
    return dict(
        fitted_grid_rmse=fit_error, score_range=forecast_span,
        expected_progress_range_m=float(np.ptp(progress)),
        uncertainty_range=float(np.ptp(uncertainty)),
        coefficients_l1=float(abs(fit).sum()), coefficient_cap_applied=bool(abs(unconstrained).sum() > config.cost_limit),
        checker_deployed_errors=deployed_error[:-2].tolist(), checker_uncapped_errors=raw_error[:-2].tolist(),
        checker_error_rmse=float(np.sqrt(np.mean(deployed_error[:-2]**2))),
        relative_checker_rmse=float(np.sqrt(np.mean(deployed_error[:-2]**2)) / max(forecast_span, 1e-7)),
        calibrated_selected_command_error=float(deployed_error[-2]),
        integrated_selected_command_error=float(deployed_error[-1]),
        neural_score_gain=float(truth[-2] - truth[-1]),
        polynomial_score_gain=float((quadratic_basis(points[-2]) - quadratic_basis(points[-1])) @ fit),
    )


def sample_case(model, physical, kernel, controller, case, observation, elapsed, chart):
    cold = perf_counter()
    calibrated, physical_path = physical.choose(*case)
    calibrated_diag = dict(physical.last_diagnostics)
    calibrated_seconds = perf_counter() - cold
    zero, zero_path = kernel.choose(*case)
    zero_diag = dict(kernel.last_diagnostics)
    equivalence = dict(
        commands_exact=bool(np.array_equal(calibrated, zero)),
        states_exact=bool(np.array_equal(physical_path, zero_path)),
        costs_exact=bool(calibrated_diag['cost'] == zero_diag['cost']),
        command_delta_deg=np.degrees(zero - calibrated).tolist(),
        fallback_matches=bool(calibrated_diag['fallback'] == zero_diag['fallback']),
    )

    # The primary comparison includes the same chart feasibility for both
    # arms. Retain the unfiltered zero check above for arithmetic validation.
    calibrated_chart_fallback = not chart.path_safe(physical_path[:2].T)
    if calibrated_chart_fallback:
        began = perf_counter()
        calibrated, physical_path = kernel.choose(*case, path_safe=chart.path_safe)
        calibrated_diag = dict(kernel.last_diagnostics)
        calibrated_seconds += perf_counter() - began
    integrated, path = controller.choose(observation, *case, elapsed=elapsed, path_safe=chart.path_safe)
    integrated_diag = dict(controller.last_diagnostics)
    if not chart.path_safe(path[:2].T) or not chart.path_safe(physical_path[:2].T):
        raise RuntimeError('The matched-state optimizer returned a chart-infeasible path')

    coeff = integrated_diag.get('forecast_coefficients')
    params, _, _ = kernel.pack_parameters(*case, coefficients=coeff)
    zero_params, _, _ = kernel.pack_parameters(*case)
    # Cross-score both commands in the same graph with the same held forcing.
    augmented_at_calibrated = float(kernel.rollout(calibrated, params)[1])
    augmented_at_integrated = float(kernel.rollout(integrated, params)[1])
    base_at_calibrated = float(kernel.rollout(calibrated, zero_params)[1])
    base_at_integrated = float(kernel.rollout(integrated, zero_params)[1])
    direction = case[-2] / np.linalg.norm(case[-2])
    surrogate = evaluate_surrogate(model, kernel, controller.config, observation, case[-1], direction, calibrated, integrated)
    return dict(
        calibrated_command_deg=np.degrees(calibrated).tolist(), integrated_command_deg=np.degrees(integrated).tolist(),
        command_delta_deg=np.degrees(integrated - calibrated).tolist(),
        calibrated_chart_fallback=calibrated_chart_fallback,
        physical_cost_at_calibrated=base_at_calibrated, physical_cost_at_integrated=base_at_integrated,
        augmented_cost_at_calibrated=augmented_at_calibrated, augmented_cost_at_integrated=augmented_at_integrated,
        physical_cost_sacrifice=base_at_integrated - base_at_calibrated,
        augmented_objective_gain=augmented_at_calibrated - augmented_at_integrated,
        calibrated_ms=calibrated_seconds * 1000, integrated_ms=integrated_diag['seconds'] * 1000,
        calibrated=calibrated_diag, integrated=integrated_diag, zero=zero_diag,
        zero_kernel_equivalence=equivalence, surrogate=surrogate,
    )


def summarize(records):
    delta = np.array([r['command_delta_deg'] for r in records])
    maximum = np.max(abs(delta), axis=1)
    eq = [r['zero_kernel_equivalence'] for r in records]
    gain = np.array([r['augmented_objective_gain'] for r in records])
    sacrifice = np.array([r['physical_cost_sacrifice'] for r in records])
    surrogates = [r['surrogate'] for r in records]
    return dict(
        command_delta=dict(paired_count=len(records), threshold_deg=MATERIAL_COMMAND_DEG,
            count_over_point_zero_one_deg=int(np.sum(maximum > MATERIAL_COMMAND_DEG)),
            fraction_over_point_zero_one_deg=float(np.mean(maximum > MATERIAL_COMMAND_DEG)),
            rmse_deg=np.sqrt(np.mean(delta**2, axis=0)).tolist(), max_abs_deg=np.max(abs(delta), axis=0).tolist()),
        cost_tradeoff=dict(physical_cost_sacrifice=distribution(sacrifice), augmented_objective_gain=distribution(gain),
            tolerance=COST_TOLERANCE, integrated_better_on_augmented_cost=int(np.sum(gain > COST_TOLERANCE)),
            integrated_worse_on_augmented_cost=int(np.sum(gain < -COST_TOLERANCE)),
            augmented_cost_ties=int(np.sum(abs(gain) <= COST_TOLERANCE)),
            integrated_higher_physical_cost=int(np.sum(sacrifice > COST_TOLERANCE))),
        zero_kernel_equivalence=dict(
            command_exact=sum(row['commands_exact'] for row in eq), state_exact=sum(row['states_exact'] for row in eq),
            cost_exact=sum(row['costs_exact'] for row in eq), fallback_matches=sum(row['fallback_matches'] for row in eq),
            largest_command_difference_deg=float(np.max(abs(np.array([x['command_delta_deg'] for x in eq]))))),
        off_grid_surrogate=dict(
            checker_points_per_state=len(OFF_GRID),
            foreground_cost_span=distribution([x['score_range'] for x in surrogates]),
            grid_fit_rmse=distribution([x['fitted_grid_rmse'] for x in surrogates]),
            pooled_deployed_checker_error=distribution(np.array([x['checker_deployed_errors'] for x in surrogates]).ravel()),
            pooled_uncapped_checker_error=distribution(np.array([x['checker_uncapped_errors'] for x in surrogates]).ravel()),
            relative_checker_rmse=distribution([x['relative_checker_rmse'] for x in surrogates]),
            integrated_selected_command_error=distribution([x['integrated_selected_command_error'] for x in surrogates]),
            calibrated_selected_command_error=distribution([x['calibrated_selected_command_error'] for x in surrogates]),
            expected_progress_range_m=distribution([x['expected_progress_range_m'] for x in surrogates]),
            uncertainty_range=distribution([x['uncertainty_range'] for x in surrogates]),
            neural_score_gain_at_selected_commands=distribution([x['neural_score_gain'] for x in surrogates]),
            polynomial_score_gain_at_selected_commands=distribution([x['polynomial_score_gain'] for x in surrogates]),
            capped_local_polynomials=sum(x['coefficient_cap_applied'] for x in surrogates)),
        solver={arm: dict(status_counts=dict(Counter(r[arm]['status'] for r in records)),
                          solver_fallbacks=sum(r[arm]['fallback'] for r in records),
                          iterations=distribution([r[arm]['iterations'] for r in records]))
                for arm in ('calibrated', 'integrated', 'zero')},
        forecast_active=sum(r['integrated']['forecast_active'] for r in records),
        calibrated_chart_fallbacks=sum(r['calibrated_chart_fallback'] for r in records),
        latency_ms=dict(calibrated=distribution([r['calibrated_ms'] for r in records]),
                        integrated=distribution([r['integrated_ms'] for r in records])),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--samples', type=int, default=96)
    parser.add_argument('--model', type=Path, default=MODEL)
    parser.add_argument('--output', type=Path, default=ROOT / 'matched_forecast_probe.json')
    args = parser.parse_args()
    if args.samples < 1:
        parser.error('Choose a positive number of matched states')
    model = load_model(args.model)
    torch.set_num_threads(1)
    config = ForecastCostConfig()
    physical = DissipativeNMPC(REFERENCE / 'compiled')
    kernel = SailJEPANMPCKernel(ROOT / 'compiled')
    controller = ForecastIntegratedNMPC(model, physical, kernel, config)
    dataset = SailJEPADataset('test', samples_per_route=args.samples)
    records = []
    try:
        charts = {}
        for episode_index, index, _ in dataset.windows:
            episode = dataset.episodes[episode_index]
            position = episode.states[index].copy()
            elapsed = float(episode.times[index])
            leg = int(episode.leg[index])
            world = episode.builder.world
            previous = np.array([np.radians(episode.actions[index - 1, 0]), position[13]])
            observed = world.observe(boat_from_vector(position, episode.origin),
                                     episode.start + np.timedelta64(int(elapsed), 's'))
            forcing = forcing_vector(observed, physical.parameters, episode.origin[0])
            anchor = episode.points[leg]
            direction = episode.points[leg + 1] - anchor
            case = position, forcing, anchor, direction, previous
            packet = observation_at(episode, index, dataset.history_steps)
            if episode_index not in charts:
                scale = M * np.array([1., np.cos(np.radians(episode.origin[0]))])
                charts[episode_index] = ChartSafety(world.bathymetry, np.array(episode.origin), scale)
            chart = charts[episode_index]
            row = sample_case(model, physical, kernel, controller, case, packet, elapsed, chart)
            row.update(route=episode.route, elapsed_s=elapsed, trace_index=int(index), waypoint_index=leg + 1,
                       observed_at_utc=str(observed.time), start_state=position.tolist(),
                       held_weather_forcing_vector=forcing.tolist(), previous_command_deg=np.degrees(previous).tolist(),
                       common_reference_anchor_ne_m=anchor.tolist(), common_reference_direction=direction.tolist())
            records.append(row)
        args.output.parent.mkdir(exist_ok=True, parents=True)
        write_json(args.output, dict(
            samples=len(records), source='Held-out archived offshore star route', provenance=dataset.provenance,
            layout='Common fixed GPX leg anchor and direction at every matched state. The tactical guide and route '
                   'rollout are outside this isolated control comparison. Physical forecasts use the full recorded '
                   'initial state, including wave phase, and archive forcing held at the current time. Neural '
                   'forecasts use causal observation packets and the four-step held action.',
            objective_comparison='Positive augmented gain favors the integrated command in the same augmented graph. '
                                 'Positive physical sacrifice favors the calibrated command in the physical-only graph.',
            off_grid_method='Sixteen interior unfit points per state plus the two selected commands. Direct neural '
                            'scores and the deployed quadratic are compared relative to the feasible midpoint.',
            latency_scope='Shared CPU wall time for the optimizer and any integrated neural score preparation. '
                          'Observation preparation, diagnostics and the additional off-grid probes are excluded.',
            model=dict(path=str(args.model), sha256=sha(args.model)),
            multiday_physics_reference='runs/sail-jepa-star-variation-20261209/multiday/heldout_physics.json',
            config=asdict(config), sources={p: sha(Path(p)) for p in (str(Path(__file__)), 'world/sail_jepa_nmpc.py',
                         'world/sail_jepa_nmpc_kernel.py', 'world/sail_jepa_data.py')},
            **summarize(records), records=records,
        ))
    finally:
        dataset.close()
    print(f'Wrote {len(records)} independently matched states to {args.output}.', flush=True)


if __name__ == '__main__':
    main()
