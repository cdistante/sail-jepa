"""Compare IPOPT budgets on identical archived SAIL-JEPA controller inputs."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_greybox_routes import sha, write_json
from scripts.benchmark_jepa_dynamics import START
from scripts.benchmark_sail_jepa import ChartSafety
from scripts.benchmark_sail_jepa_nmpc import MODEL, REFERENCE, ROOT, load_model
from scripts.prepare_jepa_weather import boat_from_vector
from scripts.probe_sail_jepa_nmpc import distribution, observation_at
from world._geo import METRES_PER_DEGREE_LATITUDE
from world.adajepa_wind_replay import marine_replay_world
from world.boat import BoatAction
from world.casadi_6dof import forcing_vector
from world.coverage_guidance import MarineCoverageBoundary
from world.jepa_dynamics_control import DissipativeNMPC
from world.sail_jepa_data import SailJEPADataset, SailJEPAObservationBuilder
from world.sail_jepa_nmpc_kernel_grid_first import GridFirstKernel
from world.sail_jepa_nmpc_revised import ForecastCostConfig, ForecastIntegratedNMPC


OUT = Path("runs/sail-jepa-targeted-20261210/grid_first_matched_states.json")
STABILITY_SOURCE = Path(
    "runs/sail-jepa-mismatch-20261209/missions/stability_minus/small route_calibrated_nmpc.json.gz"
)
POLICIES = {
    "grid_first_40_strict": (40, False),
    "grid_first_20_strict": (20, False),
    "grid_first_20_verified": (20, True),
}
BASELINE = "grid_first_40_strict"


def _chart(world, origin):
    scale = METRES_PER_DEG_LATITUDE * np.array([1., np.cos(np.radians(origin[0]))])
    return ChartSafety(world.bathymetry, np.asarray(origin), scale)


METRES_PER_DEG_LATITUDE = METRES_PER_DEGREE_LATITUDE


def context_at(guide, env, x, chart, coverage):
    margin = coverage.coast(x[:2])[0]
    coastal = chart.coast(x[:2])[0]
    constrained = bool(guide.get("coverage_recovery") or margin < 500)

    def path_safe(positions):
        return chart.path_safe(positions) and (not constrained or min(coverage.query(positions)[0]) >= 0)

    return path_safe, dict(
        depth_m=env.seabed.depth, coastal_clearance_m=coastal, coverage_clearance_m=margin,
        coastal_recovery=bool(guide.get("coastal_recovery")), coverage_recovery=bool(guide.get("coverage_recovery")),
        coverage_model_recovery=bool(guide.get("coverage_model_recovery")),
    )


def star_cases(dataset, physical):
    charts, coverages = {}, {}
    for k, index, _ in dataset.windows:
        e = dataset.episodes[k]
        if k not in charts:
            charts[k] = _chart(e.builder.world, e.origin)
            coverages[k] = MarineCoverageBoundary(e.builder.world, e.origin)
        vector = e.states[index]
        elapsed = float(e.times[index])
        leg = int(e.leg[index])
        timestamp = e.start + np.timedelta64(int(elapsed), "s")
        observed = e.builder.world.observe(boat_from_vector(vector, e.origin), timestamp)
        forcing = forcing_vector(observed, physical.parameters, e.origin[0])
        previous = np.array([np.radians(e.actions[index - 1, 0]), vector[13]])
        anchor = e.points[leg]
        case = vector, forcing, anchor, e.points[leg + 1] - anchor, previous
        path_safe, context = context_at({}, observed, vector, charts[k], coverages[k])
        packet = observation_at(e, index, dataset.history_steps)
        yield dict(trace_index=int(index), elapsed_s=elapsed, waypoint_index=leg + 1), case, packet, path_safe, context


def stability_cases(source, samples, physical):
    with gzip.open(source, "rt") as stream:
        saved = json.load(stream)
    if saved["summary"]["variant"] != "stability_minus":
        raise ValueError(f"{source} is not a recorded stability-minus mission")
    trace, origin = saved["trace"], saved["origin"]
    points = np.asarray(saved["points"], dtype=float)
    end = START + np.timedelta64(round(trace[-1]["time_s"] * 1000), "ms")
    world = marine_replay_world(saved["summary"]["archive"], start_time=START, end_time=end)
    try:
        chart, coverage = _chart(world, origin), MarineCoverageBoundary(world, origin)
        builder = SailJEPAObservationBuilder(world)
        first = builder.history_steps - 1
        indices = np.linspace(first, len(trace) - 2, min(samples, len(trace) - 1 - first), dtype=int)
        for index in indices:
            row = trace[index]
            builder.reset()
            for step in range(index - first, index + 1):
                prior = trace[step]
                boat = boat_from_vector(np.array(prior["state"]), origin)
                previous = BoatAction(*trace[step - 1]["command_deg"]) if step else None
                timestamp = START + np.timedelta64(round(prior["time_s"] * 1000), "ms")
                env = world.observe(boat, timestamp)
                packet = builder.observe(boat, env, previous)
            vector = np.array(row["state"])
            forcing = forcing_vector(env, physical.parameters, origin[0])
            previous = np.array([np.radians(trace[index - 1]["command_deg"][0]), vector[13]])
            guide = row["guidance"]
            radians = np.radians(guide["desired_heading_deg"])
            direction = np.array([np.cos(radians), np.sin(radians)])
            anchor = points[row["leg"]]
            case = vector, forcing, anchor, direction, previous
            safe, context = context_at(guide, env, vector, chart, coverage)
            yield dict(trace_index=int(index), elapsed_s=row["time_s"], waypoint_index=row["leg"] + 1), case, packet, safe, context
    finally:
        world.close()


def evaluate(cases, controllers):
    records = []
    scorer = controllers[BASELINE].kernel
    for row_number, (metadata, case, observation, chart, context) in enumerate(cases):
        arms = tuple(controllers)
        offset = row_number % len(arms)
        decisions = {}
        for arm in arms[offset:] + arms[:offset]:
            controller = controllers[arm]
            began = perf_counter()
            command, path = controller.choose(
                observation, *case, elapsed=metadata["elapsed_s"], path_safe=chart, **context,
            )
            diagnostics = controller.last_diagnostics.copy()
            milliseconds = 1000 * (perf_counter() - began)
            if not chart(path[:2].T):
                raise ValueError(f"{arm} returned a chart-infeasible path for {metadata}")
            keys = (
                "status", "solver_success", "forecast_active", "forecast_reason", "forecast_coefficients",
                "fit_grid_bounds_deg", "grid_cost", "fallback", "iterations", "iteration_limit_reached",
                "ipopt_return_status", "truncated_trial_accepted", "trial_rejection",
                "raw_trial_grid_cost_delta", "trial_grid_cost_delta", "ipopt_wall_seconds",
                "trial_verification_seconds",
            )
            result = {key: diagnostics.get(key) for key in keys}
            result.update(command_deg=np.degrees(command).tolist(), full_decision_ms=milliseconds)
            decisions[arm] = (command, result)
        reference = decisions[BASELINE][1]
        bound = reference["fit_grid_bounds_deg"] if reference["forecast_active"] else None
        bound = np.radians(bound) if bound is not None else None
        params, _, _ = scorer.pack_parameters(
            *case, coefficients=reference["forecast_coefficients"], command_bounds=bound,
        )
        physical, _, _ = scorer.pack_parameters(*case)
        common_value = float(scorer.rollout(decisions[BASELINE][0], params)[1])
        for command, result in decisions.values():
            result["common_augmented_cost"] = float(scorer.rollout(command, params)[1])
            result["common_augmented_cost_delta_vs_40"] = result["common_augmented_cost"] - common_value
            result["physical_cost"] = float(scorer.rollout(command, physical)[1])
        records.append(dict(metadata, decisions={arm: result for arm, (_, result) in decisions.items()}))
    return records


def summarize(records):
    summary = {}
    for arm in POLICIES:
        rows = [r["decisions"][arm] for r in records]
        bases = [r["decisions"][BASELINE] for r in records]
        changes = np.asarray([r["command_deg"] for r in rows]) - np.asarray([r["command_deg"] for r in bases])
        quality = [r["common_augmented_cost_delta_vs_40"] for r in rows]
        actual_solver_times = [1000 * r["ipopt_wall_seconds"] for r in rows if r["ipopt_wall_seconds"] is not None]
        summary[arm] = dict(
            states=len(rows), active_forecasts=sum(bool(r["forecast_active"]) for r in rows),
            raw_iteration_limits=sum(bool(r["iteration_limit_reached"]) for r in rows),
            verified_truncated_acceptances=sum(bool(r["truncated_trial_accepted"]) for r in rows),
            executed_fallbacks=sum(bool(r["fallback"]) for r in rows),
            fallback_removed_vs_40=sum(bool(b["fallback"]) and not row["fallback"] for row, b in zip(rows, bases)),
            fallback_added_vs_40=sum(not b["fallback"] and bool(row["fallback"]) for row, b in zip(rows, bases)),
            ipopt_status_counts=dict(Counter(r["ipopt_return_status"] or r["status"] for r in rows)),
            trial_rejection_counts=dict(Counter(r["trial_rejection"] for r in rows if r["trial_rejection"])),
            common_augmented_cost_delta_vs_40=distribution(quality),
            material_objective_improvements_vs_40=sum(value < -1e-6 for value in quality),
            material_objective_regressions_vs_40=sum(value > 1e-6 for value in quality),
            maximum_absolute_command_delta_deg=np.max(np.abs(changes), axis=0).tolist(),
            full_decision_ms=distribution([r["full_decision_ms"] for r in rows]),
            ipopt_only_ms=distribution(actual_solver_times) if actual_solver_times else None,
        )
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--samples", type=int, default=96)
    parser.add_argument("--stability-samples", type=int, default=48)
    parser.add_argument("--stability-source", type=Path, default=STABILITY_SOURCE)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--compiled", type=Path, default=ROOT / "compiled")
    parser.add_argument("--output", type=Path, default=OUT)
    args = parser.parse_args()
    if args.samples < 1 or args.stability_samples < 0:
        parser.error("Use a positive held-out state count and a nonnegative stability state count")
    torch.set_num_threads(1)
    model = load_model(args.model)
    physical = DissipativeNMPC(REFERENCE / "compiled")
    config = ForecastCostConfig(variant="revised")
    controllers = {
        arm: ForecastIntegratedNMPC(
            model, physical, GridFirstKernel(args.compiled, max_iter=budget, accept_truncated=verify), config,
        ) for arm, (budget, verify) in POLICIES.items()
    }
    dataset = SailJEPADataset("test", samples_per_route=args.samples)
    try:
        star = evaluate(star_cases(dataset, physical), controllers)
        provenance = dataset.provenance
    finally:
        dataset.close()
    fixtures = {"held_out_offshore_star": dict(provenance=provenance, records=star, statistics=summarize(star))}
    if args.stability_samples:
        stability = evaluate(stability_cases(args.stability_source, args.stability_samples, physical), controllers)
        fixtures["stability_minus_fixed_states"] = dict(
            provenance=dict(trace=str(args.stability_source), trace_sha256=sha(args.stability_source)),
            records=stability, statistics=summarize(stability),
        )
    report = dict(
        fixtures=fixtures, forecast_config=asdict(config), model_sha256=sha(args.model),
        sources={
            name: sha(Path(name)) for name in (
                str(Path(__file__)), "world/sail_jepa_nmpc_kernel_grid_first.py",
                "world/sail_jepa_nmpc_revised.py", "world/sail_jepa_nmpc_kernel_revised.py",
            )
        },
        scope=(
            "All policies see identical saved observations, physical forcing and reference within each state. "
            "The star uses the GPX leg as reference. The stability fixture uses the saved guide heading and "
            "GPX leg anchor. Neither fixture reruns closed-loop guidance or advances the plant. "
            "Latency is shared-CPU local wall time. Reported raw limits and executed grid fallbacks are separate. "
            "The 40-iteration arm supplies the common deployed augmented objective for all comparisons."
        ),
    )
    args.output.parent.mkdir(exist_ok=True, parents=True)
    write_json(args.output, report)
    print(json.dumps({key: value["statistics"] for key, value in fixtures.items()}, indent=2))


if __name__ == "__main__":
    main()
