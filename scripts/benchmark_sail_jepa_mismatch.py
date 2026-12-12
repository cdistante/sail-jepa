"""Benchmark matched SAIL-JEPA/NMPC under disclosed plant and sensing mismatch."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict, dataclass, field
import gzip
import json
from pathlib import Path
import shutil
from time import perf_counter

import numpy as np
import torch

from scripts.benchmark_greybox_routes import sha, write_json
from scripts.benchmark_jepa_dynamics import START, ENVIRONMENT_END, archive_for_route, trace_depths
from scripts.benchmark_sail_jepa import ChartSafety
from scripts.benchmark_sail_jepa_nmpc import (
    DT, MODEL, RADIUS, REFERENCE, STANDALONE, WATCHDOG, atomic_trace, load_model, trace_row,
)
from scripts.train_greybox_demo import demo_plant_parameters
from world._geo import METRES_PER_DEGREE_LATITUDE as M
from world.adajepa_wind_replay import marine_replay_world
from world.boat import BoatAction
from world.casadi_6dof import forcing_vector, state_vector
from world.coverage_guidance import MarineCoverageBoundary
from world.exact_shooting import ExactShootingNMPC
from world.fossen_6dof import BoatState6DOF
from world.jepa_dynamics_control import DissipativeNMPC
from world.persistent_coastal_guidance import PersistentCoastalGuidance
from world.sail_jepa_nmpc_revised import ForecastCostConfig, ForecastIntegratedNMPC
from world.sail_jepa_nmpc_kernel_revised import SailJEPANMPCKernel
from world.sail_jepa_data import SailJEPAObservationBuilder
from world.plant_mismatch import SCENARIOS, OnboardMismatch, OnboardObservationBuilder, build_truth_plant, plant_forcing
from world.sailing_guidance import sailing_distance
from world.scenario import Route


ROOT = Path("runs/sail-jepa-mismatch-20261209")
PRIOR_COMPILED = Path("runs/sail-jepa-nmpc-20261209/compiled")
LOCAL_SOURCES = (
    "scripts/benchmark_sail_jepa_mismatch.py", "scripts/benchmark_sail_jepa_nmpc.py", "scripts/benchmark_sail_jepa.py",
    "world/sail_jepa.py", "world/sail_jepa_data.py", "world/sail_jepa_nmpc.py", "world/sail_jepa_nmpc_revised.py",
    "world/sail_jepa_nmpc_kernel.py", "world/sail_jepa_nmpc_kernel_revised.py", "world/plant_mismatch.py",
)


def observed_trace(row, observed_state, forecast, sensor_diagnostics):
    row.update(
        observed_state=observed_state.tolist(),
        forecast_wind=asdict(forecast.wind), forecast_current=asdict(forecast.current), forecast_wave=asdict(forecast.wave),
        sensor=sensor_diagnostics,
    )
    return row


def episode(job):
    (route_path, arm, output, model_path, limit, checkpoint_every, stop_after_steps,
     variant_name, sensor_seed, compiled_dir) = job
    began = perf_counter()
    torch.set_num_threads(1)
    out = Path(output)
    protocol_sha = sha(out / "protocol.json")
    route = Route.load_gpx(out / "route_snapshot" / route_path)
    origin = (route.departure.latitude, route.departure.longitude)
    scale = M * np.array([1.0, np.cos(np.radians(origin[0]))])
    points = (np.array([(p.latitude, p.longitude) for p in route.waypoints]) - origin) * scale
    legs = np.diff(points, axis=0)
    lengths = np.linalg.norm(legs, axis=1)
    directions = legs / lengths[:, None]
    initial_heading = np.degrees(np.arctan2(legs[0, 1], legs[0, 0])) % 360
    state = BoatState6DOF(*origin, float(initial_heading), 0.4, surge_speed=0.4)
    if START + np.timedelta64(int(limit), "s") > ENVIRONMENT_END:
        raise ValueError(f"{route_path} exceeds archived forcing")
    archive = archive_for_route(route_path)
    world = marine_replay_world(archive, start_time=START, end_time=START + np.timedelta64(int(limit), "s"), route=route)
    elapsed, leg, last_progress = 0.0, 0, 0.0
    previous, last_action = np.zeros(2), None
    trace, diagnostics, events = [], [], []
    guide = PersistentCoastalGuidance()
    info = {}
    wall_elapsed, resumed_from = 0.0, None
    stem = Path(route_path).stem + "_" + arm
    checkpoint = out / (stem + ".checkpoint.pt")
    progress = out / (stem + ".progress.json")
    terminal, error = "route_time_cap", None
    variant = SCENARIOS[variant_name]
    onboard = OnboardMismatch(variant, sensor_seed, route_path)

    def observe(boat, seconds):
        return world.observe(boat, START + np.timedelta64(round(seconds * 1000), "ms"))

    try:
        chart = ChartSafety(world.bathymetry, np.array(origin), scale)
        coverage = MarineCoverageBoundary(world, origin)
        target_clearance = chart.clearance(points)
        guidance_model = ExactShootingNMPC(REFERENCE / "compiled")
        physical = DissipativeNMPC(REFERENCE / "compiled")
        # The zero-term rescue preserves calibrated scoring while screening
        # the same candidate geometry as the learned arm.
        kernel = SailJEPANMPCKernel(compiled_dir)
        sail = None
        if arm == "sail_jepa":
            sail = ForecastIntegratedNMPC(load_model(model_path), physical, kernel, ForecastCostConfig(variant="revised"))
        builder_type = OnboardObservationBuilder if variant.sensors_enabled else SailJEPAObservationBuilder
        builder = builder_type(world) if sail is not None else None
        plant = build_truth_plant(demo_plant_parameters(), variant)
        initial = observe(state, 0)
        min_depth = initial.seabed.depth
        watchdog_wind = np.radians(initial.wind.direction)
        best_distance = sailing_distance(points[0], points[1], watchdog_wind)
        if checkpoint.exists():
            saved = torch.load(checkpoint, map_location="cpu", weights_only=False)
            if saved["identity"] != (route_path, arm, protocol_sha, limit):
                raise ValueError("Checkpoint does not match the frozen mission")
            state = BoatState6DOF(**saved["state"])
            guide = PersistentCoastalGuidance(**saved["guide"])
            trace, diagnostics, events, info = (saved[k] for k in ("trace", "diagnostics", "events", "info"))
            elapsed, leg, previous, last_action = (saved[k] for k in ("elapsed", "leg", "previous", "last_action"))
            last_progress, best_distance, watchdog_wind = (saved[k] for k in ("last_progress", "best_distance", "watchdog_wind"))
            wall_elapsed, min_depth = saved["wall_elapsed"], saved["min_depth"]
            if builder is not None:
                builder._history.extend(saved["observation_history"])
            onboard.delayed = saved["delayed_sensor_sample"]
            resumed_from = elapsed

        def save_progress():
            x = state_vector(state, origin)
            write_json(progress, dict(
                route=route_path, arm=arm, variant=variant_name, simulated_seconds=elapsed, target_waypoints=len(legs),
                reached_waypoints=len(events), distance_to_waypoint_m=float(np.linalg.norm(x[:2] - points[leg + 1])),
                wall_seconds=wall_elapsed + perf_counter() - began,
                checkpoint_simulated_seconds=last_checkpoint,
            ))

        def save_checkpoint():
            snapshot = dict(
                identity=(route_path, arm, protocol_sha, limit), state=asdict(state), guide=asdict(guide),
                trace=trace, diagnostics=diagnostics, events=events, info=info, elapsed=elapsed,
                leg=leg, previous=previous, last_action=last_action, last_progress=last_progress,
                best_distance=best_distance, watchdog_wind=watchdog_wind, min_depth=min_depth,
                wall_elapsed=wall_elapsed + perf_counter() - began,
                observation_history=list(builder._history) if builder is not None else None,
                delayed_sensor_sample=onboard.delayed,
            )
            temporary = checkpoint.with_suffix(".tmp")
            torch.save(snapshot, temporary)
            temporary.replace(checkpoint)

        starting_steps = len(trace)
        last_checkpoint = elapsed if resumed_from is not None else 0.0
        env = initial
        while elapsed < limit:
            x = state_vector(state, origin)
            try:
                forecast = observe(state, elapsed)
                env = plant_forcing(forecast, variant)
                measured_state, measured_env, sensor_diagnostics = onboard.sense(
                    state, forecast, env, elapsed, len(trace),
                )
                measured_x = x if measured_state is state else state_vector(measured_state, origin)
            except ValueError as exc:
                terminal, error, env = "environment_unavailable", str(exc), None
                break
            if env.seabed.depth < 2:
                terminal, error = "shallow_water", "Executed state is in a GEBCO cell below 2 m"
                min_depth = min(min_depth, env.seabed.depth)
                break
            target = points[leg + 1]
            margin = target_clearance[leg + 1]
            start_cycle = perf_counter()
            previous[1] = x[13]
            forcing = forcing_vector(forecast, guidance_model.parameters, origin[0])
            try:
                anchor, direction, info = guide.reference(
                    measured_x, points[leg], target, np.radians(forecast.wind.direction), elapsed, leg,
                    controller=guidance_model, forcing=forcing, coast=chart.coast, coverage=coverage,
                    safe_course=lambda p, v: chart.safe_course(p, v, target, margin),
                    recovery_course=lambda p, v: chart.safe_course(p, v, target, margin, recovery=True),
                )
            except (RuntimeError, ValueError) as exc:
                terminal, error = "guidance_failure", str(exc)
                break
            # The guide always checks coverage and exposes the current margin
            # when either coverage mechanism is active. Without either flag
            # the geometry already certified the >500 m side of the latch.
            coverage_clearance = float(info.get("coverage_model_margin_m", info.get("coverage_margin_m", np.inf)))
            coverage_constrained = bool(info.get("coverage_recovery") or coverage_clearance < 500.0)

            def path_safe(positions):
                if not chart.path_safe(positions):
                    return False
                return not coverage_constrained or bool(np.min(coverage.query(positions)[0]) >= 0.0)

            try:
                if sail is not None:
                    observation = builder.observe(measured_state, measured_env, last_action)
                    coastal_clearance = info.get("coastal_clearance_m")
                    if coastal_clearance is None:
                        coastal_clearance = chart.coast(measured_x[:2])[0]
                    command, _ = sail.choose(
                        observation, measured_x, forcing, anchor, direction, previous,
                        elapsed=elapsed,
                        path_safe=path_safe, depth_m=forecast.seabed.depth,
                        coverage_clearance_m=coverage_clearance,
                        coastal_recovery=bool(info.get("coastal_recovery")),
                        coverage_recovery=bool(info.get("coverage_recovery")),
                        coverage_model_recovery=bool(info.get("coverage_model_recovery")),
                        coastal_clearance_m=coastal_clearance,
                    )
                    diag = dict(sail.last_diagnostics)
                else:
                    command, path = physical.choose(measured_x, forcing, anchor, direction, previous)
                    if path_safe(path[:2].T):
                        diag = dict(physical.last_diagnostics, source="calibrated_nmpc")
                    else:
                        command, _ = kernel.choose(
                            measured_x, forcing, anchor, direction, previous, np.zeros(6), path_safe=path_safe,
                        )
                        diag = dict(kernel.last_diagnostics, source="calibrated_nmpc", fallback_reason="chart_or_coverage_grid")
                if (not np.isfinite(command).all() or np.any(command < physical.lower - 1e-7)
                        or np.any(command > physical.upper + 1e-7)
                        or np.any(abs(command - previous) > physical.slew + 1e-7)):
                    raise ValueError("Actuator or slew limit violation")
            except (RuntimeError, ValueError, ArithmeticError) as exc:
                terminal, error = "controller_failure", str(exc)
                break
            diag["controller_cycle_seconds"] = perf_counter() - start_cycle
            action = BoatAction(*np.degrees(command))
            try:
                substeps = plant.step_trace(state, action, env, DT)
                depths = trace_depths(world.bathymetry, substeps)
                if not np.isfinite(depths).all():
                    raise ValueError("Missing depth at an executed Fossen substep")
                unsafe = np.flatnonzero(depths < 2)
                count = int(unsafe[0]) + 1 if len(unsafe) else len(substeps)
                next_state = substeps[count - 1]
                nx = state_vector(next_state, origin)
                if not np.isfinite(nx).all():
                    raise ValueError("Nonfinite executed plant state")
            except (ValueError, ArithmeticError) as exc:
                terminal, error = "plant_failure", str(exc)
                break
            cycle_depth = float(depths[:count].min())
            min_depth = min(min_depth, cycle_depth)
            row = trace_row(x, env, command, leg, elapsed, points, lengths, directions, info)
            row["minimum_substep_depth_m"] = cycle_depth
            observed_trace(row, measured_x, forecast, sensor_diagnostics)
            trace.append(row)
            diagnostics.append(diag)
            if not len(unsafe):
                onboard.record_substeps(substeps, env, elapsed, DT)
            state, previous, last_action = next_state, command.copy(), action
            elapsed += DT * count / len(substeps)
            if len(unsafe):
                terminal, error = "shallow_water", f"Executed substep reached {cycle_depth:.1f} m depth"
                break
            distance = float(np.linalg.norm(nx[:2] - target))
            if distance <= RADIUS:
                events.append(dict(time_s=elapsed, waypoint_index=leg + 1, distance_m=distance,
                                   name=route.waypoints[leg + 1].name, state=nx.tolist()))
                if leg == len(legs) - 1:
                    terminal = "completed"
                    break
                leg += 1
                try:
                    watchdog_wind = np.radians(observe(state, elapsed).wind.direction)
                except ValueError as exc:
                    terminal, error = "environment_unavailable", str(exc)
                    break
                best_distance = sailing_distance(nx[:2], points[leg + 1], watchdog_wind)
                last_progress = elapsed
            else:
                effort = sailing_distance(nx[:2], target, watchdog_wind)
                if effort < best_distance - 5:
                    best_distance, last_progress = effort, elapsed
                elif elapsed - last_progress >= WATCHDOG:
                    guide.last_refresh = -1e9
                    guide.last_switch = -1e9
                    last_progress = elapsed
                    diag["stall_recovery"] = True
            if len(trace) % checkpoint_every == 0:
                save_checkpoint()
                last_checkpoint = elapsed
            if len(trace) % 200 == 0:
                save_progress()
            if stop_after_steps and len(trace) - starting_steps >= stop_after_steps:
                save_checkpoint()
                last_checkpoint = elapsed
                save_progress()
                return dict(route=route_path, arm=arm, checkpointed=True, elapsed_s=elapsed)

        measured_x = state_vector(state, origin)
        try:
            forecast = observe(state, elapsed)
            env = plant_forcing(forecast, variant)
            # A terminating out-of-depth substep does not produce a new
            # onboard control sample, while the actual arrival state is logged.
            if terminal != "shallow_water":
                measured_state, _, sensor_diagnostics = onboard.sense(
                    state, forecast, env, elapsed, len(trace),
                )
                measured_x = state_vector(measured_state, origin)
            else:
                sensor_diagnostics = None
        except ValueError:
            env = forecast = None
        final_row = trace_row(state_vector(state, origin), env, previous, leg, elapsed, points, lengths, directions, info)
        if forecast is not None:
            observed_trace(final_row, measured_x, forecast, sensor_diagnostics)
        trace.append(final_row)
        times = np.array([d["controller_cycle_seconds"] for d in diagnostics])
        summary = dict(
            route=route_path, arm=arm, variant=variant_name, sensor_seed=sensor_seed, terminal=terminal, error=error, elapsed_s=elapsed,
            route_time_cap_s=limit, target_waypoints=len(legs), reached_waypoints=len(events),
            minimum_executed_depth_m=min_depth, progress_m=trace[-1]["progress_m"],
            final_active_waypoint=leg + 1, final_distance_to_waypoint_m=trace[-1]["distance_to_waypoint_m"],
            decisions=len(diagnostics), tack_switches=guide.switches,
            forecast_active_decisions=sum(d.get("forecast_active", False) for d in diagnostics),
            forecast_fallback_count=sum(bool(d.get("forecast_reason")) for d in diagnostics),
            fallback_count=sum(bool(d.get("fallback_reason")) or d.get("fallback", False) for d in diagnostics),
            cycle_p95_ms=float(np.percentile(times, 95) * 1000) if len(times) else None,
            cycle_deadline_misses=int(np.sum(times > DT)), wall_seconds=wall_elapsed + perf_counter() - began,
            route_sha256=sha(out / "route_snapshot" / route_path), protocol_sha256=protocol_sha,
            start_utc=str(START), archive=archive, resumed_from_seconds=resumed_from,
        )
        atomic_trace(out / (stem + ".json.gz"), dict(
            summary=summary, trace=trace, diagnostics=diagnostics, waypoint_events=events,
            points=points.tolist(), origin=origin, names=[p.name for p in route.waypoints],
        ))
        write_json(progress, dict(summary, finished=True))
        checkpoint.unlink(missing_ok=True)
        return summary
    finally:
        world.close()


def prepare_protocol(args, reference, routes, verified=None):
    prior_path = REFERENCE / "missions" / "protocol.json"
    prior = json.loads(prior_path.read_text())
    refs = {row["route"]: row for row in reference}
    sources = {**prior["sources"], **{path: sha(Path(path)) for path in LOCAL_SOURCES}}
    protocol = dict(
        kind="matched_plant_and_observation_mismatch", model={"path": str(args.model), "sha256": sha(args.model)},
        variant=args.variant, mismatch=asdict(SCENARIOS[args.variant]), sensor_seed=args.sensor_seed,
        forecast_cost=asdict(ForecastCostConfig(variant="revised")),
        standalone_protocol={"path": str(STANDALONE / "missions/protocol.json"),
                             "sha256": sha(STANDALONE / "missions/protocol.json")},
        reference_protocol={"path": str(prior_path), "sha256": sha(prior_path)},
        baseline={route: {"path": refs[route]["trace_path"], "sha256": refs[route]["trace_sha256"],
                          "elapsed_s": refs[route]["elapsed_s"], "route_time_cap_s": refs[route]["route_time_cap_s"]}
                  for route in routes},
        sources=sources, routes={path: prior["routes"][path] for path in routes},
        compiled={
            **prior["compiled"],
            **{str(path): sha(path) for directory in (PRIOR_COMPILED, args.compiled_dir)
               for path in directory.glob("*") if path.suffix in (".so", ".json", ".casadi")},
        },
        environment_files_sha256=prior["environment_files_sha256"],
        dt_s=DT, radius_m=RADIUS, minimum_depth_m=2.0, start_utc=str(START),
        plant=prior["plant"], guidance=prior["guidance"], safety=prior["safety"],
        arms=args.arms, maximum_seconds=args.max_seconds,
        prediction="Guide and controller retain calibrated physics and archive GRIB. SAIL-JEPA receives "
                   "onboard apparent-wind telemetry and unchanged spatial GRIB. Both methods see the same "
                   "STW observation process, with noise keyed by route, seed and cycle. Calibrated NMPC has "
                   "no separate apparent-wind input. Truth controls chart depth and waypoint arrival.",
        perturbation_notes={
            "hydrodynamics": "Add 0.20 of the calibrated quadratic surge term to the active resistance table. Multiply calibrated quadratic sway by 1.15.",
            "stability": "Multiply the actual roll restoring GM and realized roll damping Kp. No inertia change.",
            "aerodynamics": "Scale realized wing lift coefficient, including its limit. Add bias to effective wing flap angle only.",
            "sensor": "Delay STW and apparent wind 0.8 s using stored 0.05 s plant substeps. Bootstrap the initial sample at t=0. Add bounded uniform STW noise and apply AWA bias. GPS and IMU remain measured at the current time.",
            "weather": "Apply the specified intensity and wind-from bearing change to executed plant wind only. Sea state and current remain identical to the archive.",
        },
    )
    existing = args.output_dir / "protocol.json"
    if existing.exists():
        if not args.resume or json.loads(existing.read_text()) != protocol:
            raise ValueError("Existing output belongs to a different experiment. Use --resume on the same protocol.")
    verified = {} if verified is None else verified
    for group in ("sources", "compiled", "environment_files_sha256"):
        for path, digest in protocol[group].items():
            if path not in verified:
                verified[path] = sha(Path(path))
            if verified[path] != digest:
                raise ValueError(f"Frozen {group} input changed: {path}")
    for path in routes:
        source = REFERENCE / "missions" / "route_snapshot" / path
        if sha(source) != protocol["routes"][path]:
            raise ValueError(f"Frozen route changed: {path}")
        dest = args.output_dir / "route_snapshot" / path
        if dest.exists():
            if sha(dest) != protocol["routes"][path]:
                raise ValueError(f"Run snapshot changed: {path}")
        else:
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(source, dest)
    if not existing.exists():
        write_json(existing, protocol)
    return protocol


@dataclass
class VariantRun:
    folder: Path
    variant: str
    expected: int
    results: list = field(default_factory=list)
    failures: list = field(default_factory=list)

    def write_status(self):
        write_json(self.folder / "comparison.json", dict(
            complete=len(self.results) == self.expected, expected=self.expected, variant=self.variant,
            episodes=self.results, process_errors=self.failures,
        ))


def prepare_jobs(args, reference, routes, verified):
    args.output_dir.mkdir(parents=True, exist_ok=True)
    protocol = prepare_protocol(args, reference, routes, verified)
    digest = sha(args.output_dir / "protocol.json")
    run = VariantRun(args.output_dir, args.variant, len(routes) * len(args.arms))
    jobs = []
    for path in routes:
        cap = protocol["baseline"][path]["route_time_cap_s"]
        limit = cap if args.max_seconds is None else min(cap, args.max_seconds)
        for arm in args.arms:
            dest = args.output_dir / (Path(path).stem + "_" + arm + ".json.gz")
            if dest.exists() and args.resume:
                progress = dest.with_name(dest.name.removesuffix(".json.gz") + ".progress.json")
                summary = json.loads(progress.read_text()) if progress.is_file() else {}
                if not summary.pop("finished", False):
                    with gzip.open(dest, "rt") as stream:
                        summary = json.load(stream)["summary"]
                if summary["protocol_sha256"] != digest:
                    raise ValueError(f"Completed result belongs to another protocol: {dest}")
                run.results.append(summary)
            else:
                jobs.append((path, arm, str(args.output_dir), str(args.model), limit, args.checkpoint_every,
                             args.stop_after_steps, args.variant, args.sensor_seed, str(args.compiled_dir)))
    run.write_status()
    return run, jobs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output-dir", type=Path)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--variant", choices=SCENARIOS, help="Run one scenario (default: nominal).")
    modes.add_argument("--matrix", action="store_true", help="Run every scenario in one bounded worker pool.")
    parser.add_argument("--sensor-seed", type=int, default=42009)
    parser.add_argument("--compiled-dir", type=Path, default=PRIOR_COMPILED)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--routes", nargs="+", help="Select route stems for a development run.")
    parser.add_argument("--arms", nargs="+", choices=("sail_jepa", "calibrated_nmpc"), default=["calibrated_nmpc", "sail_jepa"])
    parser.add_argument("--max-seconds", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.checkpoint_every) < 1:
        parser.error("Use positive worker and checkpoint counts")
    if args.max_seconds is not None and (args.max_seconds < 5 or args.max_seconds % 5):
        parser.error("Mission cap must be a positive multiple of 5 s")
    if args.sensor_seed < 0:
        parser.error("--sensor-seed must be nonnegative")
    if len(set(args.arms)) != len(args.arms):
        parser.error("Controller arms must be unique")
    reference = json.loads((REFERENCE / "comparison.json").read_text())["episodes"]
    elapsed = {row["route"]: row["elapsed_s"] for row in reference}
    routes = [path for path in sorted(elapsed, key=lambda path: -elapsed[path])
              if args.routes is None or Path(path).stem in args.routes]
    if not routes:
        parser.error("No matching routes")
    survey_dir = args.output_dir or (ROOT / "missions")
    scenarios = tuple(SCENARIOS) if args.matrix else (args.variant or "nominal",)
    jobs, runs, verified = [], {}, {}
    for variant in scenarios:
        folder = survey_dir / variant if args.matrix or args.output_dir is None else survey_dir
        variant_args = argparse.Namespace(**{**vars(args), "variant": variant, "output_dir": folder})
        runs[variant], pending = prepare_jobs(variant_args, reference, routes, verified)
        jobs.extend(pending)

    if args.matrix:
        pilot = min(routes, key=elapsed.get)

        def priority(job):
            route, variant = job[0], job[7]
            if route == pilot:
                return (0, 0)
            if Path(route).stem == "Taranto" and variant in ("nominal", "hydrodynamics"):
                return (1, 0)
            return (2, -elapsed[route])

        jobs.sort(key=priority)

    def write_matrix_status():
        if args.matrix:
            counts = {name: dict(finished=len(run.results), expected=run.expected, errors=len(run.failures))
                      for name, run in runs.items()}
            write_json(survey_dir / "matrix_status.json", dict(
                complete=all(row["finished"] == row["expected"] for row in counts.values()),
                expected=sum(row["expected"] for row in counts.values()),
                finished=sum(row["finished"] for row in counts.values()), routes=routes, variants=counts,
            ))

    write_matrix_status()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(episode, job): job for job in jobs}
        for future in as_completed(futures):
            job = futures[future]
            run = runs[job[7]]
            try:
                result = future.result()
            except Exception as exc:
                result = dict(route=job[0], arm=job[1], variant=job[7], error=repr(exc))
                run.failures.append(result)
            else:
                if not result.get("checkpointed"):
                    run.results.append(result)
            run.write_status()
            write_matrix_status()
            print(json.dumps(result), flush=True)
    if any(run.failures for run in runs.values()):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
