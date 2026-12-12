"""Benchmark forecast-integrated calibrated NMPC with ordered GPX arrivals."""

import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import asdict
from functools import lru_cache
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
from scripts.train_greybox_demo import demo_plant_parameters
from world._geo import METRES_PER_DEGREE_LATITUDE as M
from world.adajepa_wind_replay import marine_replay_world
from world.boat import BoatAction
from world.casadi_6dof import forcing_vector, state_vector
from world.coverage_guidance import MarineCoverageBoundary
from world.exact_shooting import ExactShootingNMPC
from world.fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics
from world.jepa_dynamics_control import DissipativeNMPC
from world.persistent_coastal_guidance import PersistentCoastalGuidance
from world.sail_jepa import SailJEPA, SailJEPAConfig
from world.sail_jepa_nmpc import ForecastCostConfig, ForecastIntegratedNMPC
from world.sail_jepa_nmpc_kernel import SailJEPANMPCKernel
from world.sail_jepa_data import SailJEPAObservationBuilder
from world.sailing_guidance import sailing_distance
from world.scenario import Route


ROOT = Path("runs/sail-jepa-nmpc-20261209")
MODEL = Path("runs/sail-jepa-star-variation-20261209/multiday/model.pt")
STANDALONE = Path("runs/sail-jepa-star-variation-20261209/multiday")
REFERENCE = Path("runs/jepa-dynamics-weather-20261208")
DT = 5.0
RADIUS = 40.0
WATCHDOG = 21600.0
RECOVERY_KEYS = ("coastal_recovery", "coverage_recovery", "coverage_model_recovery")
LOCAL_SOURCES = (
    "scripts/benchmark_sail_jepa_nmpc.py", "scripts/benchmark_sail_jepa.py",
    "world/sail_jepa.py", "world/sail_jepa_data.py", "world/sail_jepa_nmpc.py",
    "world/sail_jepa_nmpc_kernel.py",
)


def atomic_trace(path, record):
    temporary = path.with_suffix(".tmp")
    with gzip.open(temporary, "wt", compresslevel=3) as stream:
        json.dump(record, stream, separators=(",", ":"), allow_nan=False)
    temporary.replace(path)


@lru_cache(maxsize=1)
def load_model(path):
    torch.set_num_threads(1)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = SailJEPA(SailJEPAConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    return model.eval().requires_grad_(False)


def trace_row(x, env, command, leg, elapsed, points, lengths, direction, guidance):
    offset = x[:2] - points[leg]
    along = np.clip(offset @ direction[leg], 0, lengths[leg])
    return dict(
        time_s=elapsed, forcing_utc=str(env.time) if env is not None else None,
        state=x.tolist(), leg=leg, command_deg=np.degrees(command).tolist(),
        wind=asdict(env.wind) if env is not None else None,
        current=asdict(env.current) if env is not None else None,
        wave=asdict(env.wave) if env is not None else None,
        minimum_substep_depth_m=None, guidance=guidance.copy(),
        progress_m=float(lengths[:leg].sum() + along),
        cte_m=float(np.linalg.norm(offset - along * direction[leg])),
        distance_to_waypoint_m=float(np.linalg.norm(x[:2] - points[leg + 1])),
    )


def episode(job):
    route_path, arm, output, model_path, limit, checkpoint_every, stop_after_steps = job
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

    def observe(boat, seconds):
        return world.observe(boat, START + np.timedelta64(round(seconds * 1000), "ms"))

    try:
        chart = ChartSafety(world.bathymetry, np.array(origin), scale)
        coverage = MarineCoverageBoundary(world, origin)
        target_clearance = chart.clearance(points)
        guidance_model = ExactShootingNMPC(REFERENCE / "compiled")
        physical = DissipativeNMPC(REFERENCE / "compiled")
        sail = None
        if arm == "sail_jepa":
            kernel = SailJEPANMPCKernel(ROOT / "compiled")
            sail = ForecastIntegratedNMPC(load_model(model_path), physical, kernel)
        builder = SailJEPAObservationBuilder(world) if sail is not None else None
        plant = Fossen6DOFSaildroneDynamics(demo_plant_parameters())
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
            resumed_from = elapsed

        def save_progress():
            x = state_vector(state, origin)
            write_json(progress, dict(
                route=route_path, arm=arm, simulated_seconds=elapsed, target_waypoints=len(legs),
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
                env = observe(state, elapsed)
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
            forcing = forcing_vector(env, guidance_model.parameters, origin[0])
            try:
                anchor, direction, info = guide.reference(
                    x, points[leg], target, np.radians(env.wind.direction), elapsed, leg,
                    controller=guidance_model, forcing=forcing, coast=chart.coast, coverage=coverage,
                    safe_course=lambda p, v: chart.safe_course(p, v, target, margin),
                    recovery_course=lambda p, v: chart.safe_course(p, v, target, margin, recovery=True),
                )
            except (RuntimeError, ValueError) as exc:
                terminal, error = "guidance_failure", str(exc)
                break
            try:
                if sail is not None:
                    observation = builder.observe(state, env, last_action)
                    command, _ = sail.choose(
                        observation, x, forcing, anchor, direction, previous,
                        elapsed=elapsed,
                        path_safe=chart.path_safe, recovery=any(info.get(key, False) for key in RECOVERY_KEYS),
                    )
                    diag = dict(sail.last_diagnostics)
                else:
                    command, _ = physical.choose(x, forcing, anchor, direction, previous)
                    diag = dict(physical.last_diagnostics, source="calibrated_nmpc")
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
            trace.append(row)
            diagnostics.append(diag)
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

        try:
            env = observe(state, elapsed)
        except ValueError:
            env = None
        trace.append(trace_row(state_vector(state, origin), env, previous, leg, elapsed, points, lengths, directions, info))
        times = np.array([d["controller_cycle_seconds"] for d in diagnostics])
        summary = dict(
            route=route_path, arm=arm, terminal=terminal, error=error, elapsed_s=elapsed,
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


def prepare_protocol(args, reference, routes):
    prior_path = REFERENCE / "missions" / "protocol.json"
    prior = json.loads(prior_path.read_text())
    refs = {row["route"]: row for row in reference}
    sources = {**prior["sources"], **{path: sha(Path(path)) for path in LOCAL_SOURCES}}
    protocol = dict(
        kind="forecast_integrated_calibrated_nmpc", model={"path": str(args.model), "sha256": sha(args.model)},
        forecast_cost=asdict(ForecastCostConfig()),
        standalone_protocol={"path": str(STANDALONE / "missions/protocol.json"),
                             "sha256": sha(STANDALONE / "missions/protocol.json")},
        reference_protocol={"path": str(prior_path), "sha256": sha(prior_path)},
        baseline={route: {"path": refs[route]["trace_path"], "sha256": refs[route]["trace_sha256"],
                          "elapsed_s": refs[route]["elapsed_s"], "route_time_cap_s": refs[route]["route_time_cap_s"]}
                  for route in routes},
        sources=sources, routes={path: prior["routes"][path] for path in routes},
        compiled={**prior["compiled"], **{str(path): sha(path) for path in (ROOT / "compiled").glob("*")
                                        if path.suffix in (".so", ".json", ".casadi")}},
        environment_files_sha256=prior["environment_files_sha256"],
        dt_s=DT, radius_m=RADIUS, minimum_depth_m=2.0, start_utc=str(START),
        plant=prior["plant"], guidance=prior["guidance"], safety=prior["safety"],
        arms=args.arms, maximum_seconds=args.max_seconds,
        prediction="Calibrated Fossen dynamics and attitude constraints. Same 20 s held-command IPOPT and "
                   "nine physical grid starts. An action-conditioned 20 s SAIL-JEPA forecast supplies a "
                   "bounded quadratic objective term. No tactical heading rotation. The archived calibrated "
                   "reference uses the same physics, guide, weather and actuator limits.",
    )
    existing = args.output_dir / "protocol.json"
    if existing.exists():
        if not args.resume or json.loads(existing.read_text()) != protocol:
            raise ValueError("Existing output belongs to a different experiment. Use --resume on the same protocol.")
    for group in ("sources", "compiled", "environment_files_sha256"):
        for path, digest in protocol[group].items():
            if sha(Path(path)) != digest:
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=MODEL)
    parser.add_argument("--output-dir", type=Path, default=ROOT / "missions")
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--routes", nargs="+", help="Select route stems for a development run.")
    parser.add_argument("--arms", nargs="+", choices=("sail_jepa", "calibrated_nmpc"), default=["sail_jepa"])
    parser.add_argument("--max-seconds", type=int)
    parser.add_argument("--checkpoint-every", type=int, default=2000)
    parser.add_argument("--stop-after-steps", type=int)
    parser.add_argument("--resume", action="store_true")
    args = parser.parse_args()
    if min(args.workers, args.checkpoint_every) < 1:
        parser.error("Use positive worker and checkpoint counts")
    if args.max_seconds is not None and (args.max_seconds < 5 or args.max_seconds % 5):
        parser.error("Mission cap must be a positive multiple of 5 s")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    reference = json.loads((REFERENCE / "comparison.json").read_text())["episodes"]
    routes = [row["route"] for row in sorted(reference, key=lambda x: -x["elapsed_s"])
              if args.routes is None or Path(row["route"]).stem in args.routes]
    if not routes:
        parser.error("No matching routes")
    protocol = prepare_protocol(args, reference, routes)
    jobs, results = [], []
    for path in routes:
        baseline = protocol["baseline"][path]
        limit = baseline["route_time_cap_s"] if args.max_seconds is None else min(baseline["route_time_cap_s"], args.max_seconds)
        for arm in args.arms:
            dest = args.output_dir / (Path(path).stem + "_" + arm + ".json.gz")
            if dest.exists() and args.resume:
                with gzip.open(dest, "rt") as stream:
                    summary = json.load(stream)["summary"]
                if summary["protocol_sha256"] != sha(args.output_dir / "protocol.json"):
                    raise ValueError(f"Completed result belongs to another protocol: {dest}")
                results.append(summary)
            else:
                jobs.append((path, arm, str(args.output_dir), str(args.model), limit, args.checkpoint_every,
                             args.stop_after_steps))
    expected = len(routes) * len(args.arms)
    failures = []

    def write_status():
        write_json(args.output_dir / "comparison.json", dict(
            complete=len(results) == expected, expected=expected, episodes=results, process_errors=failures,
        ))

    write_status()
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        futures = {pool.submit(episode, job): job for job in jobs}
        for future in as_completed(futures):
            try:
                result = future.result()
            except Exception as exc:
                job = futures[future]
                failures.append(dict(route=job[0], arm=job[1], error=repr(exc)))
                write_status()
                print(json.dumps(failures[-1]), flush=True)
                continue
            if not result.get("checkpointed"):
                results.append(result)
                write_status()
            print(json.dumps(result), flush=True)
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
