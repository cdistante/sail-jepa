"""Closed-loop SAIL-JEPA and calibrated NMPC demo on an archived GPX route."""

from __future__ import annotations

import argparse
from collections import Counter
import gzip
import json
from pathlib import Path
from time import perf_counter

import numpy as np
from scipy.spatial import cKDTree
import torch

from scripts.benchmark_greybox_routes import DT, sha, write_json
from scripts.benchmark_jepa_dynamics import ENVIRONMENT_END, START, archive_for_route, trace_depths
from scripts.train_greybox_demo import demo_plant_parameters
from world._geo import METRES_PER_DEGREE_LATITUDE
from world.adajepa_wind_replay import marine_replay_world
from world.boat import BoatAction
from world.casadi_6dof import forcing_vector, state_vector
from world.coverage_guidance import MarineCoverageBoundary
from world.exact_shooting import ExactShootingNMPC
from world.fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics
from world.jepa_dynamics_control import DissipativeNMPC
from world.persistent_coastal_guidance import PersistentCoastalGuidance
from world.sail_jepa import SailJEPA, SailJEPAConfig
from world.sail_jepa_control import SailJEPAMPC
from world.sail_jepa_data import SailJEPAObservationBuilder
from world.sailing_guidance import sailing_distance
from world.scenario import Route


ROOT = Path("runs/sail-jepa-20261209")
DEFAULT_ROUTE = Path("current_route/small route.gpx")
COMPILED = Path("runs/jepa-dynamics-weather-20261208/compiled")
ARMS = ("calibrated_nmpc", "matched_fossen_grid", "sail_jepa")
WAYPOINT_RADIUS_M = 40.0
MIN_DEPTH_M = 2.0
STALL_SECONDS = 21600.0


class ChartSafety:
    """GEBCO cells in the local N/E frame of the demo route."""

    def __init__(self, layer, origin, scale):
        bathymetry = layer._dataset
        self.bottom_left = scale * (
            np.asarray([bathymetry.bounds.bottom, bathymetry.bounds.left]) - origin
        )
        self.spacing = scale * [layer.dy, layer.dx]
        self.safe_cells = np.isfinite(layer.values) & (layer.values <= -MIN_DEPTH_M)
        land = np.column_stack(np.nonzero(~self.safe_cells))
        self.centres = self.bottom_left + (land + 0.5) * self.spacing
        self.tree = cKDTree(self.centres)

    def _index(self, points):
        return (np.asarray(points) - self.bottom_left) / self.spacing

    def _cells_safe(self, locations):
        indices = np.floor(locations).astype(int)
        shape = np.asarray(self.safe_cells.shape)
        if np.any((indices < 0) | (indices >= shape)):
            return False
        return bool(self.safe_cells[indices[..., 0], indices[..., 1]].all())

    def path_safe(self, points):
        """Check endpoints and every open cell interval traversed by segments."""
        locations = self._index(points)
        if locations.ndim != 2 or locations.shape[1] != 2 or not len(locations):
            return False
        if not np.isfinite(locations).all() or not self._cells_safe(locations):
            return False
        cells = np.floor(locations)
        traversals = np.flatnonzero(np.any(np.diff(cells, axis=0) != 0, axis=1))
        for segment in traversals:
            start, end = locations[segment:segment + 2]
            fraction = [np.array([0.0, 1.0])]
            for first, last in zip(start, end):
                if last == first:
                    continue
                edges = np.arange(np.floor(min(first, last)) + 1, np.floor(max(first, last)) + 1)
                crossings = (edges - first) / (last - first)
                fraction.append(crossings[(crossings > 0) & (crossings < 1)])
            bounds = np.unique(np.concatenate(fraction))
            centres = (bounds[1:] + bounds[:-1]) / 2.0
            intermediate = start + (end - start) * centres[:, None]
            if not self._cells_safe(intermediate):
                return False
        return True

    def clearance(self, points):
        positions = np.atleast_2d(points)
        if not len(self.centres):
            return np.full(len(positions), np.inf)
        _, indices = self.tree.query(positions, k=min(8, len(self.centres)))
        indices = indices.reshape(len(positions), -1)
        delta = np.abs(positions[:, None] - self.centres[indices]) - self.spacing / 2.0
        return np.linalg.norm(np.maximum(delta, 0), axis=-1).min(axis=1)

    def coast(self, position):
        if not len(self.centres):
            return np.inf, np.array([1.0, 0.0])
        _, indices = self.tree.query(position, k=min(8, len(self.centres)))
        centres = self.centres[np.atleast_1d(indices)]
        offsets = position - np.clip(position, centres - self.spacing / 2.0, centres + self.spacing / 2.0)
        lengths = np.linalg.norm(offsets, axis=1)
        closest = int(np.argmin(lengths))
        normal = offsets[closest] if lengths[closest] > 1e-9 else position - centres[closest]
        return float(lengths[closest]), normal / max(float(np.linalg.norm(normal)), 1e-9)

    def safe_course(self, position, velocity, target, target_clearance, *, recovery=False):
        speed = float(np.linalg.norm(velocity))
        horizon = 600.0 if recovery else max(600.0, 300.0 / max(speed, 0.01))
        horizon = min(horizon, max(100.0, np.linalg.norm(target - position)) / max(speed, 0.01))
        samples = position + np.linspace(0.0, horizon, 13)[:, None] * velocity
        # Match the common guide's sampled-ray rule during heading selection.
        if not self._cells_safe(self._index(samples)):
            return False
        distances = self.clearance(samples)
        margin = max(20.0, min(75.0 if recovery else 200.0, target_clearance - WAYPOINT_RADIUS_M))
        if distances[0] < margin:
            return bool(distances[1:].min() >= distances[0] - 1.0 and distances[-1] > distances[0])
        return bool(distances.min() >= margin)


def _decision_row(x, previous, command, path, next_x, env, leg, elapsed, minimum_depth, diagnostics, guidance):
    return {
        "time_s": elapsed,
        "waypoint_index": leg + 1,
        "state": x.tolist(),
        "previous_control_deg": np.degrees(previous).tolist(),
        "rudder_flap_command_deg": np.degrees(command).tolist(),
        "prediction_nodes_ne_m": path[:2].T.tolist(),
        "next_executed_state": next_x.tolist(),
        "minimum_substep_depth_m": minimum_depth,
        "wind_east_north_mps": [env.wind.u, env.wind.v],
        "current_east_north_mps": [env.current.u, env.current.v],
        "wave_height_m": env.wave.height,
        "guidance_mode": guidance["mode"],
        "controller": diagnostics,
    }


def run_episode(arm, model, route, world, chart, coverage, compiled_dir, points, origin, limit):
    began = perf_counter()
    guidance = PersistentCoastalGuidance()
    waypoint_clearance = chart.clearance(points)
    nominal_guide_model = ExactShootingNMPC(compiled_dir)
    physical = DissipativeNMPC(compiled_dir)
    planner = SailJEPAMPC(model if arm == "sail_jepa" else None, physical) if arm != "calibrated_nmpc" else None
    builder = SailJEPAObservationBuilder(world) if arm == "sail_jepa" else None
    plant = Fossen6DOFSaildroneDynamics(demo_plant_parameters())
    first = points[1] - points[0]
    heading = float(np.degrees(np.arctan2(first[1], first[0])) % 360.0)
    boat = BoatState6DOF(*origin, heading, 0.4, surge_speed=0.4)
    trace, events = [], []
    elapsed, leg, last_progress = 0.0, 0, 0.0
    previous = np.zeros(2)
    last_action = None
    terminal, error = "route_time_cap", None
    initial_env = world.observe(boat, START)
    min_depth = initial_env.seabed.depth
    watchdog_wind = np.radians(initial_env.wind.direction)
    best_distance = sailing_distance(points[0], points[1], watchdog_wind)
    controller_calls = 0

    while elapsed < limit:
        x = state_vector(boat, origin)
        when = START + np.timedelta64(int(elapsed), "s")
        try:
            env = world.observe(boat, when)
        except ValueError as exc:
            terminal, error = "environment_unavailable", str(exc)
            break
        if env.seabed.depth < MIN_DEPTH_M:
            terminal, error = "shallow_water", "The executed state is shallower than 2 m"
            break
        previous[1] = x[13]
        forcing = forcing_vector(env, physical.parameters, origin[0])
        target = points[leg + 1]

        def safe_course(position, velocity, recovery=False):
            return chart.safe_course(position, velocity, target, waypoint_clearance[leg + 1], recovery=recovery)

        try:
            anchor, direction, info = guidance.reference(
                x, points[leg], target, np.radians(env.wind.direction), elapsed, leg,
                controller=nominal_guide_model, forcing=forcing, safe_course=safe_course,
                recovery_course=lambda p, v: safe_course(p, v, recovery=True), coast=chart.coast,
                coverage=coverage,
            )
        except (ValueError, RuntimeError) as exc:
            terminal, error = "guidance_failure", str(exc)
            break

        cycle_started = perf_counter()
        try:
            controller_calls += 1
            if planner:
                observation = builder.observe(boat, env, last_action) if builder else None
                recovery = any(info.get(k, False) for k in (
                    "coastal_recovery", "coverage_recovery", "coverage_model_recovery",
                ))
                command, path = planner.choose(
                    observation, x, forcing, anchor, direction, previous,
                    leg_start=points[leg], waypoint=target, elapsed=elapsed,
                    leg_index=leg, path_safe=chart.path_safe, recovery=recovery,
                )
                diagnostics = dict(planner.last_diagnostics)
            else:
                command, path = physical.choose(x, forcing, anchor, direction, previous)
                diagnostics = dict(physical.last_diagnostics, source="calibrated_nmpc")
            if not chart.path_safe(path[:2].T):
                raise RuntimeError("Predicted control path leaves chart-safe cells")
            if (not np.isfinite(command).all() or np.any(command < physical.lower - 1e-7)
                    or np.any(command > physical.upper + 1e-7)
                    or np.any(np.abs(command - previous) > physical.slew + 1e-7)):
                raise RuntimeError("Optimizer returned an infeasible actuator command")
        except (RuntimeError, ValueError, ArithmeticError) as exc:
            terminal, error = "controller_failure", str(exc)
            break
        diagnostics["cycle_seconds"] = perf_counter() - cycle_started
        action = BoatAction(*np.degrees(command))

        try:
            substeps = plant.step_trace(boat, action, env, DT)
            depths = trace_depths(world.bathymetry, substeps)
            if not np.isfinite(depths).all():
                raise ValueError("Missing depth at an executed Fossen substep")
        except (ValueError, ArithmeticError) as exc:
            terminal, error = "plant_failure", str(exc)
            break
        unsafe = np.flatnonzero(depths < MIN_DEPTH_M)
        subdivisions = len(substeps)
        count = int(unsafe[0]) + 1 if len(unsafe) else subdivisions
        minimum = min(float(d) for d in depths[:count])
        min_depth = min(min_depth, minimum)
        boat = substeps[count - 1]
        next_elapsed = elapsed + DT * count / subdivisions
        next_x = state_vector(boat, origin)
        if not np.isfinite(next_x).all():
            terminal, error = "plant_failure", "Executed state is nonfinite"
            break
        trace.append(_decision_row(
            x, previous, command, path, next_x, env, leg, elapsed, minimum, diagnostics, info,
        ))
        elapsed, previous, last_action = next_elapsed, command.copy(), action
        if len(unsafe):
            terminal, error = "shallow_water", "Executed substep reached water shallower than 2 m"
            break

        distance = float(np.linalg.norm(next_x[:2] - target))
        if distance <= WAYPOINT_RADIUS_M:
            events.append({
                "waypoint_index": leg + 1,
                "waypoint_name": route.waypoints[leg + 1].name,
                "time_s": elapsed,
                "distance_m": distance,
                "state_ne_m": next_x[:2].tolist(),
            })
            leg += 1
            if leg == len(points) - 1:
                terminal = "completed"
                break
            watchdog_wind = np.radians(env.wind.direction)
            best_distance = sailing_distance(next_x[:2], points[leg + 1], watchdog_wind)
            last_progress = elapsed
        else:
            effort = sailing_distance(next_x[:2], target, watchdog_wind)
            if best_distance - effort > 5.0:
                best_distance, last_progress = effort, elapsed
            elif elapsed - last_progress >= STALL_SECONDS:
                guidance.last_refresh = -1e9
                guidance.last_switch = -1e9
                last_progress = elapsed
                diagnostics["stall_recovery"] = True

    records = [row["controller"] for row in trace]
    fallback = Counter(row["fallback_reason"] for row in records if row.get("fallback_reason"))
    seconds = [row["cycle_seconds"] for row in records]
    final = state_vector(boat, origin)
    summary = dict(
        arm=arm, terminal=terminal, error=error, elapsed_s=elapsed, decisions=len(trace),
        controller_calls=controller_calls, minimum_executed_depth_m=min_depth,
        reached_waypoints=len(events), target_waypoints=len(points) - 1,
        final_distance_to_next_waypoint_m=float(np.linalg.norm(
            final[:2] - points[min(leg + 1, len(points) - 1)],
        )),
        tactical_refreshes=sum(d.get("tactical_refreshed", False) for d in records),
        tactical_applied_decisions=sum(d.get("tactical_applied", False) for d in records),
        same_grid_latent_choice_differs=sum(d.get("same_grid_latent_choice_differs", False) for d in records),
        learned_decisions=sum(d["source"] == "sail_jepa_mpc" for d in records),
        fallback_count=sum(fallback.values()) if planner else sum(d["fallback"] for d in records),
        fallback_reasons=dict(fallback),
        cycle_p50_ms=float(np.percentile(seconds, 50) * 1000) if seconds else None,
        cycle_p95_ms=float(np.percentile(seconds, 95) * 1000) if seconds else None,
        cycle_deadline_misses=sum(value > DT for value in seconds),
        wall_s=perf_counter() - began,
    )
    return {"summary": summary, "trace": trace, "waypoint_events": events}


def verify_arrivals(record, points):
    target, expected = 1, []
    for row in record["trace"]:
        if row["minimum_substep_depth_m"] < MIN_DEPTH_M:
            break
        new_position = row["next_executed_state"][:2]
        distance = float(np.linalg.norm(np.asarray(new_position) - points[target]))
        if distance <= WAYPOINT_RADIUS_M:
            expected.append((target, row["time_s"] + DT, distance, new_position))
            target += 1
            if target == len(points):
                break
    observed = [
        (event["waypoint_index"], event["time_s"], event["distance_m"], event["state_ne_m"])
        for event in record["waypoint_events"]
    ]
    if expected != observed:
        raise RuntimeError("Waypoint events differ from the ordered actual-state audit")
    if (target == len(points)) != (record["summary"]["terminal"] == "completed"):
        raise RuntimeError("Mission terminal status disagrees with audited arrivals")
    return len(expected)


def _write_trace(path, record):
    temporary = path.with_suffix(".tmp")
    raw = json.dumps(record, separators=(",", ":"), allow_nan=False).encode("utf-8")
    temporary.write_bytes(gzip.compress(raw, mtime=0))
    temporary.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=ROOT / "model.pt")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "demo")
    parser.add_argument("--route", type=Path, default=DEFAULT_ROUTE)
    parser.add_argument("--compiled-dir", type=Path, default=COMPILED)
    parser.add_argument("--max-seconds", type=int, default=7200)
    args = parser.parse_args()
    end = START + np.timedelta64(args.max_seconds, "s")
    if args.max_seconds <= 0 or args.max_seconds % DT or end > ENVIRONMENT_END:
        parser.error("--max-seconds must be a positive multiple of 5 within the weather archive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if (args.output_dir / "comparison.json").exists():
        parser.error("Choose a fresh output directory to keep the previous demo comparison")

    torch.set_num_threads(1)
    checkpoint = torch.load(args.model, map_location="cpu", weights_only=True)
    model = SailJEPA(SailJEPAConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval().requires_grad_(False)
    route = Route.load_gpx(args.route)
    origin = np.asarray((route.departure.latitude, route.departure.longitude))
    scale = METRES_PER_DEGREE_LATITUDE * np.array([1.0, np.cos(np.radians(origin[0]))])
    coordinates = np.asarray([(w.latitude, w.longitude) for w in route.waypoints])
    points = (coordinates - origin) * scale
    if len(points) < 2 or np.any(np.linalg.norm(np.diff(points, axis=0), axis=1) < 1e-6):
        parser.error("The GPX needs ordered non-duplicate legs")
    archive = archive_for_route(args.route)
    world = marine_replay_world(archive, start_time=START, end_time=end, route=route)
    try:
        chart = ChartSafety(world.bathymetry, origin, scale)
        coverage = MarineCoverageBoundary(world, origin)
        results = []
        for arm in ARMS:
            record = run_episode(
                arm, model, route, world, chart, coverage, args.compiled_dir, points, origin, args.max_seconds,
            )
            checked = verify_arrivals(record, points)
            record["summary"]["verified_ordered_arrivals"] = checked
            record["origin"] = origin.tolist()
            record["waypoints_ne_m"] = points.tolist()
            trace = args.output_dir / f"{arm}.json.gz"
            _write_trace(trace, record)
            result = dict(record["summary"], trace=trace.name, trace_sha256=sha(trace))
            results.append(result)
            print(json.dumps(result, indent=2), flush=True)
    finally:
        world.close()
    baseline, matched, learned = results

    def paired_change(reference):
        if learned["terminal"] == reference["terminal"] == "completed":
            return 100.0 * (learned["elapsed_s"] / reference["elapsed_s"] - 1.0)
        return None

    comparison = dict(
        route=str(args.route), route_sha256=sha(args.route), model=str(args.model),
        model_sha256=sha(args.model), weather_archive=archive, launch_utc=str(START),
        mission_cap_s=args.max_seconds, control_period_s=DT, waypoints_radius_m=WAYPOINT_RADIUS_M,
        minimum_chart_depth_m=MIN_DEPTH_M, ais_feed_available=False, results=results,
        paired_completed_elapsed_change_pct=paired_change(baseline),
        paired_completed_elapsed_change_vs_matched_grid_pct=paired_change(matched),
        interpretation=(
            "One matched route and weather realization. The calibrated baseline uses exact IPOPT "
            "over 20 s. SAIL-JEPA uses a 30 s candidate grid with the calibrated rollouts, "
            "learned tactical reference and latent objective. The matched Fossen grid uses the "
            "same horizon, controls, physical path checks and fallback as SAIL-JEPA. "
            "The same-grid counter isolates within-cycle changes from the latent objective "
            "with the selected tactical reference held fixed."
        ),
    )
    write_json(args.output_dir / "comparison.json", comparison)


if __name__ == "__main__":
    main()
