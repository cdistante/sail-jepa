"""Replay distinct archived weather dates on all 16 SAIL-JEPA training-star legs."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace
import gzip
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark_greybox_routes import sha, write_json
from scripts.benchmark_jepa_dynamics import trace_depths
from scripts.prepare_jepa_weather import ROUTE, boat_from_vector
from scripts.prepare_sail_jepa_star_variation import (
    ACTION_SCALE_DEG, BLOCK_FRAMES, HISTORY, LOW_STEPS, MANEUVERS, MANEUVER_PROFILES,
    SOURCE, STEP_SECONDS, Replay, bounded_action, select_blocks,
)
from scripts.train_greybox_demo import demo_plant_parameters
from world._geo import METRES_PER_DEGREE_LATITUDE
from world.adajepa_wind_replay import marine_replay_world
from world.casadi_6dof import state_vector
from world.fossen_6dof import Fossen6DOFSaildroneDynamics
from world.sail_jepa_data import (
    SailJEPAObservationBuilder, _center_history, _sensor_rows, _stack_packets,
    collate_sail_jepa, physics_features, route_features,
)
from world.world import WorldObservation


ROOT = Path("runs/sail-jepa-star-variation-20261209/multiday/data")
ARCHIVE = "all-routes-20261206"
ARCHIVE_START = np.datetime64("2026-11-19T00:00:00")
ARCHIVE_END = np.datetime64("2026-12-06T21:00:00")
ALL_DAYS = tuple(str(d) for d in np.arange("2026-11-19", "2026-12-07", dtype="datetime64[D]"))
VALIDATION_DAYS = ("2026-11-24", "2026-11-28", "2026-12-03")
TEST_DAYS = ("2026-11-26", "2026-12-01", "2026-12-06")
DAYS = {
    "train": tuple(day for day in ALL_DAYS if day not in VALIDATION_DAYS + TEST_DAYS),
    "validation": VALIDATION_DAYS,
    "test": TEST_DAYS,
}
PER_DAY = {"train": 6, "validation": 4, "test": 4}  # Paired windows per leg.
_REPLAY = None


def load_replay(source):
    with gzip.open(source, "rt") as stream:
        record = json.load(stream)
    if record["summary"]["terminal"] != "completed" or len(record["points"]) != 17:
        raise ValueError("The archived source star must cover all 16 ordered legs")
    trace = record["trace"]
    if not np.all(np.diff([r["time_s"] for r in trace]) == STEP_SECONDS):
        raise ValueError("Star replay does not have the 5 s control cadence")
    world = marine_replay_world(ARCHIVE, start_time=ARCHIVE_START, end_time=ARCHIVE_END)
    return Replay(
        ARCHIVE_START, np.asarray([r["state"] for r in trace]), np.asarray([r["command_deg"] for r in trace]),
        np.asarray([r["leg"] for r in trace]), np.asarray(record["points"]), tuple(record["origin"]),
        SailJEPAObservationBuilder(world), Fossen6DOFSaildroneDynamics(demo_plant_parameters()),
    )


def make_jobs(blocks, split, seed):
    rng = np.random.default_rng(np.random.SeedSequence([seed, len(DAYS[split]), len(split)]))
    per_leg = {leg: [block for block in blocks if block[0] == leg] for leg in range(16)}
    for day in DAYS[split]:
        windows_on_date = 16 * PER_DAY[split]
        # All interpolation neighbours stay on the allocated UTC day. The
        # selected control window (105 s) also ends well before 18:00.
        minutes = np.linspace(3 * 60 + 15, 17 * 60 + 45, windows_on_date).round().astype(int)
        starts = np.datetime64(day) + rng.permutation(minutes).astype("timedelta64[m]")
        jobs = []
        index = 0
        for leg in range(16):
            eligible = per_leg[leg]
            picks = rng.choice(len(eligible), size=PER_DAY[split], replace=False)
            for pick in picks:
                # The source-state block and synthetic launch date are separate.
                # Weather later than the new launch is only observed after advancing.
                jobs.append(
                    (split, day, starts[index], eligible[pick], int(rng.integers(1, 2**32))),
                )
                index += 1
        yield day, jobs


def archive_observation(boat, when):
    world = _REPLAY.builder.world
    position = (boat.latitude, boat.longitude)
    return WorldObservation(
        when, boat, world.weather.sample(*position, when), world.waves.sample(*position, when),
        world.currents.sample(*position, when), world.bathymetry.sample(*position), None, None, (),
    )


def integrate(boat, action, observation):
    trace = _REPLAY.plant.step_trace(boat, action, observation, STEP_SECONDS)
    depth = trace_depths(_REPLAY.builder.world.bathymetry, trace)
    if not np.isfinite(depth).all() or depth.min() < 2.0:
        raise ValueError("An executed substep crossed a shallow or unknown GEBCO cell")
    return trace[-1]


def encode_sequence(boats, observations, anchor, indices):
    replay = _REPLAY
    states = np.asarray([state_vector(boat, replay.origin) for boat in boats])
    winds = np.asarray([[o.wind.v, o.wind.u] for o in observations])
    currents = np.asarray([[o.current.v, o.current.u] for o in observations])
    depths = np.asarray([o.seabed.depth for o in observations])
    rows, ground = _sensor_rows(states, winds, currents, depths, np.arange(len(boats)) * STEP_SECONDS,
                                np.asarray([b.rudder for b in boats]))
    anchor_latitude = replay.origin[0] + anchor[0] / METRES_PER_DEGREE_LATITUDE
    east_scale = np.cos(np.radians(anchor_latitude)) / np.cos(np.radians(replay.origin[0]))
    packets = []
    for i in indices:
        boat, observation = boats[i], observations[i]
        packet = replay.builder.context(boat.latitude, boat.longitude, observation.time, ground[i])
        first = max(0, i - HISTORY + 1)
        telemetry = _center_history(rows[first:i + 1], anchor, HISTORY)
        telemetry[:, 1] *= east_scale
        packet["telemetry"] = telemetry
        packets.append(packet)
    return states, packets


def make_pair(job):
    split, day, launch, (leg, source, block_seed), seed = job
    replay = _REPLAY
    rng = np.random.default_rng(np.random.SeedSequence([seed, block_seed]))
    history, observed = [], []
    rudder = replay.actions[source - 1, 0] if source else 0.0
    boat = replace(boat_from_vector(replay.states[source], replay.origin),
                   rudder=float(rudder), wave_phase_rad=float(rng.uniform(0, 2 * np.pi)))
    teacher = replay.actions[source:source + HISTORY + LOW_STEPS - 1].copy()
    teacher += rng.uniform(-1.5, 1.5, teacher.shape)

    def observe(boat, index):
        return archive_observation(boat, launch + np.timedelta64(index * STEP_SECONDS, "s"))

    for i in range(HISTORY):
        context = observe(boat, i)
        history.append(boat)
        observed.append(context)
        if i < HISTORY - 1:
            boat = integrate(boat, bounded_action(boat, teacher[i]), context)
    anchor = state_vector(boat, replay.origin)[:2]
    states, packets = encode_sequence(history, observed, anchor, [HISTORY - 1])
    current = physics_features(states[-1], anchor)
    context = packets[0]
    route = route_features(anchor, replay.points[leg], replay.points[leg + 1])
    name = str(rng.choice(MANEUVERS[split]))
    profile = np.asarray(MANEUVER_PROFILES[name]) * rng.choice([-1.0, 1.0]) * rng.uniform(.7, 1.3)
    reference = teacher[HISTORY - 1:]

    def branch(candidate):
        actual = nominal = boat
        actual_boats, actual_observations = history.copy(), observed.copy()
        actions, forecast = [], []
        for k, requested in enumerate(candidate):
            action = bounded_action(actual, requested)
            actual = integrate(actual, action, actual_observations[-1])
            nominal = replay.plant.step(nominal, action, observed[-1], STEP_SECONDS)
            forecast.append(state_vector(nominal, replay.origin))
            actual_boats.append(actual)
            actual_observations.append(observe(actual, HISTORY + k))
            actions.append((action.rudder, action.flap))
        states, targets = encode_sequence(
            actual_boats, actual_observations, anchor, range(HISTORY, HISTORY + LOW_STEPS),
        )
        return dict(
            context=context, actions=np.asarray(actions, dtype=np.float32) / ACTION_SCALE_DEG,
            low_target=_stack_packets(targets), physics_current=current,
            physics_future=physics_features(states[HISTORY:], anchor), route_context=route,
            tactical_horizon_seconds=np.asarray(600, dtype=np.float32), tactical_target=context,
            tactical_subgoal=np.zeros(5, dtype=np.float32), low_valid=np.ones(LOW_STEPS, dtype=bool),
            tactical_valid=np.asarray(False),
        ), physics_features(np.asarray(forecast), anchor)

    baseline, baseline_forecast = branch(reference)
    variation, variation_forecast = branch(reference + profile)
    opposite = np.array_equal(baseline["actions"], variation["actions"])
    if opposite:
        variation, variation_forecast = branch(reference - profile)
    if np.array_equal(baseline["actions"], variation["actions"]):
        raise ValueError(f"Neither polarity changed commands for {name} on leg {leg + 1} at {launch}")
    env = observed[-1]
    return [baseline, variation], [baseline_forecast, variation_forecast], dict(
        leg=leg + 1, source_start=source, source_span=[source, source + BLOCK_FRAMES - 1],
        weather_day=day, weather_start_utc=str(launch), observed_at_utc=str(env.time),
        maneuver=name, reversed_profile=bool(opposite), wind_speed_mps=float(env.wind.speed),
        wind_from_deg=float(env.wind.direction), significant_wave_height_m=float(env.wave.height),
        peak_wave_period_s=float(env.wave.peak_period), surface_current_speed_mps=float(env.current.speed),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=46019)
    args = parser.parse_args()
    if args.workers < 1:
        parser.error("--workers must be positive")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / (split + ".pt")).exists() for split in DAYS):
        parser.error("Choose a fresh output directory to preserve previous caches")
    torch.set_num_threads(1)
    global _REPLAY
    _REPLAY = load_replay(args.source)
    blocks = select_blocks(_REPLAY, DAYS, args.seed, scale=1.0)
    spans = {
        split: {i for _, start, _ in own for i in range(start, start + BLOCK_FRAMES)}
        for split, own in blocks.items()
    }
    if sum(map(len, spans.values())) != len(set().union(*spans.values())):
        raise RuntimeError("Star source-state blocks overlap across splits")
    signature = dict(
        source=str(args.source), source_sha256=sha(args.source), route=str(ROUTE),
        route_sha256=sha(ROUTE), script_sha256=sha(Path(__file__)),
        weather_archive=ARCHIVE, seed=args.seed, days=DAYS,
        helper_sha256=sha(Path("scripts/prepare_sail_jepa_star_variation.py")),
    )
    manifest = dict(
        signature=signature, dt_seconds=STEP_SECONDS, history_steps=HISTORY, low_steps=LOW_STEPS,
        plant_substep_seconds=.05, source_blocks_disjoint=True, archive_dates_disjoint=True,
        maneuver_groups_disjoint=True, tactical_labels_available=False, balanced_all_16_star_legs=True,
        full_star_closed_loop=False, real_vessel_data=False, ais_feed_available=False,
        notes=(
            "The original star supplies launch states and teacher commands. Each run uses spatially "
            "interpolated archived GFS wind, wave and surface-current fields at its new date and "
            "executed location. Both branches share a 75 s causal history and exact current context. "
            "The independent Fossen 6-DOF plant integrates two slew-limited action paths, and its "
            "known-physics predictor sees the same candidate actions with present forcing held. "
            "The point forcing brackets stay inside each allocated day. Spatial inputs use the latest "
            "valid epoch at observation time. No weather values or tactical labels are fabricated."
        ),
        splits={},
    )
    try:
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for split, assigned in blocks.items():
                data, nominal, items, ids = [], [], [], []
                for day, jobs in make_jobs(assigned, split, args.seed):
                    for pair, reference, metadata in pool.map(make_pair, jobs, chunksize=2):
                        index = len(items)
                        items.append(dict(metadata, pair_index=index))
                        data.extend(pair)
                        nominal.extend(reference)
                        ids.extend([index, index])
                    print(f"{split} {day}: {len(jobs) * 2} windows on all 16 legs", flush=True)
                batch = collate_sail_jepa(data)
                changes = ((batch.actions[::2] - batch.actions[1::2]).abs() * ACTION_SCALE_DEG).amax(dim=(1, 2))
                summary = dict(
                    examples=len(data), pairs=len(items), legs=dict(Counter(row["leg"] for row in items)),
                    weather_groups=dict(Counter(row["weather_day"] for row in items)),
                    weather_days=list(DAYS[split]), maneuver_groups=dict(Counter(row["maneuver"] for row in items)),
                    paired_peak_command_delta_deg_quantiles=np.quantile(changes.numpy(), [0, .1, .5, .9, 1]).tolist(),
                    pair_records=items,
                )
                path = args.output_dir / (split + ".pt")
                temporary = path.with_suffix(".tmp")
                torch.save(dict(
                    batch=batch, metadata=summary, signature=signature,
                    physics_nominal_future=torch.from_numpy(np.stack(nominal)),
                    pair_index=torch.as_tensor(ids, dtype=torch.int64),
                ), temporary)
                temporary.replace(path)
                manifest["splits"][split] = dict(summary, path=str(path), sha256=sha(path))
                write_json(args.output_dir / "manifest.json", manifest)
                print(f"{split} ready: {len(data)} windows across all 16 legs", flush=True)
    finally:
        _REPLAY.builder.world.close()


if __name__ == "__main__":
    main()
