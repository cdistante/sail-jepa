"""Generate paired, physically integrated SAIL-JEPA windows on every training-star leg."""

from __future__ import annotations

import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import dataclass, replace
import gzip
import json
import multiprocessing
from pathlib import Path

import numpy as np
import torch

from scripts.benchmark_greybox_routes import sha, write_json
from scripts.benchmark_jepa_dynamics import trace_depths
from scripts.prepare_jepa_weather import ROUTE, boat_from_vector, environment
from scripts.train_greybox_demo import demo_plant_parameters
from world._geo import METRES_PER_DEGREE_LATITUDE, normalise_time
from world.adajepa_wind_replay import marine_replay_world
from world.boat import BoatAction
from world.casadi_6dof import state_vector
from world.fossen_6dof import Fossen6DOFSaildroneDynamics
from world.sail_jepa_data import (
    ACTION_SCALE_DEG,
    DEFAULT_HISTORY_STEPS,
    STEP_SECONDS,
    SailJEPAObservationBuilder,
    _center_history,
    _ground_velocity,
    _sensor_rows,
    _stack_packets,
    collate_sail_jepa,
    physics_features,
    route_features,
)


ROOT = Path("runs/sail-jepa-star-variation-20261209/data")
SOURCE = Path("runs/jepa-routes-20261208/missions/offshore_train_spokes_nmpc_nominal.json.gz")
LOW_STEPS = 6
HISTORY = DEFAULT_HISTORY_STEPS
BLOCK_FRAMES = HISTORY + LOW_STEPS + 2
WEATHER = {
    "train": [
        ("light_north", (2.4, 5, 0.55, 4.3, 0.07, 265)),
        ("moderate_east", (5.0, 90, 0.85, 5.2, 0.16, 0)),
        ("strong_south", (10.4, 173, 1.65, 6.7, 0.18, 110)),
        ("moderate_southwest", (6.2, 225, 1.10, 5.8, 0.24, 45)),
        ("strong_northwest", (11.4, 302, 1.77, 7.3, 0.25, 205)),
        ("light_southeast", (3.4, 132, 0.70, 5.0, 0.11, 315)),
        ("westerly_swell", (7.5, 275, 1.46, 7.1, 0.22, 200)),
    ],
    "validation": [
        ("light_northeast", (2.9, 42, 0.51, 4.6, 0.09, 140)),
        ("moderate_southeast", (7.1, 149, 1.25, 6.4, 0.20, 320)),
        ("fresh_west", (8.9, 253, 1.37, 6.8, 0.29, 68)),
    ],
    "test": [
        ("easterly_swell", (4.4, 112, 1.35, 7.8, 0.24, 290)),
        ("strong_southwest", (11.0, 234, 1.90, 6.1, 0.30, 95)),
        ("fresh_northeast", (8.2, 61, 1.12, 5.2, 0.27, 245)),
    ],
}
MANEUVERS = {
    "train": ("rudder_pulse", "flap_pulse", "opposed_steps", "alternating"),
    "validation": ("rudder_ramp", "flap_ramp"),
    "test": ("held_joint_offset", "crossed_pulse"),
}
MANEUVER_PROFILES = {
    "rudder_pulse": [(6, 0), (6, 0), (4, 0), (1, 0), (0, 0), (0, 0)],
    "flap_pulse": [(0, 5), (0, 7), (0, 5), (0, 2), (0, 0), (0, 0)],
    "opposed_steps": [(5, -4), (7, -6), (7, -6), (5, -4), (3, -2), (1, 0)],
    "alternating": [(6, 2), (6, 4), (0, 1), (-5, -2), (-7, -4), (-4, -2)],
    "rudder_ramp": [(1, 0), (2, 0), (3.5, 0), (5, 0), (6.5, 0), (8, 0)],
    "flap_ramp": [(0, 1), (0, 2), (0, 3.5), (0, 5), (0, 6.5), (0, 8)],
    "held_joint_offset": [(7, 6)] * LOW_STEPS,
    "crossed_pulse": [(6, -6), (8, -8), (2, -4), (-4, 4), (-7, 7), (-6, 7)],
}
SPLIT_SLOT = ("train", "train", "train", "validation", "test")
BLOCK_COUNTS = {"train": 16, "validation": 5, "test": 5}
REPEATS = {"train": 4, "validation": 2, "test": 2}


@dataclass(frozen=True)
class Replay:
    start: np.datetime64
    states: np.ndarray
    actions: np.ndarray
    legs: np.ndarray
    points: np.ndarray
    origin: tuple
    builder: SailJEPAObservationBuilder
    plant: Fossen6DOFSaildroneDynamics


_REPLAY = None


def load_replay(source):
    with gzip.open(source, "rt") as stream:
        record = json.load(stream)
    if record["summary"]["terminal"] != "completed":
        raise ValueError("The source star must cover all 16 ordered legs")
    start = normalise_time(record["summary"]["start_utc"])
    end = normalise_time(record["summary"]["end_utc"])
    world = marine_replay_world(record["summary"]["archive"], start_time=start, end_time=end)
    trace = record["trace"]
    if len(record["points"]) != 17 or not np.all(np.diff([r["time_s"] for r in trace]) == STEP_SECONDS):
        raise ValueError("Expected 16 ordered legs sampled at 5 s")
    return Replay(
        start, np.asarray([r["state"] for r in trace]), np.asarray([r["command_deg"] for r in trace]),
        np.asarray([r["leg"] for r in trace]), np.asarray(record["points"]), tuple(record["origin"]),
        SailJEPAObservationBuilder(world), Fossen6DOFSaildroneDynamics(demo_plant_parameters()),
    )


def select_blocks(replay, splits, seed, scale):
    rng = np.random.default_rng(seed)
    chosen = {split: [] for split in splits}
    for leg in range(16):
        times = np.flatnonzero(replay.legs == leg)
        if not len(times):
            raise ValueError(f"No source states for leg {leg + 1}")
        first, last = times[0], times[-1]
        blocks = np.arange(first, last - BLOCK_FRAMES + 2, BLOCK_FRAMES)
        # Assign along each entire leg, retaining short legs in each split.
        order = np.asarray([SPLIT_SLOT[i % len(SPLIT_SLOT)] for i in range(len(blocks))])
        for split in splits:
            eligible = blocks[order == split]
            count = max(1, round(BLOCK_COUNTS[split] * scale))
            if len(eligible) < count:
                raise ValueError(f"Only {len(eligible)} {split} blocks for leg {leg + 1}, need {count}")
            # Uniformly cover the selected leg instead of drawing in proportion to travel time.
            rank = np.rint(np.linspace(0, len(eligible) - 1, count)).astype(int)
            for block in eligible[rank]:
                chosen[split].append((leg, int(block), int(rng.integers(1, 2**32))))
    return chosen


def gust_schedule(mean, rng):
    """Correlated wind speed/direction and slower current and wave fluctuations."""
    speed, direction, height, period, current, current_direction = mean
    count = HISTORY + LOW_STEPS
    gust = np.zeros((count, 4))
    for i in range(1, count):
        gust[i] = 0.76 * gust[i - 1] + rng.normal(size=4) * np.sqrt(1 - 0.76**2)
    speeds = np.clip(speed * (1 + 0.13 * gust[:, 0]), 1.2, 14.0)
    headings = (direction + 11 * gust[:, 1]) % 360.0
    heights = np.clip(height * (1 + 0.06 * gust[:, 2]), 0.3, 2.2)
    currents = np.clip(current * (1 + 0.08 * gust[:, 3]), 0.02, 0.4)
    return np.column_stack((speeds, headings, heights, np.full(count, period),
                            currents, np.full(count, current_direction)))


def synthetic_observation(boat, forcing, index, wave_offset):
    replay = _REPLAY
    weather = environment(boat, forcing)
    when = replay.start + np.timedelta64(index * STEP_SECONDS, "s")
    depth = replay.builder.world.bathymetry.sample(boat.latitude, boat.longitude)
    wave = replace(weather.wave, direction=(weather.wind.direction + wave_offset) % 360.0)
    return replace(weather, wave=wave, seabed=depth, time=when)


def bounded_action(boat, desired):
    lower = np.maximum([-15.0, -15.0], np.array([boat.rudder, boat.flap]) - [7.5, 5.0])
    upper = np.minimum([15.0, 15.0], np.array([boat.rudder, boat.flap]) + [7.5, 5.0])
    return BoatAction(*np.clip(desired, lower, upper))


def integrate(boat, action, observation):
    replay = _REPLAY
    path = replay.plant.step_trace(boat, action, observation, STEP_SECONDS)
    depth = trace_depths(replay.builder.world.bathymetry, path)
    if not np.isfinite(depth).all() or depth.min() < 2.0:
        raise ValueError("Simulated star window left chart-safe water")
    return path[-1]


def weather_packet(boat, observation, own_ne):
    replay = _REPLAY
    packet = replay.builder.context(boat.latitude, boat.longitude, observation.time, own_ne)
    grid = packet["weather"]
    mask = np.rint(grid[8] * 7).astype(int)
    centre = grid.shape[-1] // 2
    wave_direction = np.radians(observation.wave.direction)
    centre_values = np.array([
        observation.wind.u / 15.0, observation.wind.v / 15.0,
        observation.current.u / 0.5, observation.current.v / 0.5,
        observation.wave.height / 2.0, observation.wave.peak_period / 10.0,
        np.sin(wave_direction), np.cos(wave_direction),
    ])
    # Apply synthetic point conditions with damped spatial deviations from archived
    # past-valid weather. Gaps retain the native product masks.
    for selection, bit in ((slice(0, 2), 1), (slice(2, 4), 2), (slice(4, 8), 4)):
        valid = (mask & bit) != 0
        layers = grid[selection]
        if valid.any():
            template = layers[:, centre, centre] if valid[centre, centre] else np.mean(layers[:, valid], axis=1)
            layers[:, valid] = centre_values[selection, None] + 0.25 * (layers[:, valid] - template[:, None])
        layers[:, centre, centre] = centre_values[selection]
    grid[4] = np.maximum(grid[4], 0)
    grid[5] = np.maximum(grid[5], 0)
    directions = grid[6:8]
    magnitude = np.linalg.norm(directions, axis=0)
    np.divide(directions, magnitude, out=directions, where=magnitude > 1e-8)
    grid[8, centre, centre] = 1.0
    packet["weather_available"] = np.asarray(True)
    return packet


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
        packet = weather_packet(boats[i], observations[i], ground[i])
        first = max(0, i - HISTORY + 1)
        telemetry = _center_history(rows[first:i + 1], anchor, HISTORY)
        telemetry[:, 1] *= east_scale
        packet["telemetry"] = telemetry
        packets.append(packet)
    return states, packets


def make_pair(block, group_index, repeat, split, pair_index, seed):
    leg, start, block_seed = block
    replay = _REPLAY
    rng = np.random.default_rng(np.random.SeedSequence([seed, block_seed, repeat]))
    name, weather = WEATHER[split][group_index % len(WEATHER[split])]
    maneuver = MANEUVERS[split][group_index % len(MANEUVERS[split])]
    weather_values = gust_schedule(weather, rng)
    wave_offset = rng.uniform(-32.0, 32.0)
    rudder = replay.actions[start - 1, 0] if start else 0.0
    boat = replace(boat_from_vector(replay.states[start], replay.origin),
                   rudder=float(rudder), wave_phase_rad=float(rng.uniform(0, 2 * np.pi)))
    teacher = replay.actions[start:start + HISTORY + LOW_STEPS - 1].copy()
    teacher += rng.uniform(-1.5, 1.5, teacher.shape)
    history, observed = [], []
    for i in range(HISTORY):
        context = synthetic_observation(boat, weather_values[i], start + i, wave_offset)
        history.append(boat)
        observed.append(context)
        if i < HISTORY - 1:
            boat = integrate(boat, bounded_action(boat, teacher[i]), context)
    anchor = state_vector(boat, replay.origin)[:2]
    states, packets = encode_sequence(history, observed, anchor, [HISTORY - 1])
    current = physics_features(states[-1], anchor)
    context = packets[0]
    route = route_features(anchor, replay.points[leg], replay.points[leg + 1])
    direction = np.sign(rng.uniform(-1.0, 1.0))
    magnitude = rng.uniform(0.7, 1.3)
    perturbation = direction * magnitude * np.asarray(MANEUVER_PROFILES[maneuver])
    reference = teacher[HISTORY - 1:]
    def branch(actions):
        actual = nominal = boat
        actual_boats, actual_observations = history.copy(), observed.copy()
        executed_actions, forecast = [], []
        for k, desired in enumerate(actions):
            action = bounded_action(actual, desired)
            actual = integrate(actual, action, actual_observations[-1])
            # Exact calibrated physics with present weather held over the 30 s
            # horizon. It receives the same executed, future-bounded actions.
            nominal = replay.plant.step(nominal, action, observed[-1], STEP_SECONDS)
            forecast.append(state_vector(nominal, replay.origin))
            step = HISTORY + k
            actual_boats.append(actual)
            actual_observations.append(synthetic_observation(
                actual, weather_values[step], start + step, wave_offset,
            ))
            executed_actions.append((action.rudder, action.flap))
        future_indices = list(range(HISTORY, HISTORY + LOW_STEPS))
        states, targets = encode_sequence(actual_boats, actual_observations, anchor, future_indices)
        sample = dict(
            context=context,
            actions=np.asarray(executed_actions, dtype=np.float32) / ACTION_SCALE_DEG,
            low_target=_stack_packets(targets),
            physics_current=current,
            physics_future=physics_features(states[HISTORY:], anchor),
            route_context=route,
            tactical_horizon_seconds=np.asarray(600, dtype=np.float32),
            tactical_target=context,
            tactical_subgoal=np.zeros(5, dtype=np.float32),
            low_valid=np.ones(LOW_STEPS, dtype=bool),
            tactical_valid=np.asarray(False),
        )
        return sample, physics_features(np.asarray(forecast), anchor)

    baseline, baseline_forecast = branch(reference)
    alternative, alternative_forecast = branch(reference + perturbation)
    reversed_profile = np.array_equal(baseline["actions"], alternative["actions"])
    if reversed_profile:
        # If all requests push against an active limit, excite the same
        # maneuver family with the opposite sign.
        alternative, alternative_forecast = branch(reference - perturbation)
    if np.array_equal(baseline["actions"], alternative["actions"]):
        raise ValueError("Neither polarity of the paired profile changed the feasible commands")
    paired_samples = [baseline, alternative]
    nominal_predictions = [baseline_forecast, alternative_forecast]
    metadata = dict(
        pair_index=pair_index, leg=leg + 1, source_start=start,
        source_span=[start, start + BLOCK_FRAMES - 1], weather=name, maneuver=maneuver,
        observed_wind_speed_mps=float(weather_values[HISTORY - 1, 0]), reversed_profile=bool(reversed_profile),
    )
    return paired_samples, nominal_predictions, metadata


def process_block(job):
    split, block_index, block, seed = job
    pairs = []
    for repeat in range(REPEATS[split]):
        index = block_index * REPEATS[split] + repeat
        pairs.append(make_pair(block, index, repeat, split, index, seed))
    return pairs


def _validate_work(splits):
    source_ticks = {}
    for split, jobs in splits.items():
        source_ticks[split] = {
            step for _, start, _ in jobs for step in range(start, start + BLOCK_FRAMES)
        }
    for split, ticks in source_ticks.items():
        for other, other_ticks in source_ticks.items():
            if split != other and ticks & other_ticks:
                raise RuntimeError(f"Source-state overlap between {split} and {other}")
    for groups in (WEATHER, MANEUVERS):
        names = [name for group in groups.values() for name in (
            [entry[0] for entry in group] if groups is WEATHER else group
        )]
        if len(set(names)) != len(names):
            raise RuntimeError("Weather or maneuver group is shared between splits")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output-dir", type=Path, default=ROOT)
    parser.add_argument("--source", type=Path, default=SOURCE)
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42009)
    parser.add_argument("--scale", type=float, default=1.0, help="Fraction of source blocks per leg")
    args = parser.parse_args()
    if not 0 < args.scale <= 1 or args.workers < 1:
        parser.error("Use a scale in (0, 1] and a positive worker count")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if any((args.output_dir / (split + ".pt")).exists() for split in WEATHER):
        parser.error("Choose a fresh directory to preserve completed data caches")
    torch.set_num_threads(1)
    global _REPLAY
    _REPLAY = load_replay(args.source)
    work = select_blocks(_REPLAY, WEATHER, args.seed, args.scale)
    _validate_work(work)
    signature = dict(
        source=str(args.source), source_sha256=sha(args.source), route=str(ROUTE),
        route_sha256=sha(ROUTE), script_sha256=sha(Path(__file__)), seed=args.seed, scale=args.scale,
    )
    manifest = dict(
        signature=signature, dt_seconds=STEP_SECONDS, history_steps=HISTORY, low_steps=LOW_STEPS,
        plant_substep_seconds=0.05, source_blocks_disjoint=True, weather_groups_disjoint=True,
        maneuver_groups_disjoint=True, tactical_labels_available=False, balanced_all_16_star_legs=True,
        full_star_closed_loop=False, real_vessel_data=False, ais_feed_available=False,
        notes=(
            "Each pair starts at the same causal history and uses a common synthetic gust schedule. "
            "The base segment replays dithered teacher actions and the counterfactual changes future commands "
            "with actuator and slew limits. Both branches use the same physical Fossen simulator. "
            "Weather maps show current synthetic conditions with attenuated past-valid archived spatial structure. "
            "Tactical training is supplied by a separate archived route run."
        ),
        splits={},
    )
    try:
        # Linux fork shares the read-only archive arrays between workers.
        with ProcessPoolExecutor(max_workers=args.workers, mp_context=multiprocessing.get_context("fork")) as pool:
            for split, blocks in work.items():
                jobs = [(split, i, block, args.seed) for i, block in enumerate(blocks)]
                data, nominal, items, ids = [], [], [], []
                for count, pairs in enumerate(pool.map(process_block, jobs, chunksize=2), start=1):
                    for pair, reference, metadata in pairs:
                        data.extend(pair)
                        nominal.extend(reference)
                        items.append(metadata)
                        ids.extend([metadata["pair_index"]] * 2)
                    if count % 16 == 0:
                        print(f"{split} source blocks {count}/{len(blocks)}", flush=True)
                batch = collate_sail_jepa(data)
                if not torch.isfinite(batch.physics_future).all() or not torch.isfinite(batch.context.telemetry).all():
                    raise ValueError("Generated dataset contains nonfinite observations")
                if not torch.equal(batch.context.telemetry[::2], batch.context.telemetry[1::2]):
                    raise RuntimeError("Pair branches must share the same causal telemetry")
                changes = ((batch.actions[::2] - batch.actions[1::2]).abs() * ACTION_SCALE_DEG).amax(dim=(1, 2))
                summary = dict(
                    examples=len(data), pairs=len(items), legs=dict(Counter(row["leg"] for row in items)),
                    weather_groups=dict(Counter(row["weather"] for row in items)),
                    maneuver_groups=dict(Counter(row["maneuver"] for row in items)),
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
