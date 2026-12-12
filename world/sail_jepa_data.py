"""Causal multimodal observations and route-disjoint data for SAIL-JEPA."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
from scipy.ndimage import distance_transform_edt
import torch
from torch.utils.data import Dataset

from ._geo import local_east_north_metres, normalise_time, offset_latitude_longitude
from .adajepa_spatial import _Field
from .adajepa_wind_replay import marine_replay_world
from .boat import BoatAction
from .fossen_6dof import _body_to_ned
from .sail_jepa import ObservationBatch, SailJEPABatch


SOURCE_ROOT = Path("runs/jepa-routes-20261208/missions")
ROUTE_SPLIT = {
    "train": (
        "naples_survey_12", "naples_v2_return", "otranto_survey_12",
        "otranto_v2_return", "offshore_train_spokes",
    ),
    "validation": ("offshore_validation_spokes",),
    "test": ("offshore_final_spokes",),
}
PHYSICS_POSITION_SCALE_M = 32.0
TACTICAL_POSITION_SCALE_M = 1000.0
STEP_SECONDS = 5
ACTION_SCALE_DEG = 15.0
WEATHER_SPACING_M = 5000.0
TERRAIN_SPACING_M = 250.0
DEFAULT_HISTORY_STEPS = 16
DEFAULT_MAP_CELLS = 9
DEFAULT_MAX_AIS = 12


def physics_features(states, origin_ne):
    """Map 14-state Fossen vectors to 13 physical targets, yaw on the unit circle."""
    x = np.asarray(states)
    position = (x[..., :2] - origin_ne) / PHYSICS_POSITION_SCALE_M
    yaw = x[..., 5:6]
    return np.concatenate(
        (position, x[..., 2:5], np.sin(yaw), np.cos(yaw), x[..., 6:12]), axis=-1,
    ).astype(np.float32)


def route_features(position_ne, start_ne, goal_ne):
    """Current ordered leg geometry, in the route's local north/east plane."""
    position = np.asarray(position_ne, dtype=float)
    start = np.asarray(start_ne, dtype=float)
    goal = np.asarray(goal_ne, dtype=float)
    leg = goal - start
    length = np.linalg.norm(leg)
    if not np.isfinite(length) or length < 1e-6:
        raise ValueError("A tactical target needs a finite nonzero route leg.")
    direction = leg / length
    offset = position - start
    cross = direction[0] * offset[1] - direction[1] * offset[0]
    along = direction @ offset / length
    return np.asarray(
        [*((goal - position) / TACTICAL_POSITION_SCALE_M), *direction,
         cross / TACTICAL_POSITION_SCALE_M, np.clip(along, -1.0, 2.0)],
        dtype=np.float32,
    )


def _ground_velocity(x, current_ne):
    rotation = np.asarray(_body_to_ned(*x[3:6]))
    return (rotation @ x[6:9])[:2] + current_ne


def _sensor_rows(states, wind_ne, current_ne, depth, times, rudder_deg):
    """Shared sensor proxy for logs and the simulator. Position is rebased later."""
    states = np.asarray(states)
    count = len(states)
    result = np.zeros((count, 24), dtype=np.float32)
    result[:, :13] = physics_features(states, np.zeros(2))
    if count > 1:
        acceleration = np.diff(states[:, 6:9], axis=0) / np.diff(times)[:, None]
        result[1:, 13:16] = acceleration
    result[:, 16] = np.where(np.isfinite(depth), np.log1p(np.clip(depth, 0, 6000)) / np.log1p(6000), -1)
    yaw = states[:, 5]
    # Apparent air movement is measured relative to own ground velocity.
    ground_ne = np.asarray([_ground_velocity(x, c) for x, c in zip(states, current_ne)])
    apparent_ne = wind_ne - ground_ne
    apparent_speed = np.linalg.norm(apparent_ne, axis=1)
    apparent_from = np.arctan2(-apparent_ne[:, 1], -apparent_ne[:, 0]) - yaw
    wind_available = np.isfinite(apparent_speed)
    result[:, 17] = np.where(wind_available, apparent_speed / 15.0, -1)
    result[:, 18] = np.where(wind_available & (apparent_speed > 1e-8), np.sin(apparent_from), 0.0)
    result[:, 19] = np.where(wind_available & (apparent_speed > 1e-8), np.cos(apparent_from), 0.0)
    result[:, 20] = np.linalg.norm(states[:, 6:8], axis=1)
    result[:, 21] = np.linalg.norm(ground_ne, axis=1)
    result[:, 22] = rudder_deg / ACTION_SCALE_DEG
    result[:, 23] = np.degrees(states[:, 13]) / ACTION_SCALE_DEG
    return result, ground_ne


def _center_history(rows, anchor, count):
    history = rows.copy()
    history[:, :2] -= np.asarray(anchor, dtype=np.float32) / PHYSICS_POSITION_SCALE_M
    if len(history) < count:
        padding = np.repeat(history[:1], count - len(history), axis=0)
        history = np.concatenate((padding, history))
    return history


def _read_point_field(field, latitude, longitude, when, *, depth=0.0):
    """Sample spatial interpolation at the latest archive epoch valid by 'when'."""
    axes = field.interpolator.grid
    seconds = float((normalise_time(when) - field.epoch) / np.timedelta64(1, "s"))
    sample = np.full((len(latitude), field.interpolator.values.shape[-1]), np.nan)
    epoch_index = np.searchsorted(axes[0], seconds, side="right") - 1
    if epoch_index < 0 or (seconds > axes[0][-1] and not getattr(field, "persist", False)):
        return sample
    valid = (
        (latitude >= min(axes[-2])) & (latitude <= max(axes[-2])) &
        (longitude >= min(axes[-1])) & (longitude <= max(axes[-1]))
    )
    coordinates = [np.full(valid.sum(), axes[0][epoch_index])]
    if field.has_depth:
        if not min(axes[1]) <= depth <= max(axes[1]):
            return sample
        coordinates.append(np.full(valid.sum(), depth))
    if valid.any():
        coordinates.extend((latitude[valid], longitude[valid]))
        # scipy's N-D interpolator can mix 0 * NaN from neighbouring times.
        # Interpolate this exact causal epoch as a purely spatial slice.
        from scipy.interpolate import RegularGridInterpolator
        key = (int(epoch_index), float(depth))
        cache = getattr(field, "_sail_slice", None)
        if cache is None or cache[0] != key:
            values = field.interpolator.values[epoch_index]
            spatial = RegularGridInterpolator(axes[1:], values, bounds_error=True)
            field._sail_slice = (key, spatial)
        sample[valid] = field._sail_slice[1](np.column_stack(coordinates[1:]))
    return sample


def _elevation(layer, latitude, longitude):
    values = np.full(len(latitude), np.nan)
    if layer is None or not layer.loaded:
        return values
    raster = layer._require_dataset()
    if hasattr(layer, "values") and hasattr(layer, "dx") and hasattr(layer, "dy"):
        rows = np.floor((latitude - raster.bounds.bottom) / layer.dy).astype(int)
        cols = np.floor((longitude - raster.bounds.left) / layer.dx).astype(int)
        valid = (
            (rows >= 0) & (rows < raster.height) & (cols >= 0) & (cols < raster.width)
        )
        values[valid] = layer.values[rows[valid], cols[valid]]
        return values
    for i, (lat, lon) in enumerate(zip(latitude, longitude)):
        try:
            values[i] = layer.sample(float(lat), float(lon)).elevation
        except ValueError:
            continue
    return values


def _ais_rows(targets, latitude, longitude, own_ne, max_ais, radius_m=15000.0):
    """Position, relative velocity, DCPA, signed TCPA, present range, motion mask."""
    candidates = []
    for target in targets:
        if not np.isfinite([target.latitude, target.longitude]).all():
            continue
        east, north = local_east_north_metres(target.latitude, target.longitude, latitude, longitude)
        relative = np.array([north, east])
        distance = np.linalg.norm(relative)
        if distance > radius_m:
            continue
        course = target.course if target.course is not None else target.heading
        speed = target.speed
        valid = (
            course is not None and speed is not None
            and np.isfinite([course, speed]).all() and speed >= 0.0
        )
        velocity = np.zeros(2)
        if valid:
            angle = np.deg2rad(course)
            velocity = speed * np.array([np.cos(angle), np.sin(angle)]) - own_ne
        speed_sq = velocity @ velocity
        tcpa = -(relative @ velocity) / speed_sq if speed_sq > 1e-6 else 0.0
        # CPA derived from sampled motion only. Negative TCPA marks receding motion.
        dcpa = np.linalg.norm(relative + np.clip(tcpa, 0, 1800) * velocity)
        row = np.r_[relative / 3000.0, velocity / 5.0, dcpa / 3000.0,
                    np.clip(tcpa / 900.0, -2.0, 2.0), distance / 3000.0, valid]
        candidates.append((float(distance), row))
    candidates.sort(key=lambda item: item[0])
    output = np.zeros((max_ais, 8), dtype=np.float32)
    mask = np.zeros(max_ais, dtype=bool)
    for i, (_, row) in enumerate(candidates[:max_ais]):
        output[i] = row
        mask[i] = True
    return output, mask


class SailJEPAObservationBuilder:
    """Sample current maps and causal telemetry for observed vessel states."""

    def __init__(
        self, world, history_steps=DEFAULT_HISTORY_STEPS, map_cells=DEFAULT_MAP_CELLS,
        max_ais=DEFAULT_MAX_AIS,
    ):
        if history_steps < 2 or map_cells < 3 or map_cells % 2 == 0 or max_ais < 1:
            raise ValueError("Require history >=2, odd map width >=3 and a positive AIS capacity.")
        self.world = world
        self.history_steps = history_steps
        self.map_cells = map_cells
        self.max_ais = max_ais
        self.wind = getattr(world.weather, "field", None)
        self.waves = getattr(world.waves, "_field", None)
        self.current = getattr(world.currents, "_field", None)
        if self.wind is None and world.weather is not None and world.weather.loaded:
            self.wind = _Field(world.weather.dataset, "valid_time", ("u10", "v10"))
        if self.waves is None and world.waves is not None and world.waves.loaded:
            data = world.waves._require_dataset()
            direction = np.deg2rad(data.VMDR)
            data = data.assign(direction_east=np.sin(direction), direction_north=np.cos(direction))
            self.waves = _Field(data, "time", ("VHM0", "VTPK", "direction_east", "direction_north"))
        if self.current is None and world.currents is not None and world.currents.loaded:
            current = world.currents
            self.current = _Field(
                current._require_dataset(), "time", current._VARIABLES,
                persist_single_time=current.persist_single_snapshot,
            )
        offsets = np.arange(map_cells) - map_cells // 2
        self.east, self.north = (a.ravel() for a in np.meshgrid(offsets, -offsets))
        self._history = deque(maxlen=history_steps)
        self._packet = None

    def reset(self):
        self._history.clear()
        self._packet = None

    def packet(self):
        if self._packet is None:
            raise RuntimeError("Observe the boat before requesting a SAIL-JEPA packet.")
        return self._packet

    def depths(self, latitude, longitude):
        return np.maximum(-_elevation(self.world.bathymetry, latitude, longitude), 0.0)

    def _maps(self, latitude, longitude, when):
        lat, lon = offset_latitude_longitude(
            latitude, longitude, self.east * WEATHER_SPACING_M, self.north * WEATHER_SPACING_M,
        )
        weather = np.zeros((9, len(lat)), dtype=np.float32)
        for field, selected, scales, bit in (
            (self.wind, slice(0, 2), [15.0, 15.0], 1),
            (self.current, slice(2, 4), [0.5, 0.5], 2),
            (self.waves, slice(4, 8), [2.0, 10.0, 1.0, 1.0], 4),
        ):
            if field is None:
                continue
            values = _read_point_field(field, lat, lon, when)
            valid = np.isfinite(values).all(axis=1)
            weather[selected, valid] = (values[valid] / scales).T
            weather[8, valid] += bit / 7.0
        weather_available = bool(np.any(weather[8]))

        lat, lon = offset_latitude_longitude(
            latitude, longitude, self.east * TERRAIN_SPACING_M, self.north * TERRAIN_SPACING_M,
        )
        shape = (self.map_cells, self.map_cells)
        elevation = _elevation(self.world.bathymetry, lat, lon).reshape(shape)
        valid = np.isfinite(elevation)
        land = valid & (elevation >= 0.0)
        unsafe = ~valid | (elevation > -2.0)
        if self.world.enc is not None and self.world.enc.loaded:
            for idx, (la, lo) in enumerate(zip(lat, lon)):
                try:
                    chart = self.world.enc.sample(float(la), float(lo))
                except ValueError:
                    continue
                unsafe.flat[idx] |= bool(chart.is_land or chart.is_restricted)
        signed_depth = np.where(
            valid, -np.sign(elevation) * np.log1p(np.clip(abs(elevation), 0, 6000)) / np.log1p(6000), 0,
        )
        # Distances to sampled GEBCO land cell centres, bounded to 1 km.
        shore = distance_transform_edt(~land, sampling=TERRAIN_SPACING_M) if land.any() else np.full(shape, 1000.0)
        shore = np.clip(shore / 1000.0, 0.0, 1.0)
        bathymetry = np.stack((signed_depth, shore, unsafe)).astype(np.float32)
        return weather.reshape(9, *shape), bathymetry, weather_available, bool(valid.any())

    def context(self, latitude, longitude, when, own_ne, targets=(), ais_available=False):
        weather, bathymetry, weather_available, bathymetry_available = self._maps(latitude, longitude, when)
        ais, ais_mask = _ais_rows(targets, latitude, longitude, own_ne, self.max_ais)
        return dict(
            weather=weather, bathymetry=bathymetry, ais=ais, ais_mask=ais_mask,
            weather_available=np.asarray(weather_available), bathymetry_available=np.asarray(bathymetry_available),
            ais_available=np.asarray(ais_available or bool(targets)),
        )

    def observe(self, state, observation, previous_action: BoatAction | None = None):
        """Append a simulator observation and return a batch of size one."""
        when = normalise_time(observation.time)
        if self._history and when <= self._history[-1][0]:
            raise ValueError("Observation timestamps must advance. Reset at episode boundaries.")
        self._history.append((when, state, observation, previous_action))
        times = np.asarray([row[0] for row in self._history])
        times = (times - times[0]) / np.timedelta64(1, "s")
        previous_states = [row[1] for row in self._history]
        sensor_inputs = []
        wind_ne, current_ne, depth, rudder = [], [], [], []
        for _, boat, env, action in self._history:
            east, north = local_east_north_metres(boat.latitude, boat.longitude, state.latitude, state.longitude)
            sensor_inputs.append([
                north, east, getattr(boat, "heave_m", 0.0), np.deg2rad(boat.heel),
                np.deg2rad(getattr(boat, "pitch", 0.0)), np.deg2rad(boat.heading),
                boat.speed if boat.surge_speed is None else boat.surge_speed,
                boat.sway_speed, getattr(boat, "heave_speed", 0.0), getattr(boat, "roll_rate", 0.0),
                getattr(boat, "pitch_rate", 0.0), boat.yaw_rate, 0.0, np.deg2rad(boat.flap),
            ])
            wind_ne.append([env.wind.v, env.wind.u] if env.wind is not None else [np.nan, np.nan])
            current_ne.append([env.current.v, env.current.u] if env.current is not None else [0.0, 0.0])
            depth.append(env.seabed.depth if env.seabed is not None else np.nan)
            rudder.append(boat.rudder if action is None else action.rudder)
        telemetry, ground = _sensor_rows(
            np.asarray(sensor_inputs), np.asarray(wind_ne), np.asarray(current_ne),
            np.asarray(depth), times, np.asarray(rudder),
        )
        spatial = self.context(
            state.latitude, state.longitude, when, ground[-1], observation.ais_targets,
            ais_available=self.world.ais is not None and self.world.ais.loaded,
        )
        spatial["telemetry"] = _center_history(telemetry, (0.0, 0.0), self.history_steps)
        self._packet = ObservationBatch(**{key: torch.as_tensor(value).unsqueeze(0) for key, value in spatial.items()})
        return self._packet


@dataclass
class _Episode:
    route: str
    origin: tuple
    points: np.ndarray
    states: np.ndarray
    actions: np.ndarray
    times: np.ndarray
    leg: np.ndarray
    wind: np.ndarray
    current: np.ndarray
    builder: SailJEPAObservationBuilder
    start: np.datetime64
    source: Path
    sensors: np.ndarray
    ground_ne: np.ndarray
    ais: object = None

    def observation(self, index, history, base_index):
        east, north = self.states[index, [1, 0]]
        lat, lon = offset_latitude_longitude(*self.origin, east, north)
        when = self.start + np.timedelta64(int(self.times[index]), "s")
        if self.ais is None:
            targets = ()
        else:
            query = float(self.times[index]) if self.ais.time_mode == "elapsed_seconds" else when
            targets = self.ais.targets(query)
        packet = self.builder.context(
            float(lat), float(lon), when, self.ground_ne[index], targets, ais_available=self.ais is not None,
        )
        # Local longitude scaling matches the live eye-centred encoder.
        start = max(0, index - history + 1)
        telemetry = _center_history(self.sensors[start:index + 1], self.states[base_index, :2], history)
        base_lat, _ = offset_latitude_longitude(*self.origin, 0, self.states[base_index, 0])
        telemetry[:, 1] *= np.cos(np.radians(base_lat)) / np.cos(np.radians(self.origin[0]))
        packet["telemetry"] = telemetry
        return packet


def _stack_packets(packets):
    return {name: np.stack([packet[name] for packet in packets]) for name in packets[0]}


class SailJEPADataset(Dataset):
    """Sparse fixed windows in archived nominal NMPC simulator episodes."""

    def __init__(
        self, split, *, samples_per_route=512, history_steps=DEFAULT_HISTORY_STEPS, low_steps=6,
        seed=42, source_root=SOURCE_ROOT, ais_replays=None, map_cells=DEFAULT_MAP_CELLS,
        max_ais=DEFAULT_MAX_AIS,
    ):
        if split not in ROUTE_SPLIT:
            raise ValueError(f"Unknown route split {split!r}.")
        if not 1 <= low_steps <= 6 or samples_per_route < 1:
            raise ValueError("Require 1–6 low steps and a positive per-route sample count.")
        self.history_steps = history_steps
        self.low_steps = low_steps
        self.samples_per_route = samples_per_route
        self.episodes, self.windows, self.worlds = [], [], {}
        self.provenance = []
        self.split = split
        self._cache = None
        rng = np.random.default_rng(seed)
        try:
            for route in ROUTE_SPLIT[split]:
                source = Path(source_root) / (route + "_nmpc_nominal.json.gz")
                with gzip.open(source, "rt") as stream:
                    data = json.load(stream)
                summary, trace = data["summary"], data["trace"]
                if summary["terminal"] != "completed":
                    raise ValueError(f"Incomplete source route {source}.")
                start = normalise_time(summary["start_utc"])
                end = normalise_time(summary["end_utc"])
                archive = summary["archive"]
                key = (archive, start)
                if key not in self.worlds:
                    # The complete archive is opened once per split. This also covers
                    # the longest training episode and all target contexts.
                    archive_end = np.datetime64("2026-12-06T21:00:00")
                    self.worlds[key] = marine_replay_world(
                        archive, start_time=start, end_time=max(end, archive_end),
                    )
                builder = SailJEPAObservationBuilder(self.worlds[key], history_steps, map_cells, max_ais)
                episode = self._load_episode(
                    route, source, data, builder, (ais_replays or {}).get(route),
                )
                del data, trace
                self.episodes.append(episode)
                # Consume the current control interval for the first low target.
                # Use as much as six hours for tactical targets, inside the same episode.
                minimum = 600 // STEP_SECONDS
                maximum = 21600 // STEP_SECONDS
                first = history_steps - 1
                last = len(episode.times) - 1 - max(low_steps, minimum)
                if last < first:
                    raise ValueError(f"Episode is too short for a tactical target: {source}.")
                selected = np.rint(np.linspace(first, last, min(samples_per_route, last - first + 1))).astype(int)
                quantiles = (np.arange(len(selected)) + rng.random(len(selected))) / len(selected)
                deploy_horizons = np.rint(minimum * (maximum / minimum) ** rng.permutation(quantiles)).astype(int)
                for index, proposed in zip(selected, deploy_horizons):
                    available = min(maximum, len(episode.times) - 1 - index)
                    horizon = min(proposed, available)
                    self.windows.append((len(self.episodes) - 1, index, horizon))
                self.provenance.append({
                    "route": str(summary["route"]), "trace": str(source), "archive": archive,
                    "source_start_utc": str(start), "source_end_utc": str(end),
                    "windows": len(selected), "ais_feed": episode.ais is not None,
                    "trace_sha256": _sha256(source),
                })
        except Exception:
            self.close()
            raise

    @staticmethod
    def _load_episode(route, source, data, builder, ais):
        trace = data["trace"]
        origin = tuple(data["origin"])
        states = np.asarray([r["state"] for r in trace], dtype=np.float64)
        actions = np.asarray([r["command_deg"] for r in trace], dtype=np.float64)
        times = np.asarray([r["time_s"] for r in trace], dtype=np.float64)
        if not np.allclose(np.diff(times), STEP_SECONDS, rtol=0.0, atol=1e-8):
            raise ValueError(f"Nonuniform Fossen trace cadence in {source}.")
        leg = np.asarray([r["leg"] for r in trace], dtype=int)
        wind = np.asarray([[r["wind"]["v"], r["wind"]["u"]] for r in trace])
        current = np.asarray([[r["current"]["v"], r["current"]["u"]] for r in trace])
        latitude, longitude = offset_latitude_longitude(*origin, states[:, 1], states[:, 0])
        depth = builder.depths(latitude, longitude)
        rudder = np.r_[0.0, actions[:-1, 0]]
        sensors, ground = _sensor_rows(states, wind, current, depth, times, rudder)
        if ais is not None and not ais.loaded:
            ais.load()
        return _Episode(
            route, origin, np.asarray(data["points"]), states, actions, times, leg, wind, current,
            builder, normalise_time(data["summary"]["start_utc"]), source, sensors, ground, ais,
        )

    def __len__(self):
        return len(self.windows)

    def __getitem__(self, item):
        if self._cache is not None:
            return self._cache[item]
        episode_index, index, high_step = self.windows[item]
        episode = self.episodes[episode_index]
        state = episode.states[index]
        anchor = state[:2]
        low_indexes = list(range(index + 1, index + self.low_steps + 1))
        end = index + high_step
        high = episode.states[end]
        pos = (high[:2] - anchor) / TACTICAL_POSITION_SCALE_M
        lower = _stack_packets([
            episode.observation(step, self.history_steps, index) for step in low_indexes
        ])
        leg = episode.leg[index]
        return dict(
            context=episode.observation(index, self.history_steps, index),
            actions=(episode.actions[index:index + self.low_steps] / ACTION_SCALE_DEG).astype(np.float32),
            low_target=lower,
            physics_current=physics_features(state, anchor),
            physics_future=physics_features(episode.states[low_indexes], anchor),
            route_context=route_features(anchor, episode.points[leg], episode.points[leg + 1]),
            tactical_horizon_seconds=np.asarray(high_step * STEP_SECONDS, dtype=np.float32),
            tactical_target=episode.observation(end, self.history_steps, end),
            tactical_subgoal=np.asarray(
                [*pos, np.sin(high[5]), np.cos(high[5]), np.linalg.norm(episode.ground_ne[end])],
                dtype=np.float32,
            ),
        )

    def preload(self):
        """Materialize fixed windows before many training epochs."""
        if self._cache is None:
            self._cache = [self[i] for i in range(len(self))]
        return self

    def close(self):
        for world in self.worlds.values():
            world.close()
        self.worlds.clear()


def _sha256(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def collate_sail_jepa(items):
    if not items:
        raise ValueError("An empty batch cannot form SAIL-JEPA targets.")
    packets = {"context", "low_target", "tactical_target"}
    values = {}
    for name in items[0]:
        if name in packets:
            stacked = _stack_packets([item[name] for item in items])
            values[name] = ObservationBatch(**{key: torch.as_tensor(value) for key, value in stacked.items()})
        else:
            values[name] = torch.as_tensor(np.stack([item[name] for item in items]))
    return SailJEPABatch(**values)
