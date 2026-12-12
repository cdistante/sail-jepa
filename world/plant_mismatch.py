"""Separate executed plant/forcing and delayed onboard observations for robustness trials."""

from __future__ import annotations

from dataclasses import dataclass, replace
import hashlib
import math

import numpy as np

from .fossen_6dof import Fossen6DOFSaildroneDynamics
from .sail_jepa_data import SailJEPAObservationBuilder, _ground_velocity
from .weather import Wind


@dataclass(frozen=True)
class PlantMismatch:
    quadratic_surge_multiplier: float = 1.0
    quadratic_sway_multiplier: float = 1.0
    roll_kp_multiplier: float = 1.0
    gm_multiplier: float = 1.0
    lift_coefficient_multiplier: float = 1.0
    flap_offset_deg: float = 0.0
    awa_bias_deg: float = 0.0
    stw_noise_limit_mps: float = 0.0
    sensor_delay_s: float = 0.0
    wind_intensity_multiplier: float = 1.0
    wind_direction_offset_deg: float = 0.0

    @property
    def sensors_enabled(self):
        return bool(self.awa_bias_deg or self.stw_noise_limit_mps or self.sensor_delay_s)


SCENARIOS = {
    "nominal": PlantMismatch(),
    "hydrodynamics": PlantMismatch(quadratic_surge_multiplier=1.20, quadratic_sway_multiplier=1.15),
    "stability_minus": PlantMismatch(roll_kp_multiplier=0.85, gm_multiplier=0.85),
    "stability_plus": PlantMismatch(roll_kp_multiplier=1.15, gm_multiplier=1.15),
    "aero_minus": PlantMismatch(lift_coefficient_multiplier=0.85, flap_offset_deg=-3.0),
    "aero_plus": PlantMismatch(lift_coefficient_multiplier=0.85, flap_offset_deg=3.0),
    "sensor_minus": PlantMismatch(awa_bias_deg=-5.0, stw_noise_limit_mps=0.15, sensor_delay_s=0.8),
    "sensor_plus": PlantMismatch(awa_bias_deg=5.0, stw_noise_limit_mps=0.15, sensor_delay_s=0.8),
    "weather_minus": PlantMismatch(wind_intensity_multiplier=0.8, wind_direction_offset_deg=-15.0),
    "weather_plus": PlantMismatch(wind_intensity_multiplier=1.2, wind_direction_offset_deg=15.0),
}


class _QuadraticSurgePlant(Fossen6DOFSaildroneDynamics):
    def __init__(self, parameters, extra_quadratic):
        super().__init__(parameters)
        self.extra_quadratic = extra_quadratic

    def _surge_resistance(self, surge):
        return super()._surge_resistance(surge) + self.extra_quadratic * surge * abs(surge)


class _FlapTrimPlant(Fossen6DOFSaildroneDynamics):
    def __init__(self, parameters, flap_offset_deg):
        super().__init__(parameters)
        self.flap_offset_deg = flap_offset_deg

    def _wing_force(self, air_ned_in_body, velocity, angular, flap):
        return super()._wing_force(air_ned_in_body, velocity, angular, flap + self.flap_offset_deg)


def build_truth_plant(baseline, variant):
    """Build the independent simulator while retaining every controller coefficient."""
    p = replace(
        baseline,
        quadratic_sway_damping=baseline.quadratic_sway_damping * variant.quadratic_sway_multiplier,
        transverse_metacentric_height=baseline.transverse_metacentric_height * variant.gm_multiplier,
        # Kp = 2 zeta sqrt(stiffness × inertia), with stiffness proportional to GM.
        roll_damping_ratio=baseline.roll_damping_ratio * variant.roll_kp_multiplier / math.sqrt(variant.gm_multiplier),
        lift_slope_per_radian=baseline.lift_slope_per_radian * variant.lift_coefficient_multiplier,
        max_lift_coefficient=baseline.max_lift_coefficient * variant.lift_coefficient_multiplier,
    )
    if variant.quadratic_surge_multiplier != 1.0:
        if p.surge_resistance_table:
            # The active table bypasses the explicit quadratic coefficient. Add
            # only the requested quadratic increment, preserving the calibrated table.
            coefficient = baseline.quadratic_surge_damping * (variant.quadratic_surge_multiplier - 1.0)
            if variant.flap_offset_deg:
                # Combinations are not part of the prescribed run matrix.
                raise ValueError("This runner expects separate hydrodynamic and aerodynamic variants")
            return _QuadraticSurgePlant(p, coefficient)
        p = replace(p, quadratic_surge_damping=p.quadratic_surge_damping * variant.quadratic_surge_multiplier)
    if variant.flap_offset_deg:
        return _FlapTrimPlant(p, variant.flap_offset_deg)
    return Fossen6DOFSaildroneDynamics(p)


def plant_forcing(forecast, variant):
    """Apply the specified intensity and wind-from bearing changes to plant wind."""
    factor = variant.wind_intensity_multiplier
    offset = variant.wind_direction_offset_deg
    if factor == 1.0 and offset == 0.0:
        return forecast
    wind = forecast.wind
    direction = (wind.direction + offset) % 360.0
    speed = wind.speed * factor
    angle = math.radians(direction)
    return replace(forecast, wind=Wind(
        u=-speed * math.sin(angle), v=-speed * math.cos(angle), speed=speed, direction=direction,
    ))


def _wrapped_degrees(angle):
    return (angle + 180.0) % 360.0 - 180.0


def _motion(state, observation):
    vector = np.array([
        0, 0, 0, math.radians(state.heel), math.radians(state.pitch), math.radians(state.heading),
        state.surge_speed, state.sway_speed, state.heave_speed,
    ], dtype=float)
    current_ne = np.array([observation.current.v, observation.current.u]) if observation.current else np.zeros(2)
    return _ground_velocity(vector, current_ne)


def _apparent(state, truth):
    if truth.wind is None:
        raise ValueError("A wind observation is required for the apparent-wind sensor")
    apparent_ne = np.array([truth.wind.v, truth.wind.u]) - _motion(state, truth)
    speed = float(np.linalg.norm(apparent_ne))
    direction = math.degrees(math.atan2(-apparent_ne[1], -apparent_ne[0]))
    return speed, _wrapped_degrees(direction - state.heading)


def _bounded_noise(key, cycle, limit):
    digest = hashlib.blake2b(key, digest_size=8)
    digest.update(int(cycle).to_bytes(8, "little"))
    unit = int.from_bytes(digest.digest(), "little") / 2**64
    return limit * (2 * unit - 1)


@dataclass(frozen=True)
class DelayedSample:
    state: object
    forcing: object
    time_s: float


class OnboardMismatch:
    """Matched counter-based STW noise and exact delayed substep sampling."""

    def __init__(self, variant, seed, route):
        self.variant = variant
        self.noise_key = f"SAIL-JEPA STW v1|{seed}|{route}".encode("utf-8")
        self.delayed = None

    def record_substeps(self, substeps, forcing, interval_start, interval_seconds):
        delay = self.variant.sensor_delay_s
        if not delay:
            return
        dt = interval_seconds / len(substeps)
        delay_steps = round(delay / dt)
        if not 0 <= delay_steps < len(substeps) or not math.isclose(delay_steps * dt, delay, abs_tol=1e-10):
            raise ValueError("Sensor delay must be an exact interior Fossen substep")
        self.delayed = DelayedSample(substeps[-1 - delay_steps], forcing, interval_start + interval_seconds - delay)

    def sense(self, state, forecast, truth, elapsed, cycle):
        """Return common navigation state and point weather for the learner."""
        p = self.variant
        if not p.sensors_enabled:
            # Under wind mismatch, the learner has local apparent-wind telemetry
            # from the real onboard measurement, plus its unchanged GRIB maps.
            if truth is forecast:
                return state, forecast, None
            aws, awa = _apparent(state, truth)
            return state, replace(forecast, wind=truth.wind), dict(apparent_wind_speed_mps=aws, apparent_wind_angle_deg=awa)

        source = self.delayed if self.delayed is not None else DelayedSample(state, truth, elapsed)
        horizontal = np.array([source.state.surge_speed, source.state.sway_speed])
        true_stw = float(np.linalg.norm(horizontal))
        draw = _bounded_noise(self.noise_key, cycle, p.stw_noise_limit_mps)
        measured_stw = max(0.0, true_stw + draw)
        # STW is scalar. Retain the current estimated body direction and
        # rescale only its horizontal magnitude. Delay does not corrupt GPS/IMU.
        motion = np.array([state.surge_speed, state.sway_speed])
        magnitude = float(np.linalg.norm(motion))
        direction = motion / magnitude if magnitude > 1e-10 else np.array([1.0, 0.0])
        measured = measured_stw * direction
        observed = replace(state, surge_speed=float(measured[0]), sway_speed=float(measured[1]))
        aws, true_awa = _apparent(source.state, source.forcing)
        awa = _wrapped_degrees(true_awa + p.awa_bias_deg)
        # The existing sensor encoder derives AWA from a point wind vector and
        # measured body motion. Encode exactly the acquired relative wind.
        angle = math.radians(state.heading + awa)
        wind_ne = _motion(observed, forecast) - aws * np.array([math.cos(angle), math.sin(angle)])
        north, east = map(float, wind_ne)
        wind = Wind(u=east, v=north, speed=math.hypot(north, east),
                    direction=math.degrees(math.atan2(-east, -north)) % 360.0)
        return observed, replace(forecast, boat=observed, wind=wind), dict(
            source_time_s=source.time_s, delay_s=elapsed - source.time_s, true_delayed_stw_mps=true_stw,
            stw_noise_draw_mps=draw, measured_stw_mps=measured_stw,
            true_delayed_awa_deg=true_awa, apparent_wind_angle_deg=awa, apparent_wind_speed_mps=aws,
        )


class OnboardObservationBuilder(SailJEPAObservationBuilder):
    """Keep the GPS speed channel independent of the perturbed water log."""

    def observe(self, state, observation, previous_action=None):
        packet = super().observe(state, observation, previous_action)
        speed = [item[1].speed for item in self._history]
        padding = [speed[0]] * (self.history_steps - len(speed))
        packet.telemetry[0, :, 21] = packet.telemetry.new_tensor(padding + speed)
        return packet
