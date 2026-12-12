"""Six-DOF Fossen surface-craft plant for the V2 wingsail.

The body axes are forward, starboard, and down. The navigation frame is
North-East-Down and the body origin is the nominal centre of gravity. The
relative-motion equation follows https://www.fossen.biz/html/marineCraftModel.html
for a locally uniform current, with diagonal inertia and damping. The planar
coefficients come from V2. The retained hull geometry supplies the linear
heave/roll hydrostatics. Pitch stiffness uses an equivalent elliptical
waterplane. The new inertias and damping are provisional engineering values.

The wave excitation is a small-slope Airy/Froude-Krylov approximation with
one representative component from the archived sea-state bulk parameters.
Its phase is simulated, since the archive does not provide individual wave
phases. It does not model diffraction, radiation memory, breaking waves,
slamming, flooding or capsize. The rudder is assumed to remain immersed.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import atan, atan2, ceil, cos, degrees, exp, hypot, isfinite, pi, radians, sin, sqrt, tanh

import numpy as np

from config import SAILDRONE, SAILDRONE_GEOMETRY_AND_HYDROSTATICS as HULL

from ._geo import METRES_PER_DEGREE_LATITUDE
from .boat import BoatAction, BoatState
from .fossen import Fossen3DOFParameters
from .kan_residual import SplineKANResidual, residual_features
from .world import WorldObservation


GRAVITY = 9.80665
TAU = 2.0 * pi
MEAN_WATER_PHASE = pi / 2.0


@dataclass(frozen=True)
class BoatState6DOF(BoatState):
    """State at the CG, retaining the planar navigation and actuator fields.

    ``heave_m`` is displacement down from calm-water equilibrium. ``heel``
    is degrees starboard-down and ``pitch`` is degrees bow-up. ``heave_speed``
    is the body-down water-relative velocity in m/s. All angular rates are
    body rates in rad/s. ``speed`` stays horizontal ground speed for V2.
    """

    heave_m: float = 0.0
    pitch: float = 0.0
    heave_speed: float = 0.0
    roll_rate: float = 0.0
    pitch_rate: float = 0.0
    wave_phase_rad: float = MEAN_WATER_PHASE


@dataclass(frozen=True)
class Fossen6DOFParameters(Fossen3DOFParameters):
    """CG-based inertia and waterplane restoring parameters in SI units.

    The roll and pitch radii of gyration use half the total draft and 33% of
    the waterline length. Heave added mass is initially one displacement and
    roll/pitch added inertia is 40% of rigid inertia. Linear vertical-plane
    damping is set from the hydrostatic natural frequencies and the damping
    ratios below. These approximations require free-decay and wave-response
    measurements to identify the vessel's actual coefficients.
    """

    waterplane_area: float = HULL["waterplane_area_m2"]
    transverse_waterplane_inertia: float = HULL["waterplane_transverse_inertia_m4"]
    longitudinal_waterplane_inertia: float = HULL["waterplane_area_m2"] * HULL["length_waterline_m"] ** 2 / 16.0
    displacement_volume: float = HULL["displacement_volume_m3"]
    transverse_metacentric_height: float = HULL["GM_nominal_m"]
    cg_depth: float = HULL["CG_depth_below_wl_nominal_m"]
    cb_depth: float = HULL["centre_buoyancy_depth_below_wl_m"]

    roll_inertia: float = SAILDRONE["mass_kg"] * (0.5 * HULL["draft_total_m"]) ** 2
    pitch_inertia: float = SAILDRONE["mass_kg"] * (0.33 * HULL["length_waterline_m"]) ** 2
    added_mass_heave: float = SAILDRONE["mass_kg"]
    added_roll_inertia: float = 0.4 * SAILDRONE["mass_kg"] * (0.5 * HULL["draft_total_m"]) ** 2
    added_pitch_inertia: float = 0.4 * SAILDRONE["mass_kg"] * (0.33 * HULL["length_waterline_m"]) ** 2
    heave_damping_ratio: float = 0.40
    roll_damping_ratio: float = 0.23
    pitch_damping_ratio: float = 0.32

    # Approximate the top of the rudder at the nominal hull depth and the
    # pressure centre at mid-span. The inherited sail lever acts above CG.
    rudder_centre_depth: float = HULL["centre_buoyancy_depth_below_wl_m"] + 0.5 * HULL["rudder_span_m"]
    wave_excitation: bool = True

    def __post_init__(self) -> None:
        super().__post_init__()
        positive = (
            self.waterplane_area, self.transverse_waterplane_inertia, self.longitudinal_waterplane_inertia,
            self.displacement_volume, self.transverse_metacentric_height, self.roll_inertia,
            self.pitch_inertia, self.heave_damping_ratio, self.roll_damping_ratio, self.pitch_damping_ratio,
            self.pitch_stiffness,
        )
        nonnegative = (
            self.added_mass_surge, self.added_mass_sway, self.added_mass_heave,
            self.added_roll_inertia, self.added_pitch_inertia, self.added_yaw_inertia,
        )
        if any(not isfinite(value) or value <= 0.0 for value in positive):
            raise ValueError("The six-DOF restoring, rigid inertia and damping values must be finite and positive.")
        if any(not isfinite(value) or value < 0.0 for value in nonnegative):
            raise ValueError("The six-DOF added-mass magnitudes must be finite and nonnegative.")

    @property
    def heave_stiffness(self) -> float:
        return self.water_density * GRAVITY * self.waterplane_area

    @property
    def roll_stiffness(self) -> float:
        return self.water_density * GRAVITY * self.displacement_volume * self.transverse_metacentric_height

    @property
    def pitch_stiffness(self) -> float:
        inertia = self.longitudinal_waterplane_inertia + self.displacement_volume * (self.cg_depth - self.cb_depth)
        return self.water_density * GRAVITY * inertia

    @property
    def effective_inertia(self) -> tuple[float, float, float, float, float, float]:
        return (
            self.mass + self.added_mass_surge, self.mass + self.added_mass_sway, self.mass + self.added_mass_heave,
            self.roll_inertia + self.added_roll_inertia, self.pitch_inertia + self.added_pitch_inertia,
            self.yaw_inertia + self.added_yaw_inertia,
        )

    @property
    def mass_matrix(self) -> np.ndarray:
        return np.diag(self.effective_inertia)


Vector3 = tuple[float, float, float]
Rotation = tuple[Vector3, Vector3, Vector3]


def _dot(a: Vector3, b: Vector3) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def _cross(a: Vector3, b: Vector3) -> Vector3:
    x, y, z = a
    u, v, w = b
    return y * w - z * v, z * u - x * w, x * v - y * u


def _body_to_ned(roll: float, pitch: float, yaw: float) -> Rotation:
    sr, cr = sin(roll), cos(roll)
    sp, cp = sin(pitch), cos(pitch)
    sy, cy = sin(yaw), cos(yaw)
    return (
        (cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr),
        (sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr),
        (-sp, cp * sr, cp * cr),
    )


def _to_ned(rotation: Rotation, body: Vector3) -> Vector3:
    return _dot(rotation[0], body), _dot(rotation[1], body), _dot(rotation[2], body)


def _to_body(rotation: Rotation, ned: Vector3) -> Vector3:
    n, e, d = ned
    north, east, down = rotation
    return (
        n * north[0] + e * east[0] + d * down[0],
        n * north[1] + e * east[1] + d * down[1],
        n * north[2] + e * east[2] + d * down[2],
    )


def _bound(value: float, low: float, high: float) -> float:
    return min(high, max(low, value))


@dataclass(frozen=True)
class _AiryWave:
    amplitude: float = 0.0
    omega: float = 0.0
    wavenumber: float = 0.0
    north: float = 0.0
    east: float = 0.0
    pressure_at_cb: float = 0.0

    @classmethod
    def from_observation(cls, env: WorldObservation, p: Fossen6DOFParameters) -> _AiryWave:
        wave = env.wave
        if not p.wave_excitation or wave is None or wave.height == 0.0:
            return cls()
        if not all(isfinite(x) for x in (wave.height, wave.peak_period, wave.direction)):
            raise ValueError("Six-DOF wave excitation requires finite sea-state data.")
        if wave.height < 0.0 or wave.peak_period <= 0.0:
            raise ValueError("Six-DOF wave excitation requires positive wave height and peak period.")

        omega = TAU / wave.peak_period
        k = omega**2 / GRAVITY
        attenuation = exp(-k * p.cb_depth)
        depth = env.seabed.depth if env.seabed is not None else 0.0
        if isfinite(depth) and depth > p.cb_depth and k * depth < 10.0:
            # Finite-depth Airy dispersion. The deep-water value is a lower
            # bound. This numerical solve runs once per held forcing sample.
            low, high = k, 2.0 * max(k, omega / sqrt(GRAVITY * depth))
            for _ in range(30):
                mid = 0.5 * (low + high)
                if mid * tanh(mid * depth) < k:
                    low = mid
                else:
                    high = mid
            k = 0.5 * (low + high)
            attenuation = exp(-k * p.cb_depth) * (1.0 + exp(-2.0 * k * (depth - p.cb_depth))) / (
                1.0 + exp(-2.0 * k * depth)
            )

        coming_from = radians(wave.direction)
        amplitude = wave.height / (2.0 * sqrt(2.0))
        return cls(amplitude, omega, k, -cos(coming_from), -sin(coming_from), attenuation)


class Fossen6DOFSaildroneDynamics:
    """Integrate all three translations and rotations with two actuators."""

    def __init__(self, parameters: Fossen6DOFParameters | None = None, *,
                 residual: SplineKANResidual | None = None) -> None:
        self.parameters = parameters or Fossen6DOFParameters()
        self.residual = residual
        p = self.parameters
        self._mass = p.effective_inertia
        _, _, m_heave, i_roll, i_pitch, _ = self._mass
        self._heave_damping = 2.0 * p.heave_damping_ratio * sqrt(p.heave_stiffness * m_heave)
        self._roll_damping = 2.0 * p.roll_damping_ratio * sqrt(p.roll_stiffness * i_roll)
        self._pitch_damping = 2.0 * p.pitch_damping_ratio * sqrt(p.pitch_stiffness * i_pitch)
        self._wing_arm = (p.wing_sail_longitudinal_position, 0.0, -p.centre_of_effort_height)
        self._rudder_arm = (p.rudder_longitudinal_position, 0.0, p.rudder_centre_depth - p.cg_depth)
        self._wave_moment_roll = p.water_density * GRAVITY * p.transverse_waterplane_inertia
        self._wave_moment_pitch = p.water_density * GRAVITY * p.longitudinal_waterplane_inertia
        self._wave_pressure = p.water_density * GRAVITY * p.displacement_volume
        self._stiffness = (p.heave_stiffness, p.roll_stiffness, p.pitch_stiffness)

    def step(self, state: BoatState, action: BoatAction, environment: WorldObservation, dt: float) -> BoatState6DOF:
        """Advance by one action interval, holding the sampled forcing fixed."""

        return self._integrate(state, action, environment, dt, None)

    def step_trace(self, state: BoatState, action: BoatAction, environment: WorldObservation,
                   dt: float) -> tuple[BoatState6DOF, ...]:
        """Return each post-integration substep for swept-clearance checking."""

        trace: list[BoatState6DOF] = []
        self._integrate(state, action, environment, dt, trace)
        return tuple(trace)

    def _integrate(self, state: BoatState, action: BoatAction, environment: WorldObservation, dt: float,
                   trace: list[BoatState6DOF] | None) -> BoatState6DOF:
        if not isfinite(dt) or dt <= 0.0:
            raise ValueError("dt must be finite and positive.")
        if environment.wind is None:
            raise ValueError("Fossen6DOFSaildroneDynamics requires a wind observation.")

        p = self.parameters
        rudder = _bound(action.rudder, p.rudder_min, p.rudder_max)
        rudder_rad = radians(rudder)
        flap = state.flap
        target_flap = _bound(action.flap, p.flap_min, p.flap_max)
        latitude, longitude = state.latitude, state.longitude
        roll, yaw = radians(state.heel), radians(state.heading)
        surge = state.speed if state.surge_speed is None else state.surge_speed
        sway = 0.0 if state.surge_speed is None else state.sway_speed
        if isinstance(state, BoatState6DOF):
            heave, pitch = state.heave_m, radians(state.pitch)
            wave_phase = state.wave_phase_rad
            velocity = (surge, sway, state.heave_speed)
            angular = (state.roll_rate, state.pitch_rate, state.yaw_rate)
        else:
            heave = pitch = 0.0
            wave_phase = MEAN_WATER_PHASE
            velocity = (surge, sway, 0.0)
            angular = (0.0, 0.0, state.yaw_rate)

        current_north = environment.current.v if environment.current is not None else 0.0
        current_east = environment.current.u if environment.current is not None else 0.0
        wind_ned = (environment.wind.v - current_north, environment.wind.u - current_east, 0.0)
        wave = _AiryWave.from_observation(environment, p)
        wave_drag = 1.0 + (p.wave_damping_per_metre * environment.wave.height if environment.wave is not None else 0.0)
        substeps = max(1, ceil(dt / p.max_integration_step - 1e-12))
        substep = dt / substeps
        flap_step = p.flap_rate * substep

        rotation = _body_to_ned(roll, pitch, yaw)
        for _ in range(substeps):
            sr, cr = sin(roll), cos(roll)
            sp, cp = sin(pitch), cos(pitch)
            if abs(cp) < 1e-6:
                raise ValueError("Six-DOF pitch reached the Euler-angle singularity.")
            wind_body = _to_body(rotation, wind_ned)
            wing = self._wing_force(wind_body, velocity, angular, flap)
            steering = self._rudder_force(velocity, angular, rudder_rad)
            restoring_force, restoring_moment = self._surface_load(rotation, sr, cr, sp, cp, heave, wave, wave_phase)
            wing_moment = _cross(self._wing_arm, wing)
            steering_moment = _cross(self._rudder_arm, steering)
            residual_loads = None
            if self.residual is not None:
                features = residual_features(velocity, angular, heave, roll, pitch, yaw,
                                             rudder_rad, radians(flap), wind_body, environment.wave)
                residual_loads = tuple(map(float, self.residual.predict(features)))
            velocity, angular = self._advance_velocity(
                velocity, angular, wing, steering, restoring_force, wing_moment, steering_moment, restoring_moment,
                wave_drag, substep, residual_loads,
            )

            # Semi-implicit step using the new body rates in the Euler map.
            body_roll, body_pitch, body_yaw = angular
            yaw_speed = (sr * body_pitch + cr * body_yaw) / cp
            roll += substep * (body_roll + sp * yaw_speed)
            pitch += substep * (cr * body_pitch - sr * body_yaw)
            yaw += substep * yaw_speed

            rotation = _body_to_ned(roll, pitch, yaw)
            north, east, down = _to_ned(rotation, velocity)
            ground_north, ground_east = north + current_north, east + current_east
            longitude += ground_east * substep / (METRES_PER_DEGREE_LATITUDE * cos(radians(latitude)))
            if not -180.0 <= longitude < 180.0:
                longitude = (longitude + 180.0) % 360.0 - 180.0
            latitude += ground_north * substep / METRES_PER_DEGREE_LATITUDE
            heave += substep * down
            wave_phase = (wave_phase + substep * (wave.wavenumber * (north * wave.north + east * wave.east) - wave.omega)) % TAU
            flap += _bound(target_flap - flap, -flap_step, flap_step)
            if trace is not None:
                trace.append(self._state(latitude, longitude, roll, pitch, yaw, rudder, flap, heave,
                                         ground_north, ground_east, velocity, angular, wave_phase))

        if trace is not None:
            return trace[-1]
        return self._state(latitude, longitude, roll, pitch, yaw, rudder, flap, heave,
                           ground_north, ground_east, velocity, angular, wave_phase)

    @staticmethod
    def _state(latitude: float, longitude: float, roll: float, pitch: float, yaw: float, rudder: float,
               flap: float, heave: float, ground_north: float, ground_east: float, velocity: Vector3,
               angular: Vector3, wave_phase: float) -> BoatState6DOF:
        return BoatState6DOF(
            latitude=latitude, longitude=longitude, heading=degrees(yaw) % 360.0,
            speed=hypot(ground_north, ground_east), rudder=rudder, flap=flap, heel=degrees(roll),
            surge_speed=velocity[0], sway_speed=velocity[1], yaw_rate=angular[2], heave_m=heave,
            pitch=degrees(pitch), heave_speed=velocity[2], roll_rate=angular[0], pitch_rate=angular[1],
            wave_phase_rad=wave_phase,
        )

    def _wing_force(self, air_ned_in_body: Vector3, velocity: Vector3, angular: Vector3, flap: float) -> Vector3:
        p = self.parameters
        rotation_u, rotation_v, _ = _cross(angular, self._wing_arm)
        air_u = air_ned_in_body[0] - velocity[0] - rotation_u
        air_v = air_ned_in_body[1] - velocity[1] - rotation_v
        airspeed = hypot(air_u, air_v)
        lift = _bound(p.lift_slope_per_radian * p.flap_effectiveness * radians(flap),
                      -p.max_lift_coefficient, p.max_lift_coefficient)
        drag = p.profile_drag_coefficient + p.induced_drag_factor * lift**2
        scale = 0.5 * p.air_density * p.wing_sail_area * airspeed
        return scale * (drag * air_u + lift * air_v), scale * (drag * air_v - lift * air_u), 0.0

    def _rudder_force(self, velocity: Vector3, angular: Vector3, rudder: float) -> Vector3:
        p = self.parameters
        rotation_u, rotation_v, _ = _cross(angular, self._rudder_arm)
        surge = velocity[0] + rotation_u
        sway = velocity[1] + rotation_v
        speed_squared = surge * surge + sway * sway
        if speed_squared < 0.05**2:
            return 0.0, 0.0, 0.0
        # Fold the foil incidence for reverse flow. Drag must oppose the
        # local water-relative velocity; lift must be perpendicular to it.
        # A fixed negative body-x drag injects energy when surge is negative.
        flow_sign = 1.0 if surge >= 0.0 else -1.0
        inflow = atan2(flow_sign * sway, max(abs(surge), 0.05))
        lift = _bound(p.rudder_lift_slope * (rudder - inflow),
                      -p.rudder_max_lift_coefficient, p.rudder_max_lift_coefficient)
        drag = p.rudder_profile_drag_coefficient + p.rudder_induced_drag_factor * lift**2
        pressure = 0.5 * p.water_density * p.rudder_area * speed_squared
        speed = sqrt(speed_squared)
        c, s = surge / speed, sway / speed
        return pressure * (-drag * c - lift * s), pressure * (-drag * s + lift * c), 0.0

    def _surface_load(self, rotation: Rotation, sr: float, cr: float, sp: float, cp: float, heave: float,
                      wave: _AiryWave, phase: float) -> tuple[Vector3, Vector3]:
        heave_k, roll_k, pitch_k = self._stiffness
        surface = -wave.amplitude * cos(phase)
        slope = wave.amplitude * wave.wavenumber * sin(phase)
        north_slope, east_slope = wave.north * slope, wave.east * slope
        forward_slope, starboard_slope, _ = _to_body(rotation, (north_slope, east_slope, 0.0))
        wave_pressure = self._wave_pressure * wave.pressure_at_cb
        force = _to_body(rotation, (wave_pressure * north_slope, wave_pressure * east_slope,
                                    -heave_k * (heave - surface)))
        # Match the linear hydrostatic roll and pitch stiffnesses near the
        # equilibrium. The wave slope excites only the waterplane component.
        roll_load = -roll_k * sr + self._wave_moment_roll * atan(starboard_slope)
        pitch_load = -pitch_k * sp - self._wave_moment_pitch * atan(forward_slope)
        # Generalised Euler moments transformed into body moments by T^T.
        tan_pitch = sp / cp
        moment = (roll_load, sr * tan_pitch * roll_load + cr * pitch_load,
                  cr * tan_pitch * roll_load - sr * pitch_load)
        return force, moment

    def _advance_velocity(self, velocity: Vector3, angular: Vector3, wing: Vector3, steering: Vector3,
                          surface: Vector3, wing_moment: Vector3, steering_moment: Vector3,
                          surface_moment: Vector3, wave_drag: float, dt: float,
                          residual_loads: tuple[float, ...] | None = None) -> tuple[Vector3, Vector3]:
        p = self.parameters
        u, v, w = velocity
        roll_rate, pitch_rate, yaw_rate = angular
        m_x, m_y, m_z, i_x, i_y, i_z = self._mass
        momentum = (m_x * u, m_y * v, m_z * w)
        angular_momentum = (i_x * roll_rate, i_y * pitch_rate, i_z * yaw_rate)
        # The two coadjoint terms are the CG/diagonal specialization of
        # C_RB(nu_r) nu_r + C_A(nu_r) nu_r. They do no instantaneous work.
        force_c = _cross(angular, momentum)
        moment_c = _cross(angular, angular_momentum)
        added_moment_c = _cross(velocity, momentum)
        damping = (
            wave_drag * self._surge_resistance(u),
            wave_drag * (p.linear_sway_damping + p.quadratic_sway_damping * abs(v)) * v,
            self._heave_damping * w,
        )
        angular_damping = (
            self._roll_damping * roll_rate,
            self._pitch_damping * pitch_rate,
            wave_drag * (p.linear_yaw_damping + p.quadratic_yaw_damping * abs(yaw_rate)) * yaw_rate,
        )
        force = tuple(wing[i] + steering[i] + surface[i] - force_c[i] - damping[i] for i in range(3))
        moment = tuple(wing_moment[i] + steering_moment[i] + surface_moment[i] - moment_c[i]
                       - added_moment_c[i] - angular_damping[i] for i in range(3))
        if residual_loads is not None and any(residual_loads):
            force = tuple(force[i] + residual_loads[i] for i in range(3))
            moment = tuple(moment[i] + residual_loads[i + 3] for i in range(3))
        next_velocity = tuple(velocity[i] + dt * force[i] / self._mass[i] for i in range(3))
        next_angular = tuple(angular[i] + dt * moment[i] / self._mass[i + 3] for i in range(3))
        return next_velocity, next_angular

    def _surge_resistance(self, surge: float) -> float:
        p = self.parameters
        speed = abs(surge)
        table = p.surge_resistance_table
        if not table:
            return (p.linear_surge_damping + p.quadratic_surge_damping * speed) * surge
        first_speed, first_resistance = table[0]
        if speed <= first_speed:
            return first_resistance * surge / first_speed
        low_speed, low_resistance = first_speed, first_resistance
        for high_speed, high_resistance in table[1:]:
            if speed <= high_speed:
                fraction = (speed - low_speed) / (high_speed - low_speed)
                resistance = low_resistance + fraction * (high_resistance - low_resistance)
                return resistance if surge > 0.0 else -resistance
            low_speed, low_resistance = high_speed, high_resistance
        resistance = low_resistance * (speed / low_speed) ** 2
        return resistance if surge > 0.0 else -resistance
