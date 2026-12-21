"""Causal sensing and runtime adaptation for the optional SAIL-JEPA v2 controller.

The simulator-to-IMU adapter is the only code here that consumes 20 Hz plant
samples. A deployment supplies sensor packets directly to IMUBuffer.push.
Nothing in this module reads simulator phase or future meteorology.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import atan2, cos, degrees, expm1, isfinite, radians, sin
from typing import Callable

import numpy as np

from .fossen_6dof import _body_to_ned
from .persistent_coastal_guidance import PersistentCoastalGuidance
from .sailing_guidance import wrap


IMU_CHANNELS = ('roll_rad', 'pitch_rad', 'down_accel_mps2', 'p_radps', 'q_radps', 'r_radps')
IMU_STD = np.array([radians(.2), radians(.2), .05, radians(.1), radians(.1), radians(.1)])
_NS = 1_000_000_000
_PERIOD = _NS // 10
_SAMPLES = 150


def _ns(seconds):
    if not isfinite(seconds):
        raise ValueError('A finite timestamp is required')
    return round(seconds * _NS)


def _down_velocity(boat):
    # The down row is yaw independent. The nominal horizontal current has
    # zero NED vertical component. No latent wave-phase state is needed.
    axis = _body_to_ned(radians(boat.heel), radians(boat.pitch), 0.)[2]
    u = boat.speed if boat.surge_speed is None else boat.surge_speed
    return axis[0]*u + axis[1]*boat.sway_speed + axis[2]*boat.heave_speed


class IMUBuffer:
    """Keep 15 s of causal packets at 10 Hz, requiring an uninterrupted window.

    Timestamps are seconds in a common mission clock. Both the acquisition
    timestamp and packet availability are checked. When a packet is missing,
    the caller should fall back instead of padding or looking ahead.
    """

    def __init__(self, delay_s=.1, *, _keep_history=False):
        if not isfinite(delay_s) or delay_s < 0:
            raise ValueError('Nonnegative IMU latency required')
        self.delay_s = float(delay_s)
        self._rows = deque(maxlen=None if _keep_history else _SAMPLES+1)

    def push(self, sample_s, row6, *, received_s=None):
        stamp = _ns(sample_s)
        received = stamp + _ns(self.delay_s) if received_s is None else _ns(received_s)
        if received < stamp or (self._rows and stamp <= self._rows[-1][0]):
            raise ValueError('IMU samples must be chronological and delivered after acquisition')
        row = np.asarray(row6, dtype=np.float32)
        if row.shape != (6,) or not np.isfinite(row).all():
            raise ValueError('Expected six finite SI IMU channels')
        self._rows.append((stamp, received, row.copy()))

    def window(self, t):
        """Return a fresh [150,6] array, or None without a complete causal window."""
        now = _ns(t)
        lower = now - _SAMPLES * _PERIOD
        rows = []
        last = None
        for stamp, received, row in reversed(self._rows):
            if stamp < lower:
                break
            if stamp > now or received > now:
                continue
            if last is not None and last - stamp != _PERIOD:
                return None
            rows.append(row)
            last = stamp
            if len(rows) == _SAMPLES:
                return np.stack(rows[::-1])
        return None

    def reset(self):
        self._rows.clear()

    def extend_states(self, states, *, start_s, rng, noise=True):
        """Simulate 10 Hz measurements from 20 Hz CG states including the initial state.

        Down acceleration is gravity compensated, obtained with a strictly
        backward 0.1 s difference. The noise model is an engineering assumption,
        not an empirical calibration of any flight controller.
        """
        if len(states) < 3 or len(states) % 2 != 1:
            raise ValueError('Expected an initial state plus complete 0.1 s pairs of native substeps')
        n = len(states) // 2
        noise_rows = rng.standard_normal((n, 6))*IMU_STD if noise else np.zeros((n, 6))
        previous = _down_velocity(states[0])
        for i in range(1, n+1):
            boat = states[2*i]
            current = _down_velocity(boat)
            row = (radians(boat.heel), radians(boat.pitch), (current-previous)*10.,
                   boat.roll_rate, boat.pitch_rate, boat.yaw_rate)
            self.push(start_s + i/10., noise_rows[i-1]+row)
            previous = current


def simulate_imu(states, *, seed=42, start_s=0., noise=True):
    """Offline sensor simulation retaining prior windows for arbitrary as-of queries."""
    history = IMUBuffer(_keep_history=True)
    history.extend_states(states, start_s=start_s, rng=np.random.default_rng(seed), noise=noise)
    return history


# v1 physical probe units. Position increments use metres / 32. A zero bound
# means that this sensor suite does not supervise that channel online. In
# particular, simulator heave, sway and body-down speed are not measurements.
_BOUNDS = np.array([3/32, 3/32, 0., radians(3), radians(2), .10, .10, .30, 0., 0.,
                    radians(5), radians(4), radians(2)])
_OUTLIER = np.array([45/32, 45/32, 0., radians(50), radians(25), 2.01, 2.01, 4., 0., 0.,
                     radians(130), radians(60), radians(50)])
_HORIZON = 20 * _NS
_TICK = 5 * _NS


def _last_prediction(value):
    if hasattr(value, 'detach'):
        value = value.detach().cpu().numpy()
    arr = np.asarray(value, dtype=float)
    if arr.shape == (4, 13):
        arr = arr[-1]
    if arr.shape != (13,):
        raise ValueError('Expected a 20 s probe vector or the four 5 s probe vectors')
    return arr.copy()


@dataclass(frozen=True)
class _Decision:
    issued: int
    origin: np.ndarray
    applied: np.ndarray
    planned: np.ndarray | None
    prediction: np.ndarray | None
    bias: np.ndarray
    replay: Callable | None


class SlowContext:
    """Bounded, mission-local, prequential 20 s residual correction.

    Call apply() *before* selecting the command. Call after_decision() once
    after the selected command is committed to the actuator, even on fallback
    steps. The newly observed error cannot affect this decision. Four commands
    actually sent between issue and maturity are compared with the recorded
    plan. A branching candidate that was never executed is never a label.

    An optional replay callable is saved by the caller at issue time. It must
    close over frozen causal input values and the frozen model only. It receives
    the four realized commands later and returns the raw, unadapted prediction
    in the original local frame. Replay error updates the context, but must be
    kept separate from prospective forecast errors in evaluation.
    """

    def __init__(self, tau_s=1200.):
        if not 900 <= tau_s <= 1800:
            raise ValueError('The adaptation time constant must be 15 to 30 minutes')
        self.tau_s = float(tau_s)
        self._gain = -expm1(-5./self.tau_s)
        self.reset()

    def reset(self):
        self._bias = np.zeros(13)
        self._decisions = deque()
        self._last_stamp = None
        self._bad_streak = 0
        self.updates = self.rejections = self.rollbacks = 0
        self.matched_updates = self.replay_updates = 0

    def correction(self):
        """Return a copy of the additive correction for the 20 s endpoint."""
        return self._bias.copy()

    def apply(self, predictions):
        """Broadcast the correction over [...,4,13] or one 13-channel endpoint."""
        if not hasattr(predictions, 'shape'):
            predictions = np.asarray(predictions, dtype=float)
        shape = tuple(predictions.shape)
        if shape == (13,):
            delta = self._bias
        elif shape[-2:] == (4, 13):
            delta = np.arange(1, 5)[:, None] * .25 * self._bias
        else:
            raise ValueError('Expected [...,4,13] forecasts or one terminal vector')
        if hasattr(predictions, 'new_tensor'):
            return predictions + predictions.new_tensor(delta)
        return predictions + delta.astype(np.result_type(predictions.dtype, np.float32))

    def _diagnostic(self, reason, mode=None, *, source=None, updated=False):
        if not updated and reason not in ('warmup', 'no_prediction', 'missing_cycle'):
            self.rejections += 1
        return dict(updated=updated, reason=reason, mode=mode, updates=self.updates,
                    matched_updates=self.matched_updates, replay_updates=self.replay_updates,
                    rollbacks=self.rollbacks, rejections=self.rejections,
                    issued_s=None if source is None else source.issued/_NS,
                    correction_norm=float(np.linalg.norm(self._bias)))

    def after_decision(self, t, measured_x14, applied_command_rad2, *, prediction=None,
                       planned_actions=None, origin_ne=None, replay_predictor=None,
                       measurement_s=None, received_s=None, observed_mask=None, learn=True):
        """Commit one executed control and then assimilate a mature earlier error.

        The measured vector uses north/east metres, Euler radians, surge and
        body rates. Unobserved channels may be NaN. Optional observed_mask
        further restricts valid channels in the 13-dimensional output frame.
        Provide sample and receipt timestamps for asynchronous telemetry.
        Off-grid or delayed labels are skipped, never substituted by simulation.
        """
        stamp = _ns(t)
        if self._last_stamp is not None and stamp <= self._last_stamp:
            raise ValueError('Decision clock must increase. Reset between missions')
        x = np.asarray(measured_x14, dtype=float)
        action = np.asarray(applied_command_rad2, dtype=float)
        if x.shape != (14,) or action.shape != (2,) or not np.isfinite(action).all():
            raise ValueError('Expected a 14-state measurement and two finite applied commands')
        if np.max(np.abs(action)) > radians(15)+1.e-7:
            raise ValueError('Expected applied commands in radians inside actuator limits')
        origin = x[:2] if origin_ne is None else np.asarray(origin_ne, dtype=float)
        if origin.shape != (2,):
            raise ValueError('Expected a north/east origin in metres')
        plan = None if planned_actions is None else np.asarray(planned_actions, dtype=float)
        if plan is not None and (plan.shape != (4, 2) or not np.isfinite(plan).all()):
            raise ValueError('Expected four planned commands in radians')
        issued = None if prediction is None else _last_prediction(prediction)
        if issued is not None and plan is None and replay_predictor is None:
            raise ValueError('An issued forecast needs its command schedule or a replay predictor')
        if replay_predictor is not None and not callable(replay_predictor):
            raise TypeError('Expected a callable capturing the issue-time context')
        mask = _BOUNDS > 0
        if observed_mask is not None:
            valid = np.asarray(observed_mask, dtype=bool)
            if valid.shape != (13,):
                raise ValueError('Expected a 13-channel observation mask')
            mask &= valid
        # The current prediction and its context are stored before any learning.
        gap = self._last_stamp is not None and stamp-self._last_stamp != _TICK
        if gap:
            self._decisions.clear()
            self._bad_streak = 0
        self._last_stamp = stamp
        current = _Decision(stamp, origin.copy(), action.copy(), None if plan is None else plan.copy(),
                            issued, self.correction(), replay_predictor)
        self._decisions.append(current)
        if len(self._decisions) <= 4:
            return self._diagnostic('missing_cycle' if gap else 'warmup')
        old = self._decisions.popleft()
        if stamp-old.issued != _HORIZON:
            raise RuntimeError('Invalid maturity interval')
        if not learn:
            return self._diagnostic('learning_disabled', source=old)
        if ((measurement_s is not None and _ns(measurement_s) != stamp)
                or (received_s is not None and _ns(received_s) != stamp)):
            return self._diagnostic('unavailable_measurement', source=old)
        actual = np.stack([old.applied, *(d.applied for d in list(self._decisions)[:3])])
        if (old.prediction is not None and old.planned is not None
                and np.allclose(old.planned, actual, rtol=0., atol=1e-7)):
            forecast, mode = old.prediction, 'matched'
        elif old.replay is not None:
            try:
                forecast = _last_prediction(old.replay(actual)) + old.bias
            except (ArithmeticError, RuntimeError, TypeError, ValueError):
                return self._diagnostic('replay_unavailable', 'replay', source=old)
            mode = 'replay'
        else:
            reason = 'no_prediction' if old.prediction is None else 'plan_mismatch'
            return self._diagnostic(reason, source=old)
        # Extract only instrument-derived channels. x[12] is the simulator's
        # hidden phase. x[2], x[8] and x[7] are deliberately not labels.
        y = np.zeros(13)
        y[:2] = (x[:2]-old.origin)/32.
        y[3:5] = x[3:5]
        y[5:7] = [sin(x[5]), cos(x[5])] if isfinite(x[5]) else [np.nan, np.nan]
        y[7] = x[6]
        y[10:13] = x[9:12]
        if not mask.any() or not np.isfinite(y[mask]).all() or not np.isfinite(forecast[mask]).all():
            return self._diagnostic('invalid_measurement_or_prediction', mode, source=old)
        error = y[mask] - forecast[mask]
        if np.any(np.abs(error) > _OUTLIER[mask]):
            return self._diagnostic('outlier', mode, source=old)
        # Compare with the frozen prediction for precisely the same commands.
        # Several successive adverse updates revert the active bias to zero.
        bound = _BOUNDS[mask]
        raw_error = error + old.bias[mask]
        adapted_loss = np.mean(np.square(error/bound))
        frozen_loss = np.mean(np.square(raw_error/bound))
        adverse = adapted_loss > 1.10*frozen_loss + 1.e-5
        self._bad_streak = self._bad_streak + 1 if adverse else 0
        if self._bad_streak >= 4:
            self._bias.fill(0.)
            self._bad_streak = 0
            self.rollbacks += 1
            return self._diagnostic('rollback', mode, source=old)
        # Estimate E[measurement - frozen prediction], rather than implicitly
        # reusing today's bias in a forecast issued four control periods ago.
        innovation = np.clip(raw_error-self._bias[mask], -2*bound, 2*bound)
        self._bias[mask] = np.clip(self._bias[mask]+self._gain*innovation, -bound, bound)
        self.updates += 1
        self.matched_updates += int(mode == 'matched')
        self.replay_updates += int(mode == 'replay')
        return self._diagnostic('adapted', mode, source=old, updated=True)


@dataclass(frozen=True)
class TacticalHint:
    """Issue-time displacement in the current north/east frame.

    Confidence is supplied separately by the caller. The predicted subgoal
    must never be treated as a measured future position or a new waypoint.
    """
    displacement_ne_m: tuple[float, float]
    confidence: float
    horizon_s: float
    issued_s: float

    @classmethod
    def from_subgoal(cls, subgoal5, confidence, issued_s, horizon_s=300.):
        if hasattr(subgoal5, 'detach'):
            subgoal5 = subgoal5.detach().cpu().numpy()
        values = np.asarray(subgoal5, dtype=float)
        if values.shape != (5,):
            raise ValueError('Expected dN/1000, dE/1000, sin(yaw), cos(yaw), speed')
        if not np.isfinite(values).all():
            confidence = 0.
        return cls(tuple((1000.*values[:2]).tolist()), float(confidence), float(horizon_s), float(issued_s))


@dataclass
class TacticalGuidance(PersistentCoastalGuidance):
    """Allow a learned subgoal to prefer one member of the shared safe polar pair.

    The native guide always runs first. No additional heading is invented and
    no change is permitted during recovery, a compulsory switch, a dwell or
    close to land, a coverage boundary or a waypoint. Candidate tests concern a
    constant-velocity polar approximation. They do not prove safety of the
    executed trajectory. Retain the NMPC checks and executed depth guard.
    """
    tactical_min_confidence: float = .70
    tactical_min_improvement_mps: float = .04
    tactical_max_progress_loss_mps: float = .025
    tactical_switches: int = 0

    def reference(self, state, start, target, wind_from, elapsed, leg, *, tactical=None,
                  depth_m=None, path_safe=None, controller, forcing, safe_course=None,
                  recovery_course=None, coast=None, coverage=None):
        previous_leg, switches = self.leg, self.switches
        anchor, direction, info = super().reference(
            state, start, target, wind_from, elapsed, leg, controller=controller, forcing=forcing,
            safe_course=safe_course, recovery_course=recovery_course, coast=coast, coverage=coverage)
        info.update(tactical_active=False, tactical_switches=self.tactical_switches)

        def keep(reason):
            info['tactical_reason'] = reason
            return anchor, direction, info

        if tactical is None:
            return keep('no_hint')
        if any(info.get(k) for k in ('coastal_recovery', 'coverage_recovery',
                                     'coverage_model_recovery', 'clearance_recovery',
                                     'persistent_coastal_reference')):
            return keep('protected_recovery')
        if info.get('mode') not in ('tacking', 'gybing') or previous_leg != leg:
            return keep('not_an_established_tack')
        if switches != self.switches or elapsed-self.last_switch < self.minimum_tack_seconds:
            return keep('required_switch_or_dwell')
        if not isinstance(tactical, TacticalHint):
            return keep('invalid_hint')
        horizon, age = tactical.horizon_s, elapsed-tactical.issued_s
        if not 300. <= horizon <= 900. or not 0. <= age <= 60.:
            return keep('invalid_horizon_or_age')
        if not self.tactical_min_confidence <= tactical.confidence <= 1.:
            return keep('low_confidence')
        if any(hook is None for hook in (safe_course, coverage, coast, path_safe)):
            return keep('missing_safety_callback')
        if depth_m is None or not isfinite(depth_m) or depth_m < 15.:
            return keep('insufficient_depth')
        position = np.asarray(state[:2], dtype=float)
        delta = np.asarray(target)-position
        distance = np.linalg.norm(delta)
        if distance < 500.:
            return keep('waypoint_approach')
        displacement = np.asarray(tactical.displacement_ne_m, dtype=float)
        if (displacement.shape != (2,) or not np.isfinite(displacement).all()
                or not 10. <= np.linalg.norm(displacement) <= 8.*horizon
                or displacement @ delta <= 0):
            return keep('invalid_subgoal')
        width = min(self.corridor_m, max(45., distance*.3))
        cross = info['signed_cross_track_m']
        if abs(cross) >= width:
            return keep('corridor_edge')
        # A soft preference is eligible only inside the original guard set.
        # Errors in a supplementary screen preserve the baseline decision.
        try:
            if not (coast(position)[0] >= 500. and coverage.coast(position)[0] >= 500.):
                return keep('insufficient_clearance')
            velocities = np.asarray(self.velocities) + np.asarray(self.velocity_bias)
            eligible = np.flatnonzero([safe_course(position, v) for v in velocities])
            pair, times, _ = self.sailing_pair(delta, velocities[eligible])
            if pair is None or min(times) < self.minimum_tack_seconds:
                return keep('short_or_missing_polar_pair')
            candidate_pair = eligible[list(pair)]
            sep = np.array([abs(wrap(self.headings[i]-self.selected)) for i in candidate_pair])
            if sep.min() > 1.e-6:
                return keep('baseline_heading_outside_pair')
            alternate = int(candidate_pair[1-int(sep.argmin())])
            heading = self.headings[alternate]
            beta = wrap(heading-wind_from)
            if (beta*wrap(self.selected-wind_from) >= 0. or abs(beta) < radians(45.)
                    or abs(wrap(heading-self.selected)) <= radians(45.)):
                return keep('not_a_feasible_tack_change')
            candidate = velocities[alternate]
            baseline = np.asarray(info['predicted_ground_velocity'])
            unit = delta/distance
            if candidate @ unit < max(.03, baseline @ unit-self.tactical_max_progress_loss_mps):
                return keep('insufficient_vmg')
            leg_vector = np.asarray(target)-np.asarray(start)
            leg_unit = leg_vector/max(1.e-9, np.linalg.norm(leg_vector))
            drift = leg_unit[0]*candidate[1]-leg_unit[1]*candidate[0]
            if abs(cross + drift*self.minimum_tack_seconds) > width:
                return keep('dwell_outside_corridor')
            # Compare projected miss distances in metres relative to the predicted
            # subgoal. A stale prediction cannot be applied beyond the age cap.
            remaining = horizon-age
            improvement = (np.linalg.norm(displacement-baseline*remaining)
                           -np.linalg.norm(displacement-candidate*remaining))/remaining
            if tactical.confidence*improvement < self.tactical_min_improvement_mps:
                return keep('insufficient_improvement')
            projected = position + np.linspace(0., remaining, int(np.ceil(remaining/5.))+1)[:, None]*candidate
            if (not coverage.safe_ray(position, candidate) or not path_safe(projected)
                    or not np.all(coverage.query(projected)[0] >= 75.)):
                return keep('unsafe_tactical_path')
        except (ValueError, FloatingPointError, RuntimeError, ArithmeticError):
            return keep('tactical_check_failed')
        self.selected = float(heading)
        self.last_switch = float(elapsed)
        self.switches += 1
        self.tactical_switches += 1
        course = atan2(candidate[1], candidate[0])
        info.update(tactical_active=True, tactical_reason='safe_pair_preference',
                    tactical_switches=self.tactical_switches, tactical_horizon_s=float(horizon),
                    tactical_confidence=float(tactical.confidence),
                    tactical_improvement_mps=float(improvement), desired_heading_deg=degrees(heading)%360.,
                    desired_course_deg=degrees(course)%360., tack=1 if beta > 0 else -1,
                    tack_switches=self.switches, leeway_deg=degrees(wrap(course-heading)),
                    predicted_ground_velocity=candidate.tolist())
        return anchor, np.array([cos(heading), sin(heading)]), info
