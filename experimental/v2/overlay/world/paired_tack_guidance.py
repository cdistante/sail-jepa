"""Optional paired heading forecasts for the shared coastal sailing guide.

The nominal guide still selects the safe polar pair and enforces mandatory
switches. A forecast may prefer the other member of that pair. It cannot
move a waypoint, widen the corridor or relax the downstream NMPC checks.
"""
from __future__ import annotations

from dataclasses import dataclass
from math import atan2, cos, degrees, isfinite, radians, sin
from typing import Callable, ClassVar

import numpy as np

from .persistent_coastal_guidance import PersistentCoastalGuidance
from .sailing_guidance import wrap


_KNOTS = (0., 90., 300., 600.)
_RECOVERY_FLAGS = ('coastal_recovery', 'coverage_recovery', 'coverage_model_recovery',
                   'clearance_recovery', 'persistent_coastal_reference')


@dataclass(frozen=True)
class PairedHint:
    """Issue-time predictor closed over causal inputs only.

    The callable receives one [selected, alternate] heading array in radians.
    It returns north/east displacements in metres relative to the decision
    position, shaped [2 headings, 3 horizons (90, 300, 600 s), 2 coordinates].
    Confidence is calibrated externally, without access to the test outcome.
    """
    predict: Callable[[np.ndarray], np.ndarray]
    confidence: float
    issued_s: float
    horizon_s: ClassVar[float] = _KNOTS[-1]


def _interpolated_path(position, offsets):
    """Include the origin, all three forecast knots and the 5 s intervals."""
    times = np.arange(0., _KNOTS[-1] + 5., 5.)
    return position + np.column_stack([
        np.interp(times, _KNOTS, np.r_[0., component]) for component in offsets.T
    ])


def _safe_path(points, path_safe, coverage):
    if not path_safe(points):
        return False
    margins = np.asarray(coverage.query(points)[0])
    return (margins.shape == (len(points),) and np.isfinite(margins).all()
            and bool(np.all(margins >= 75.)))


@dataclass
class PairedTackGuidance(PersistentCoastalGuidance):
    """Use a paired displacement advantage only inside the original guard set."""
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
        if any(info.get(k) for k in _RECOVERY_FLAGS):
            return keep('protected_recovery')
        if info.get('mode') not in ('tacking', 'gybing') or previous_leg != leg:
            return keep('not_an_established_tack')
        if switches != self.switches or elapsed-self.last_switch < self.minimum_tack_seconds:
            return keep('required_switch_or_dwell')
        if not isinstance(tactical, PairedHint) or not callable(tactical.predict):
            return keep('invalid_hint')
        if not 0. <= elapsed - tactical.issued_s <= 60.:
            return keep('invalid_horizon_or_age')
        if not self.tactical_min_confidence <= tactical.confidence <= 1.:
            return keep('low_confidence')
        if any(hook is None for hook in (safe_course, coverage, coast, path_safe)):
            return keep('missing_safety_callback')
        if depth_m is None or not isfinite(depth_m) or depth_m < 15.:
            return keep('insufficient_depth')
        position = np.asarray(state[:2], dtype=float)
        delta = np.asarray(target) - position
        distance = float(np.linalg.norm(delta))
        if distance < 500.:
            return keep('waypoint_approach')
        width = min(self.corridor_m, max(45., distance*.3))
        cross = info['signed_cross_track_m']
        if abs(cross) >= width:
            return keep('corridor_edge')
        try:
            if not (coast(position)[0] >= 500. and coverage.coast(position)[0] >= 500.):
                return keep('insufficient_clearance')
            velocities = np.asarray(self.velocities) + np.asarray(self.velocity_bias)
            eligible = np.flatnonzero([safe_course(position, v) for v in velocities])
            pair, times, _ = self.sailing_pair(delta, velocities[eligible])
            if pair is None or min(times) < self.minimum_tack_seconds:
                return keep('short_or_missing_polar_pair')
            indices = eligible[list(pair)]
            sep = np.array([abs(wrap(self.headings[i]-self.selected)) for i in indices])
            if sep.min() > 1.e-6:
                return keep('baseline_heading_outside_pair')
            alternate = int(indices[1-int(sep.argmin())])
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
            normal = np.array([-leg_vector[1], leg_vector[0]]) / max(np.linalg.norm(leg_vector), 1.e-9)
            if abs(cross + (candidate @ normal)*self.minimum_tack_seconds) > width:
                return keep('dwell_outside_corridor')

            # The predictive head never receives a waypoint, simulator, chart
            # or future weather from this adapter. Both branches share context.
            headings = np.array([self.selected, heading], dtype=float)
            info.update(tactical_headings_rad=headings.tolist(), tactical_horizon_s=tactical.horizon_s,
                        tactical_confidence=float(tactical.confidence), tactical_width_m=float(width))
            try:
                offsets = np.asarray(tactical.predict(headings), dtype=float)
            except Exception as exc:
                # Optional prediction failure must not discard the shared command.
                info['tactical_prediction_error'] = type(exc).__name__
                return keep('prediction_failed')
            if offsets.shape != (2, 3, 2) or not np.isfinite(offsets).all():
                return keep('invalid_trajectories')
            # Check every segment of both predictions, including the first 90 s.
            # Bounding the endpoint alone would admit a large intermediate jump.
            segments = np.diff(offsets, axis=1, prepend=np.zeros((2, 1, 2)))
            if np.any(np.linalg.norm(segments, axis=-1) > 8.*np.diff(_KNOTS)):
                return keep('implausible_trajectory')
            if np.linalg.norm(offsets[1, -1]) < 10. or offsets[1, -1] @ unit <= 0.:
                return keep('invalid_forward_displacement')
            predicted_cross = cross + offsets @ normal
            if abs(predicted_cross[1, 0]) > width:
                return keep('predicted_dwell_outside_corridor')
            gain = distance - np.linalg.norm(delta-offsets[:, -1], axis=1)
            penalty = .5*np.maximum(np.abs(predicted_cross) - .8*width, 0.).mean(axis=1)
            utility = gain - penalty
            advantage = float(utility[1]-utility[0])
            weighted = float(tactical.confidence*advantage)
            info.update(tactical_gain_m=gain.tolist(), tactical_corridor_penalty_m=penalty.tolist(),
                        tactical_utility_m=utility.tolist(), tactical_advantage_m=advantage,
                        tactical_improvement_mps=advantage/tactical.horizon_s,
                        tactical_weighted_advantage_m=weighted,
                        tactical_required_advantage_m=self.tactical_min_improvement_mps*tactical.horizon_s)
            if weighted < self.tactical_min_improvement_mps*tactical.horizon_s:
                return keep('insufficient_improvement')
            learned = _interpolated_path(position, offsets[1])
            if not _safe_path(learned, path_safe, coverage):
                return keep('unsafe_learned_path')
            # Independently retain the nominal full-horizon polar ray check.
            projected = position + np.arange(0., tactical.horizon_s+5., 5.)[:, None]*candidate
            if not coverage.safe_ray(position, candidate) or not _safe_path(projected, path_safe, coverage):
                return keep('unsafe_tactical_path')
        except (ValueError, RuntimeError, ArithmeticError, TypeError, IndexError, AttributeError):
            return keep('tactical_check_failed')

        self.selected = float(heading)
        self.last_switch = float(elapsed)
        self.switches += 1
        self.tactical_switches += 1
        course = atan2(candidate[1], candidate[0])
        info.update(tactical_active=True, tactical_reason='safe_pair_preference',
                    tactical_switches=self.tactical_switches, desired_heading_deg=degrees(heading)%360.,
                    desired_course_deg=degrees(course)%360., tack=1 if beta > 0 else -1,
                    tack_switches=self.switches, leeway_deg=degrees(wrap(course-heading)),
                    predicted_ground_velocity=candidate.tolist())
        return anchor, np.array([cos(heading), sin(heading)]), info
