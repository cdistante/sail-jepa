"""Optional calibrated Fossen flap-only heel management for simulator pilots."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np


@dataclass(frozen=True)
class HeelTrimConfig:
    heel_soft_limit_deg: float = 10.0
    max_positive_progress_loss_fraction: float = 0.05
    flap_samples: int = 5

    def __post_init__(self):
        if not (np.isfinite(self.heel_soft_limit_deg) and 0 < self.heel_soft_limit_deg < 60):
            raise ValueError("Heel threshold must be between zero and the 60 degree attitude bound")
        if not 0 <= self.max_positive_progress_loss_fraction < 1:
            raise ValueError("Progress budget must be a fraction in [0, 1)")
        if self.flap_samples < 3:
            raise ValueError("Use at least three reachable flap samples")


@dataclass(frozen=True)
class HeelTrimDecision:
    command: np.ndarray
    path: np.ndarray
    diagnostics: dict


class PhysicalHeelTrim:
    """Screen flap alternatives from a selected NMPC command and Fossen path."""

    def __init__(self, physical, config=None):
        self.physical = physical
        self.config = config or HeelTrimConfig()

    def apply(self, command, path, state, forcing, anchor, direction, previous, *, path_safe, command_bounds=None):
        """Optionally intersect the reachable interval with a trust box in radians."""
        began = perf_counter()
        command = np.asarray(command, dtype=float)
        path = np.asarray(path, dtype=float)
        state = np.asarray(state, dtype=float)
        previous = np.asarray(previous, dtype=float)
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if direction.shape != (2,) or not np.isfinite(norm) or norm < 1e-10:
            raise ValueError("Trim needs a finite nonzero reference direction")
        direction = direction / norm
        if path.shape != (14, 5) or not np.isfinite(path).all() or not np.isfinite(command).all():
            raise ValueError("Trim needs one finite Fossen path over four prediction stages")
        if command.shape != (2,) or previous.shape != (2,) or state.shape != (14,):
            raise ValueError("Invalid trim state or rudder/flap command shape")
        lower = np.maximum(self.physical.lower, previous - self.physical.slew)
        upper = np.minimum(self.physical.upper, previous + self.physical.slew)
        if command_bounds is not None:
            bounds = np.asarray(command_bounds, dtype=float)
            if bounds.shape != (2, 2) or not np.isfinite(bounds).all() or np.any(bounds[0] > bounds[1]):
                raise ValueError("Trim trust bounds must be a finite ordered [lower, upper] pair in radians")
            lower = np.maximum(lower, bounds[0])
            upper = np.minimum(upper, bounds[1])
            if np.any(lower > upper):
                raise ValueError("Trim trust bounds do not overlap the reachable actuator interval")
        if np.any(command < lower - 1e-9) or np.any(command > upper + 1e-9):
            raise ValueError("Trim baseline command exceeds the reachable actuator interval")
        if not self._path_admissible(path, path_safe):
            raise ValueError("Trim baseline path violates the chart or attitude constraint")

        base_peak, base_excess, base_progress = self._metrics(path, state, direction)
        maximum_loss = self.config.max_positive_progress_loss_fraction * max(base_progress, 0)
        minimum_progress = base_progress - maximum_loss
        diagnostics = dict(
            heel_trim_triggered=base_peak > self.config.heel_soft_limit_deg,
            heel_trim_applied=False,
            original_command_deg=np.degrees(command).tolist(),
            base_peak_heel_deg=base_peak, final_peak_heel_deg=base_peak,
            base_heel_excess_deg_sq=base_excess, final_heel_excess_deg_sq=base_excess,
            base_progress_m=base_progress, final_progress_m=base_progress,
            progress_loss_budget_m=maximum_loss, evaluated_alternatives=0,
            feasible_reducing_alternatives=0, rejected_alternatives={},
            base_physical_cost=None, final_physical_cost=None,
            command_bounds_deg=np.degrees(np.stack((lower, upper))).tolist(),
            trust_bounds_applied=command_bounds is not None,
        )
        if not diagnostics["heel_trim_triggered"]:
            diagnostics.update(reason="under_heel_threshold", seconds=perf_counter() - began)
            return HeelTrimDecision(command.copy(), path.copy(), diagnostics)

        parameters = np.r_[state, forcing, anchor, direction, previous]
        _, baseline_cost = self.physical.rollout(command, parameters)
        baseline_cost = float(baseline_cost)
        if not np.isfinite(baseline_cost):
            raise ValueError("Trim baseline physical objective is nonfinite")
        diagnostics.update(base_physical_cost=baseline_cost, final_physical_cost=baseline_cost)
        alternatives = np.linspace(lower[1], upper[1], self.config.flap_samples)
        alternatives = alternatives[~np.isclose(alternatives, command[1], atol=1e-12, rtol=0)]
        if upper[1] - lower[1] < 1e-12:
            alternatives = np.empty(0)
        rejected = Counter()
        best = None
        for flap in alternatives:
            candidate = np.array([command[0], flap])
            predicted, physical_cost = self.physical.rollout(candidate, parameters)
            predicted, physical_cost = np.asarray(predicted, dtype=float), float(physical_cost)
            if predicted.shape != (14, 5) or not np.isfinite(predicted).all() or not np.isfinite(physical_cost):
                rejected["nonfinite"] += 1
                continue
            if not self._path_admissible(predicted, path_safe):
                rejected["chart_or_attitude"] += 1
                continue
            peak, excess, progress = self._metrics(predicted, state, direction)
            if progress < minimum_progress - 1e-9:
                rejected["progress_budget"] += 1
                continue
            if peak >= base_peak - 1e-8 or excess >= base_excess - 1e-8:
                rejected["heel_not_reduced"] += 1
                continue
            diagnostics["feasible_reducing_alternatives"] += 1
            rank = (peak, excess, physical_cost, abs(flap - command[1]))
            if best is None or rank < best[0]:
                best = (rank, candidate, predicted, progress)

        diagnostics.update(evaluated_alternatives=len(alternatives), rejected_alternatives=dict(rejected))
        if best is None:
            diagnostics.update(reason="no_safe_improving_trim", seconds=perf_counter() - began)
            return HeelTrimDecision(command.copy(), path.copy(), diagnostics)
        (peak, excess, physical_cost, _), selected, predicted, progress = best
        diagnostics.update(
            heel_trim_applied=True, final_peak_heel_deg=peak, final_heel_excess_deg_sq=excess,
            final_progress_m=progress, final_physical_cost=physical_cost,
            reason="reduced_projected_heel", seconds=perf_counter() - began,
        )
        return HeelTrimDecision(selected, predicted, diagnostics)

    @staticmethod
    def _path_admissible(path, path_safe):
        return bool(np.max(np.abs(path[3:5, 1:])) <= np.radians(60) + 1e-7 and path_safe(path[:2].T))

    def _metrics(self, path, state, direction):
        heel = np.degrees(np.abs(path[3, 1:]))
        excess = np.maximum(heel - self.config.heel_soft_limit_deg, 0)
        progress = float((path[:2, -1] - state[:2]) @ direction)
        return float(heel.max()), float(np.mean(excess**2)), progress
