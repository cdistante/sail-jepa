"""Receding-horizon planning with SAIL-JEPA and physical feasibility checks."""

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import torch

from .sail_jepa_data import route_features


@dataclass(frozen=True)
class SailJEPAMPCConfig:
    tactical_horizon_seconds: float = 600.0
    tactical_refresh_seconds: float = 60.0
    maximum_reference_shift_deg: float = 12.0
    latent_goal_weight: float = 0.5
    latent_risk_weight: float = 1.0
    grid_points: int = 5


class SailJEPAMPC:
    """Score bounded controls using the two learned levels and 6-DOF tracking.

    The Gaussian scale is a soft latent risk cost. Attitude, chart and actuator
    checks use physical predictions. The controller executes the first 5 s
    interval of a 30 s held-command plan and recomputes from measurements.
    """

    def __init__(self, model, physical, config=None):
        self.model = model.eval() if model is not None else None
        self.physical = physical
        self.config = config or SailJEPAMPCConfig()
        if model is not None and (model.config.control_dt_seconds != 5.0 or model.config.low_steps != 6):
            raise ValueError("The compiled Fossen backend requires a 5 s cadence and six learned steps")
        if self.config.grid_points < 3 or self.config.grid_points % 2 == 0:
            raise ValueError("Use an odd candidate grid size of at least three")
        if model is not None and (self.config.tactical_refresh_seconds < 5 or not (
            model.config.tactical_min_seconds <= self.config.tactical_horizon_seconds <= model.config.tactical_max_seconds
        )):
            raise ValueError("Invalid tactical horizon or refresh period")
        if min(self.config.latent_goal_weight, self.config.latent_risk_weight, self.config.maximum_reference_shift_deg) < 0:
            raise ValueError("Planning weights and reference shift must be nonnegative")
        self._rollout = physical.rollout.map(self.config.grid_points ** 2)
        self._tactical = None
        self.last_diagnostics = {}

    def reset(self):
        self._tactical = None
        self.last_diagnostics = {}

    def _candidates(self, previous):
        lower = np.maximum(self.physical.lower, previous - self.physical.slew)
        upper = np.minimum(self.physical.upper, previous + self.physical.slew)
        if np.any(lower > upper):
            raise ValueError("No feasible actuator interval")
        axes = [np.linspace(lo, hi, self.config.grid_points) for lo, hi in zip(lower, upper)]
        for axis, value, lo, hi in zip(axes, previous, lower, upper):
            axis[len(axis) // 2] = np.clip(value, lo, hi)
        return np.array(list(product(*axes)))

    @torch.inference_mode()
    def choose(self, observation, state, forcing, anchor, direction, previous, *,
               leg_start, waypoint, elapsed, leg_index, path_safe, recovery=False):
        start = perf_counter()
        state = np.asarray(state, dtype=float)
        previous = np.asarray(previous, dtype=float)
        waypoint = np.asarray(waypoint, dtype=float)
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm < 1e-10:
            raise ValueError("Invalid reference direction")
        direction = direction / norm

        def fallback(reason):
            command, path = self.physical.choose(state, forcing, anchor, direction, previous)
            if not path_safe(path[:2].T):
                raise RuntimeError("Physical fallback trajectory violates the chart constraint")
            self.last_diagnostics = dict(
                source="fossen_nmpc", fallback_reason=reason,
                seconds=perf_counter() - start,
            )
            return command, path

        if recovery:
            self._tactical = None
            return fallback("physical_guidance_recovery")
        heading = np.arctan2(direction[1], direction[0])
        target_shift = 0.0
        target_ne, subgoal = None, None
        refreshed = False
        commands = self._candidates(previous)
        uncertainty, latent_goal = np.zeros(len(commands)), np.zeros(len(commands))
        if self.model is not None:
            z = self.model.encode(observation)
            if z.shape != (1, self.model.config.latent_dim):
                raise ValueError("MPC requires one observation")
            refreshed = (
                self._tactical is None or leg_index != self._tactical[0]
                or elapsed - self._tactical[1] >= self.config.tactical_refresh_seconds
            )
            if refreshed:
                route = z.new_tensor(route_features(state[:2], leg_start, waypoint)).unsqueeze(0)
                forecast = self.model.tactical(z, route, self.config.tactical_horizon_seconds)
                if not torch.isfinite(forecast.subgoal).all() or not torch.isfinite(forecast.latent).all():
                    return fallback("nonfinite_tactical_forecast")
                target_ne = state[:2] + forecast.subgoal[0, :2].cpu().numpy() * 1000.0
                self._tactical = (leg_index, elapsed, target_ne, forecast.latent, forecast.subgoal[0].cpu().tolist())
            _, _, target_ne, tactical_latent, subgoal = self._tactical
            # Retain the GPX goal and bias the local guidance by a bounded angle.
            displacement = target_ne - state[:2]
            norm = np.linalg.norm(displacement)
            waypoint_error = waypoint - state[:2]
            if (np.isfinite(norm) and norm >= 10.0 and displacement @ waypoint_error > 0
                    and displacement @ direction > 0.7 * norm and path_safe(np.stack((state[:2], target_ne)))):
                cross = direction[0] * displacement[1] - direction[1] * displacement[0]
                limit = np.radians(self.config.maximum_reference_shift_deg)
                target_shift = float(np.clip(np.arctan2(cross, direction @ displacement), -limit, limit))

            actions = z.new_tensor(commands / np.radians(15))[:, None, :].expand(-1, 6, -1)
            prediction = self.model.dynamics(z.expand(len(commands), -1), actions)
            uncertainty = prediction.std.square().mean(dim=(1, 2)).sqrt().cpu().numpy()
            terminal = self.model.abstract(prediction.mean[:, -1])
            latent_goal = (terminal - tactical_latent).square().mean(dim=-1).cpu().numpy()
            if not np.isfinite(uncertainty).all() or not np.isfinite(latent_goal).all():
                return fallback("nonfinite_learned_forecast")
        use_tactics = target_shift != 0.0
        shifted = np.array([np.cos(heading + target_shift), np.sin(heading + target_shift)])

        # Two calls cover 20 + 10 seconds. Only the required first two nodes
        # of the second call contribute to the 30 s cost and safety checks.
        reference_anchor = state[:2] if use_tactics else anchor
        packed = np.r_[state, forcing, reference_anchor, shifted, previous]
        params = np.broadcast_to(packed[:, None], (len(packed), len(commands))).copy()
        paths_dm, _ = self._rollout(commands.T, params)
        first = np.asarray(paths_dm).reshape(14, len(commands), 5).transpose(1, 2, 0)
        params[:14] = first[:, -1, :].T
        second_dm, _ = self._rollout(commands.T, params)
        second = np.asarray(second_dm).reshape(14, len(commands), 5).transpose(1, 2, 0)
        paths = np.concatenate((first, second[:, 1:3]), axis=1)
        feasible = np.isfinite(paths).all(axis=(1, 2)) & (np.max(np.abs(paths[:, :, 3:5]), axis=(1, 2)) <= np.pi / 3)
        offsets = paths[:, 1:, :2] - reference_anchor
        cross = shifted[0] * offsets[..., 1] - shifted[1] * offsets[..., 0]
        course = 1 - np.cos(paths[:, 1:, 5]) * shifted[0] - np.sin(paths[:, 1:, 5]) * shifted[1]
        progress = (paths[:, -1, :2] - state[:2]) @ shifted
        excess_roll = np.maximum(np.abs(paths[:, 1:, 3]) / np.radians(10) - 1, 0)
        effort = 0.03 * ((commands / self.physical.upper) ** 2).sum(1)
        slew = 0.08 * (((commands - previous) / self.physical.slew) ** 2).sum(1)
        tracking = ((cross / 20) ** 2 + 2 * course + 2 * excess_roll ** 2).sum(1) - 0.5 * progress + effort + slew
        score = tracking + self.config.latent_risk_weight * uncertainty
        if use_tactics:
            score += self.config.latent_goal_weight * latent_goal
        for i in np.flatnonzero(feasible):
            feasible[i] = path_safe(paths[i, :, :2])
        feasible &= np.isfinite(score)
        if not feasible.any():
            return fallback("no_feasible_learned_candidate")

        best = int(np.argmin(np.where(feasible, score, np.inf)))
        physical_best = int(np.argmin(np.where(feasible, tracking, np.inf)))
        self.last_diagnostics = dict(
            source="sail_jepa_mpc" if self.model is not None else "matched_fossen_grid",
            fallback_reason=None, seconds=perf_counter() - start,
            tactical_refreshed=refreshed, tactical_applied=use_tactics,
            tactical_subgoal_ne_m=target_ne.tolist() if target_ne is not None else None, tactical_subgoal=subgoal,
            tactical_shift_deg=float(np.degrees(target_shift)),
            latent_risk=float(uncertainty[best]), latent_goal_cost=float(latent_goal[best]),
            same_grid_latent_choice_differs=not np.allclose(commands[best], commands[physical_best], atol=1e-8, rtol=0),
            feasible_candidates=int(feasible.sum()), candidate_count=len(commands),
        )
        return commands[best], paths[best].T
