"""Conservative AdaJEPA augmentation of the existing physical saildrone MPC.

The learned latent world model does not replace Fossen dynamics, harmonic
obstacle/no-go handling, or actuator limits.  It only ranks physically
near-equivalent MPC candidates by a learned terminal latent goal preference.
Keeping the physical cost as the admission gate makes this appropriate for
simulation ablations while the model is being validated.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

try:
    import torch
except ImportError:  # pragma: no cover - simulator-only installations.
    torch = None

from .adajepa import AdaJEPANormalisation, EnvironmentalAdaJEPA
from .boat import BoatAction, BoatDynamics, BoatState
from .harmonic_planner import HarmonicPlan
from .mpc import SaildroneMPC
from .occupancy import LocalGrid
from .world import WorldObservation
from .timed_ais import NoSafeAISAction, trajectory_clearance


if TYPE_CHECKING:
    from .nmpc_6dof import SixDOFNMPC


@dataclass(frozen=True)
class AdaJEPAMPCResult:
    """Physical and latent terms chosen for one receding-horizon action."""

    action: BoatAction
    physical_cost: float
    latent_goal_cost: float
    combined_cost: float
    predicted_states: tuple[BoatState, ...]
    candidates_evaluated: int
    candidates_admitted: int
    metric_epsilon: float | None = None
    best_physical_cost: float | None = None


def virtual_goal_observation(
    local_grid: LocalGrid,
    global_features: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """Create a local arrival observation used only as a latent MPC goal.

    The goal channel is moved to the boat centre and global goal distance is
    set to zero.  Other environmental planes are retained: this is a short
    horizon local preference, not a claim that forecast conditions at a remote
    waypoint are known perfectly.  The construction is deliberately explicit
    so it can be replaced by a learned terminal-value model after sea trials.
    """

    grid = np.asarray(local_grid.data, dtype=np.float32).copy()
    features = np.asarray(global_features, dtype=np.float32).copy()
    try:
        goal_index = local_grid.channels.index("goal")
    except ValueError as error:
        raise ValueError("AdaJEPA requires the occupancy grid goal channel.") from error
    grid[goal_index].fill(0.0)
    centre = local_grid.cells // 2
    grid[goal_index, centre, centre] = 1.0
    # GLOBAL_FEATURE_NAMES indexes: boat speed (7), rudder (10), flap (11),
    # goal bearing sin/cos (12/13), goal distance km (14).
    if features.shape != (15,):
        raise ValueError("AdaJEPA virtual goal currently expects the 15-feature world contract.")
    features[7] = 0.0
    features[10:15] = 0.0
    return grid, features


class AdaJEPAAugmentedMPC:
    """Use a trained latent world model to break safe physical-MPC ties."""

    def __init__(
        self,
        model: EnvironmentalAdaJEPA,
        normalisation: AdaJEPANormalisation,
        *,
        base_mpc: SaildroneMPC | None = None,
        latent_goal_weight: float = 0.0,
        physical_cost_slack: float = 2.0,
        latent_horizon: int = 1,
        device: str | None = None,
        candidate_provider: SixDOFNMPC | None = None,
    ) -> None:
        if torch is None:
            raise RuntimeError("AdaJEPA augmented MPC requires PyTorch.")
        if not np.isfinite([latent_goal_weight, physical_cost_slack]).all() or min(latent_goal_weight, physical_cost_slack) < 0:
            raise ValueError("AdaJEPA MPC weights and physical-cost slack must be non-negative.")
        if not isinstance(latent_horizon, (int, np.integer)) or latent_horizon < 1:
            raise ValueError("AdaJEPA latent horizon must be a positive number of steps.")
        self.candidate_provider = candidate_provider
        self.model = model
        self.normalisation = normalisation
        self.base_mpc = base_mpc or SaildroneMPC()
        self.latent_goal_weight = float(latent_goal_weight)
        self.physical_cost_slack = float(physical_cost_slack)
        self.latent_horizon = int(latent_horizon)
        self.device = torch.device(device or next(model.parameters()).device)

    def choose_action(
        self,
        dynamics: BoatDynamics,
        state: BoatState,
        observation: WorldObservation,
        desired_heading: float,
        *,
        local_grid: LocalGrid,
        global_features: np.ndarray,
        model_grid: LocalGrid | None = None,
        harmonic_plan: HarmonicPlan | None = None,
        eps_floor: float | None = None,
    ) -> AdaJEPAMPCResult:
        """Choose only among physical candidates close to the Fossen optimum."""

        if self.candidate_provider is not None:
            physical = self.candidate_provider.candidates(
                self.base_mpc, dynamics, state, observation, desired_heading,
                local_grid=local_grid, harmonic_plan=harmonic_plan,
            )
        else:
            physical: list[tuple[BoatAction, tuple[BoatState, ...], float]] = []
            for rudder in self.base_mpc.rudder_candidates_degrees:
                for flap in self.base_mpc.flap_candidates_degrees:
                    action = BoatAction(rudder=float(rudder), flap=float(flap))
                    if not self.base_mpc._within_actuator_slew(state, action):
                        continue
                    rollout, cost = self.base_mpc._rollout_cost(
                        dynamics,
                        state,
                        observation,
                        action,
                        desired_heading,
                        local_grid=local_grid,
                        harmonic_plan=harmonic_plan,
                    )
                    physical.append((action, rollout, float(cost)))
        evaluated_count = len(physical)
        if harmonic_plan is not None and harmonic_plan.timed_ais_tracks:
            physical = [candidate for candidate in physical if trajectory_clearance(
                local_grid, harmonic_plan.timed_ais_tracks, state, candidate[1],
                self.base_mpc.prediction_dt_seconds) >= 0.]
            if not physical:
                raise NoSafeAISAction('No evaluated command clears the predicted AIS envelopes.')
        if not physical:
            raise RuntimeError("AdaJEPA MPC found no actuator-slew-feasible physical candidate.")
        best_physical = min(cost for _, _, cost in physical)
        admitted = [
            candidate
            for candidate in physical
            if candidate[2] <= best_physical + self.physical_cost_slack
        ]
        # Weight zero makes this exactly the pre-existing physical MPC.
        if self.latent_goal_weight == 0.0:
            action, rollout, cost = min(physical, key=lambda candidate: candidate[2])
            return AdaJEPAMPCResult(
                action, cost, 0.0, cost, rollout, evaluated_count, len(admitted),
                best_physical_cost=best_physical,
            )

        observation_grid = local_grid if model_grid is None else model_grid
        goal_grid, goal_features = virtual_goal_observation(observation_grid, global_features)
        grid = self.normalisation.normalise_grid(observation_grid.data)[None, ...]
        features = self.normalisation.normalise_features(global_features)[None, ...]
        goal_grid = self.normalisation.normalise_grid(goal_grid)[None, ...]
        goal_features = self.normalisation.normalise_features(goal_features)[None, ...]
        # The grid and bounded continuous solver both hold each action over the horizon.
        actions = np.array([[action.rudder, action.flap] for action, _, _ in admitted], dtype=np.float32)
        controls = torch.from_numpy(self.normalisation.normalise_action(actions)).to(self.device)
        self.model.eval()
        with torch.no_grad():
            simulated = self.model.encode(torch.from_numpy(grid).to(self.device),
                                          torch.from_numpy(features).to(self.device)).expand(len(admitted), -1)
            target = self.model.encode(torch.from_numpy(goal_grid).to(self.device),
                                       torch.from_numpy(goal_features).to(self.device)).expand_as(simulated)
            for _ in range(self.latent_horizon):
                source = simulated
                simulated = self.model.predict(source, controls)
            # Q(z_{H-1}, a_{H-1}) belongs to the terminal transition. When
            # enabled, its sensor floor is held at the last observed value.
            costs = self.model.latent_distance(simulated, target, source, controls, eps_floor=eps_floor).cpu().numpy()
            if not np.isfinite(costs).all():
                raise FloatingPointError("Non-finite AdaJEPA MPC latent goal cost.")
            physical_costs = np.array([cost for _, _, cost in admitted])
            selected = int(np.argmin(physical_costs + self.latent_goal_weight * costs))
            epsilon = None
            if self.model.use_jannelli_metric:
                _, effective = self.model.metric_head(source[selected:selected + 1], controls[selected:selected + 1],
                                                       eps_floor=eps_floor)
                epsilon = float(effective.item())
        action, rollout, physical_cost = admitted[selected]
        latent_cost = float(costs[selected])
        return AdaJEPAMPCResult(
            action=action,
            physical_cost=physical_cost,
            latent_goal_cost=latent_cost,
            combined_cost=physical_cost + self.latent_goal_weight * latent_cost,
            predicted_states=rollout,
            candidates_evaluated=evaluated_count,
            candidates_admitted=len(admitted),
            metric_epsilon=epsilon,
            best_physical_cost=best_physical,
        )
