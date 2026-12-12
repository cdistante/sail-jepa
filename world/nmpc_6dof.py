"""Bounded nonlinear direct shooting for the Fossen six-DOF predictor."""

from __future__ import annotations

from itertools import product
from math import inf, isfinite, sqrt
from time import perf_counter
from typing import Callable

from .boat import BoatAction, BoatState
from .fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics
from .harmonic_planner import HarmonicPlan
from .mpc import SaildroneMPC
from .occupancy import LocalGrid
from .world import WorldObservation


PhysicalCandidate = tuple[BoatAction, tuple[BoatState, ...], float]
_GOLDEN = (sqrt(5.0) - 1.0) / 2.0


def _minimize_line(objective: Callable[[float], float], start: float,
                   low: float, high: float, iterations: int) -> float:
    """Keep the best sampled command, including both actuator limits."""
    if low == high:
        return low
    left = high - _GOLDEN * (high - low)
    right = low + _GOLDEN * (high - low)
    samples = [start, low, high, left, right]
    cost_left, cost_right = objective(left), objective(right)
    for _ in range(iterations):
        if cost_left <= cost_right:
            high, right, cost_right = right, left, cost_left
            left = high - _GOLDEN * (high - low)
            cost_left = objective(left)
            samples.append(left)
        else:
            low, left, cost_left = left, right, cost_right
            right = low + _GOLDEN * (high - low)
            cost_right = objective(right)
            samples.append(right)
    return min(samples, key=objective)


class SixDOFNMPC:
    """Optimize a held rudder/flap pair over the existing physical MPC horizon.

    The CPU solver starts at the best feasible discrete command and performs
    bounded coordinate minimization with golden-section line searches. Holding
    one command per horizon preserves the action contract of the AdaJEPA
    checkpoints. The caller replans from each new observation. All candidates
    use the supplied six-DOF predictor, including its optional KAN residual.
    """

    def __init__(self, *, sweeps: int = 2, line_iterations: int = 5) -> None:
        if type(sweeps) is not int or sweeps < 1:
            raise ValueError("sweeps must be a positive integer.")
        if type(line_iterations) is not int or line_iterations < 1:
            raise ValueError("line_iterations must be a positive integer.")
        self.sweeps = sweeps
        self.line_iterations = line_iterations
        self.last_diagnostics: dict[str, object] = {}

    def candidates(
        self,
        base_mpc: SaildroneMPC,
        dynamics: Fossen6DOFSaildroneDynamics,
        state: BoatState,
        observation: WorldObservation,
        desired_heading: float,
        *,
        local_grid: LocalGrid | None = None,
        harmonic_plan: HarmonicPlan | None = None,
    ) -> list[PhysicalCandidate]:
        """Return finite physically scored trials, including continuous trials."""
        began = perf_counter()
        self.last_diagnostics = {}
        if not isinstance(dynamics, Fossen6DOFSaildroneDynamics):
            raise TypeError("SixDOFNMPC requires a Fossen6DOFSaildroneDynamics predictor.")
        if not all(map(isfinite, (desired_heading, state.rudder, state.flap))):
            raise ValueError("The reference heading and actuator state must be finite.")
        p = dynamics.parameters
        rudders, flaps = base_mpc.rudder_candidates_degrees, base_mpc.flap_candidates_degrees
        rudder_low = max(min(rudders), p.rudder_min, state.rudder - base_mpc.max_rudder_change_per_update_degrees)
        rudder_high = min(max(rudders), p.rudder_max, state.rudder + base_mpc.max_rudder_change_per_update_degrees)
        flap_low = max(min(flaps), p.flap_min, state.flap - base_mpc.max_flap_change_per_update_degrees)
        flap_high = min(max(flaps), p.flap_max, state.flap + base_mpc.max_flap_change_per_update_degrees)
        if rudder_low > rudder_high or flap_low > flap_high:
            raise ValueError("The actuator limits and slew bounds have no feasible intersection.")

        costs: dict[BoatAction, float] = {}
        valid: list[PhysicalCandidate] = []
        last_error = ""

        def evaluate(rudder: float, flap: float) -> float:
            nonlocal last_error
            action = BoatAction(float(rudder), float(flap))
            if action in costs:
                return costs[action]
            try:
                trajectory, cost = base_mpc._rollout_cost(
                    dynamics, state, observation, action, desired_heading,
                    local_grid=local_grid, harmonic_plan=harmonic_plan,
                )
                if (len(trajectory) != base_mpc.prediction_horizon_steps
                        or not all(isinstance(point, BoatState6DOF) for point in trajectory)):
                    raise TypeError("SixDOFNMPC received an incomplete six-DOF state.")
                if not isfinite(cost) or not all(
                    isfinite(value) for point in trajectory
                    for value in vars(point).values() if value is not None
                ):
                    raise FloatingPointError("Non-finite six-DOF cost or state.")
                valid.append((action, trajectory, float(cost)))
            except (ArithmeticError, ValueError) as error:
                last_error = str(error)
                cost = inf
            costs[action] = float(cost)
            return costs[action]

        # Retain the original in-bounds grid so that latent scoring and a
        # numerical fallback can use the same physical evaluator as the solve.
        for rudder, flap in product(rudders, flaps):
            if rudder_low <= rudder <= rudder_high and flap_low <= flap <= flap_high:
                evaluate(rudder, flap)
        hold_rudder = min(max(state.rudder, rudder_low), rudder_high)
        hold_flap = min(max(state.flap, flap_low), flap_high)
        evaluate(hold_rudder, hold_flap)
        for rudder, flap in product((rudder_low, rudder_high), (flap_low, flap_high)):
            evaluate(rudder, flap)
        seed_count = len(valid)
        sweep_count = 0
        rudder, flap = hold_rudder, hold_flap
        if valid:
            best, _, _ = min(valid, key=lambda candidate: candidate[2])
            rudder, flap = best.rudder, best.flap
        for _ in range(self.sweeps):
            previous = (rudder, flap)
            rudder = _minimize_line(lambda angle: evaluate(angle, flap), rudder,
                                    rudder_low, rudder_high, self.line_iterations)
            flap = _minimize_line(lambda angle: evaluate(rudder, angle), flap,
                                  flap_low, flap_high, self.line_iterations)
            sweep_count += 1
            if (rudder, flap) == previous:
                break
        fixed = rudder_low == rudder_high and flap_low == flap_high
        fallback_used = bool(valid) and len(valid) == seed_count and not fixed
        status = "finite_grid_fallback" if fallback_used else "bounded_search"
        if fixed:
            status = "fixed_command"
        self.last_diagnostics = {
            "backend": "cpu_bounded_coordinate_shooting",
            "status": status if valid else "no_finite_rollout",
            "fallback_used": fallback_used,
            "rollout_evaluations": len(costs),
            "invalid_rollouts": len(costs) - len(valid),
            "seed_candidates": seed_count,
            "continuous_candidates": len(valid) - seed_count,
            "sweeps": sweep_count,
            "solve_seconds": perf_counter() - began,
        }
        if not valid:
            raise RuntimeError(f"No finite six-DOF NMPC candidate. Last rollout error: {last_error}")
        return valid
