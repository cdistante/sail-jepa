"""Grid-first IPOPT policy for paired solver-budget pilots."""

from __future__ import annotations

from itertools import product
from pathlib import Path
from time import perf_counter

import numpy as np

from .exact_shooting import EXACT_OPTIONS
from .fossen_6dof import Fossen6DOFParameters
from .sail_jepa_nmpc_kernel import (
    ATTITUDE_LIMIT, DEFAULT_COMPILED, PHYSICAL_PARAMS, _tag, quadratic_features,
)
from .sail_jepa_nmpc_kernel_revised import SailJEPANMPCKernel


ITERATION_LIMIT = "Maximum_Iterations_Exceeded"


class GridFirstKernel(SailJEPANMPCKernel):
    """Keep the original primal grid seed and change only IPOPT's policy.

    Optional truncation acceptance retains the raw unsuccessful IPOPT status.
    Its action must satisfy the independently reevaluated constraints and be
    no worse than the safe grid incumbent, including adaptive refinement when
    requested. IPOPT multipliers are not carried between receding cycles.
    """

    def __init__(self, directory=DEFAULT_COMPILED, *, hybrid=True, max_iter=20, accept_truncated=False):
        import casadi as ca

        if not isinstance(max_iter, int) or isinstance(max_iter, bool) or max_iter < 1:
            raise ValueError("IPOPT iteration budget must be a positive integer")
        directory = Path(directory).resolve()
        tag = _tag(hybrid)
        options = dict(EXACT_OPTIONS)
        options["ipopt.max_iter"] = max_iter
        self.max_iter = max_iter
        self.accept_truncated = bool(accept_truncated)
        self.parameters = Fossen6DOFParameters()
        self.lower, self.upper = np.radians([-15., -15.]), np.radians([15., 15.])
        self.slew = np.radians([7.5, 5.])
        self.solver = ca.nlpsol("sail_jepa_grid_first", "ipopt", str(directory / f"{tag}_solver.so"), options)
        self.rollout = ca.external("sail_jepa_rollout", str(directory / f"{tag}_rollout.so"))
        self.grid_rollout = self.rollout.map(9)
        self.last_diagnostics = {}

    def _checked_trial(self, command, params, lower, upper, path_safe, *, strict=False):
        if command.shape != (2,) or not np.isfinite(command).all():
            return None, "nonfinite_command"
        if np.any(command < lower - 1e-7) or np.any(command > upper + 1e-7):
            return None, "actuator_bounds"
        command = np.clip(command, lower, upper)
        predicted, score = self.rollout(command, params)
        predicted, score = np.asarray(predicted), float(score)
        if not np.isfinite(predicted).all() or not np.isfinite(score):
            return None, "nonfinite_rollout"
        tolerance = 0.0 if strict else 1e-7
        if np.max(np.abs(predicted[3:5, 1:])) > ATTITUDE_LIMIT + tolerance:
            return None, "attitude"
        if path_safe is not None and not path_safe(predicted[:2].T):
            return None, "chart"
        return (command, predicted, score), None

    def _refined_incumbent(self, incumbent, commands, params, lower, upper, path_safe, diagnostic):
        action, _, cost = incumbent
        spacing = (upper - lower) / 4
        nearby = np.clip(action + np.array(list(product((-1., 0., 1.), repeat=2))) * spacing, lower, upper)
        new = np.unique(nearby, axis=0)
        unseen = ~np.isclose(new[:, None, :], commands[None, :, :], rtol=0., atol=1e-12).all(axis=2).any(axis=1)
        new = new[unseen]
        diagnostic["adaptive_grid_commands"] = len(new)
        if len(new):
            paths, costs, valid, rejection = self.screen_commands(new, params, path_safe)
            diagnostic["adaptive_grid_rejections"] = rejection
            diagnostic["adaptive_grid_feasible_commands"] = int(valid.sum())
            if valid.any():
                best = int(np.argmin(np.where(valid, costs, np.inf)))
                if costs[best] < cost - 1e-9:
                    diagnostic["adaptive_grid_selected"] = True
                    return new[best].copy(), paths[best].copy(), float(costs[best])
        return incumbent

    def choose(self, state, forcing, anchor, direction, previous, coefficients=None, *, path_safe=None,
               mode="nmpc", command_bounds=None, grid_commands=None, screened_grid=None, refine_grid=False):
        if mode not in ("nmpc", "grid"):
            raise ValueError("Unknown shooting mode")
        began = perf_counter()
        self.last_diagnostics = {}
        params, lower, upper = self.pack_parameters(
            state, forcing, anchor, direction, previous, coefficients, command_bounds=command_bounds,
        )
        center, width = params[-4:-2], params[-2:]
        coeff = params[PHYSICAL_PARAMS:PHYSICAL_PARAMS + 6]
        if grid_commands is None:
            commands = np.array(list(product(*zip(lower, np.clip(previous, lower, upper), upper))))
        else:
            commands = np.asarray(grid_commands, dtype=float)
            if (commands.shape != (9, 2) or not np.isfinite(commands).all()
                    or (commands < lower - 1e-10).any() or (commands > upper + 1e-10).any()):
                raise ValueError("Nine finite seed commands inside the trust region are required")
        if screened_grid is None:
            paths, costs, valid, rejection = self.screen_commands(commands, params, path_safe)
        else:
            paths, physical_cost, valid, rejection = screened_grid
            costs = physical_cost + quadratic_features((commands - center) / width) @ coeff
            valid = valid & np.isfinite(costs)
        if not valid.any():
            raise RuntimeError("No finite feasible grid command")
        best = int(np.argmin(np.where(valid, costs, np.inf)))
        incumbent = commands[best].copy(), paths[best].copy(), float(costs[best])
        action, path, cost = incumbent
        policy = "verify_truncated_trial" if self.accept_truncated else "require_ipopt_success"
        diagnostic = dict(
            backend="compiled_sail_jepa_single_shooting", status="grid", fallback=False, iterations=0,
            solver_success=None, ipopt_candidate_accepted=False, trial_rejection=None, grid_cost=cost,
            feasible_grid_commands=int(valid.sum()), grid_rejections=rejection,
            adaptive_grid_commands=0, adaptive_grid_selected=False,
            ipopt_iteration_budget=self.max_iter, iteration_policy=policy,
            ipopt_return_status=None, iteration_limit_reached=False, truncated_trial_accepted=False,
            raw_trial_grid_cost_delta=None, trial_grid_cost_delta=None,
            ipopt_wall_seconds=0.0, trial_verification_seconds=0.0,
        )
        pending_truncated = None
        if mode == "nmpc":
            solved_at = perf_counter()
            try:
                result = self.solver(x0=action, p=params, lbx=lower, ubx=upper,
                                     lbg=-ATTITUDE_LIMIT, ubg=ATTITUDE_LIMIT)
                stats = self.solver.stats()
            except RuntimeError as error:
                diagnostic.update(status="solver_exception", ipopt_return_status="solver_exception",
                                  fallback=True, trial_rejection="solver_exception", error=str(error),
                                  ipopt_wall_seconds=perf_counter() - solved_at)
            else:
                raw_status = stats["return_status"]
                iteration_limit = raw_status == ITERATION_LIMIT
                converged = bool(stats["success"]) and not iteration_limit
                diagnostic.update(
                    status=raw_status, ipopt_return_status=raw_status, solver_success=converged,
                    iterations=stats["iter_count"], iteration_limit_reached=iteration_limit,
                    fallback=True, ipopt_wall_seconds=perf_counter() - solved_at,
                )
                if "f" in result and np.isfinite(float(result["f"])):
                    diagnostic["raw_trial_grid_cost_delta"] = float(result["f"]) - cost
                can_screen = converged or (iteration_limit and self.accept_truncated and path_safe is not None)
                if can_screen:
                    checked_at = perf_counter()
                    trial, reject = self._checked_trial(
                        np.asarray(result["x"]).ravel(), params, lower, upper, path_safe, strict=iteration_limit,
                    )
                    diagnostic["trial_verification_seconds"] += perf_counter() - checked_at
                    if trial is not None:
                        diagnostic["trial_grid_cost_delta"] = trial[2] - cost
                        if iteration_limit:
                            pending_truncated = trial
                        elif trial[2] <= cost + 1e-6:
                            action, path, cost = trial
                            diagnostic.update(ipopt_candidate_accepted=True, fallback=False)
                        else:
                            reject = "objective_above_grid"
                    if reject is not None and converged:
                        diagnostic["status"] = "grid_better_or_trial_infeasible"
                elif iteration_limit and self.accept_truncated:
                    reject = "truncated_chart_unavailable"
                else:
                    reject = "iteration_limit" if iteration_limit else "ipopt_status"
                diagnostic["trial_rejection"] = reject
        if refine_grid and diagnostic["fallback"]:
            action, path, cost = self._refined_incumbent(
                incumbent, commands, params, lower, upper, path_safe, diagnostic,
            )
        if pending_truncated is not None:
            checked_at = perf_counter()
            # Compare the actual compiled objective at both commands. This
            # excludes tiny ordering differences from assembling cached scores.
            _, incumbent_value = self.rollout(action, params)
            delta = pending_truncated[2] - float(incumbent_value)
            diagnostic["trial_grid_cost_delta"] = delta if np.isfinite(delta) else None
            if np.isfinite(delta) and delta <= 0.0:
                action, path, cost = pending_truncated
                diagnostic.update(
                    ipopt_candidate_accepted=True, truncated_trial_accepted=True,
                    adaptive_grid_selected=False, fallback=False,
                )
            else:
                diagnostic["trial_rejection"] = "objective_above_grid" if np.isfinite(delta) else "nonfinite_incumbent"
            diagnostic["trial_verification_seconds"] += perf_counter() - checked_at
        normalized = (action - center) / width
        learned = float(quadratic_features(normalized) @ coeff)
        diagnostic.update(
            seconds=perf_counter() - began, cost=cost, physical_cost=cost - learned,
            learned_cost=learned, normalized_command=normalized.tolist(),
        )
        self.last_diagnostics = diagnostic
        return action, path
