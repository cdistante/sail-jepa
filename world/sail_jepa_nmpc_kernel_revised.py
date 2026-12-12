"""Bounded forecast-aware shooting using the original compiled Fossen graph."""

from __future__ import annotations

from itertools import product
from time import perf_counter

import numpy as np

from .sail_jepa_nmpc_kernel import (
    ATTITUDE_LIMIT, PHYSICAL_PARAMS, SailJEPANMPCKernel as OriginalKernel, quadratic_features,
)


class SailJEPANMPCKernel(OriginalKernel):
    def feasible_coordinates(self, previous, command_bounds=None):
        lower, upper, center, width = super().feasible_coordinates(previous)
        if command_bounds is None:
            return lower, upper, center, width
        lower = np.maximum(lower, command_bounds[0])
        upper = np.minimum(upper, command_bounds[1])
        if lower.shape != (2,) or upper.shape != (2,) or not np.isfinite([lower, upper]).all() or np.any(lower > upper):
            raise ValueError('Empty or invalid command trust region')
        center = (upper + lower) / 2
        width = np.where(upper - lower > 2e-12, (upper - lower) / 2, 1.)
        return lower, upper, center, width

    def pack_parameters(self, state, forcing, anchor, direction, previous, coefficients=None, *, command_bounds=None):
        params, lower, upper = super().pack_parameters(state, forcing, anchor, direction, previous, coefficients)
        if command_bounds is not None:
            lower, upper, center, width = self.feasible_coordinates(previous, command_bounds)
            params[-4:] = np.r_[center, width]
        return params, lower, upper

    def screen_commands(self, commands, params, path_safe):
        commands = np.asarray(commands, dtype=float)
        count = len(commands)
        mapper = self.grid_rollout if count == 9 else self.rollout.map(count)
        paths_dm, costs_dm = mapper(commands.T, np.repeat(params[:, None], count, axis=1))
        paths = np.asarray(paths_dm).reshape(14, count, 5).transpose(1, 0, 2)
        costs = np.asarray(costs_dm).reshape(-1)
        finite = np.isfinite(costs) & np.isfinite(paths).all(axis=(1, 2))
        attitude = finite & (np.max(np.abs(paths[:, 3:5]), axis=(1, 2)) <= ATTITUDE_LIMIT)
        valid = attitude.copy()
        if path_safe is not None:
            for idx in np.flatnonzero(attitude):
                valid[idx] = path_safe(paths[idx, :2].T)
        counts = dict(nonfinite=int(np.sum(~finite)), attitude=int(np.sum(finite & ~attitude)),
                      chart=int(np.sum(attitude & ~valid)))
        return paths, costs, valid, counts

    def choose(self, state, forcing, anchor, direction, previous, coefficients=None, *, path_safe=None,
               mode='nmpc', command_bounds=None, grid_commands=None, screened_grid=None, refine_grid=False):
        if mode not in ('nmpc', 'grid'):
            raise ValueError('Unknown shooting mode')
        began = perf_counter()
        self.last_diagnostics = {}
        params, lower, upper = self.pack_parameters(
            state, forcing, anchor, direction, previous, coefficients, command_bounds=command_bounds,
        )
        center, width = params[-4:-2], params[-2:]
        coeff = params[PHYSICAL_PARAMS:PHYSICAL_PARAMS + 6]
        if grid_commands is None:
            middle = np.clip(previous, lower, upper)
            commands = np.array(list(product(*zip(lower, middle, upper))))
        else:
            commands = np.asarray(grid_commands, dtype=float)
            if (commands.shape != (9, 2) or not np.isfinite(commands).all()
                    or (commands < lower - 1e-10).any() or (commands > upper + 1e-10).any()):
                raise ValueError('Nine finite seed commands inside the trust region are required')
        if screened_grid is None:
            paths, costs, valid, rejection = self.screen_commands(commands, params, path_safe)
        else:
            paths, physical_cost, valid, rejection = screened_grid
            costs = physical_cost + quadratic_features((commands - center) / width) @ coeff
            valid = valid & np.isfinite(costs)
        if not valid.any():
            raise RuntimeError('No finite feasible grid command')
        index = int(np.argmin(np.where(valid, costs, np.inf)))
        action, path, cost = commands[index].copy(), paths[index].copy(), float(costs[index])
        diagnostic = dict(backend='compiled_sail_jepa_single_shooting', status='grid', fallback=False, iterations=0,
                          solver_success=None, ipopt_candidate_accepted=False, trial_rejection=None,
                          grid_cost=cost, feasible_grid_commands=int(valid.sum()), grid_rejections=rejection,
                          adaptive_grid_commands=0, adaptive_grid_selected=False)
        if mode == 'nmpc':
            try:
                result = self.solver(x0=action, p=params, lbx=lower, ubx=upper,
                                     lbg=-ATTITUDE_LIMIT, ubg=ATTITUDE_LIMIT)
                stats = self.solver.stats()
                candidate = np.asarray(result['x']).ravel()
                diagnostic.update(status=stats['return_status'], iterations=stats['iter_count'],
                                  solver_success=bool(stats['success']))
                reject = None
                if not stats['success']:
                    reject = 'ipopt_status'
                elif not np.isfinite(candidate).all():
                    reject = 'nonfinite_command'
                elif np.any(candidate < lower - 1e-7) or np.any(candidate > upper + 1e-7):
                    reject = 'actuator_bounds'
                else:
                    candidate = np.clip(candidate, lower, upper)
                    predicted, score = self.rollout(candidate, params)
                    predicted, score = np.asarray(predicted), float(score)
                    if not np.isfinite(predicted).all() or not np.isfinite(score):
                        reject = 'nonfinite_rollout'
                    elif np.max(np.abs(predicted[3:5, 1:])) > ATTITUDE_LIMIT + 1e-7:
                        reject = 'attitude'
                    elif path_safe is not None and not path_safe(predicted[:2].T):
                        reject = 'chart'
                    elif score > cost + 1e-6:
                        reject = 'objective_above_grid'
                    else:
                        action, path, cost = candidate, predicted, score
                        diagnostic['ipopt_candidate_accepted'] = True
                    if reject is not None:
                        diagnostic['status'] = 'grid_better_or_trial_infeasible'
                diagnostic.update(trial_rejection=reject, fallback=reject is not None)
            except RuntimeError as error:
                diagnostic.update(status='solver_exception', fallback=True, trial_rejection='solver_exception', error=str(error))
        if refine_grid and diagnostic['fallback']:
            # One local half-spacing refinement around the best safe seed.
            spacing = (upper - lower) / 4
            nearby = np.clip(action + np.array(list(product((-1., 0., 1.), repeat=2))) * spacing, lower, upper)
            new = np.unique(nearby, axis=0)
            unseen = ~np.isclose(new[:, None, :], commands[None, :, :], rtol=0., atol=1e-12).all(axis=2).any(axis=1)
            new = new[unseen]
            diagnostic['adaptive_grid_commands'] = len(new)
            if len(new):
                new_paths, new_costs, new_valid, new_reject = self.screen_commands(new, params, path_safe)
                diagnostic['adaptive_grid_rejections'] = new_reject
                diagnostic['adaptive_grid_feasible_commands'] = int(new_valid.sum())
                if new_valid.any():
                    best = int(np.argmin(np.where(new_valid, new_costs, np.inf)))
                    if new_costs[best] < cost - 1e-9:
                        action, path, cost = new[best].copy(), new_paths[best].copy(), float(new_costs[best])
                        diagnostic['adaptive_grid_selected'] = True
        normalized = (action - center) / width
        learned = float(quadratic_features(normalized) @ coeff)
        diagnostic.update(seconds=perf_counter() - began, cost=cost, physical_cost=cost - learned,
                          learned_cost=learned, normalized_command=normalized.tolist())
        self.last_diagnostics = diagnostic
        return action, path
