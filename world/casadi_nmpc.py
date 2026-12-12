"""Experimental multiple-shooting NMPC with an analytic grey-box predictor.

One held rudder/flap pair over four 5 s intervals matches the project's
held-command formulation. State equality constraints contain the residual.
This local-course objective has no chart/AIS constraints; the simulator adapter
and route benchmark must enforce/report their own environmental scope.
"""
from __future__ import annotations

from itertools import product
from time import perf_counter

import numpy as np

from .casadi_6dof import transition_function
from .fossen_6dof import Fossen6DOFParameters


class CasadiNMPC:
    def __init__(self, parameters=None, residual=None, *, stages=4, dt=5., max_iter=40,
                 hessian='limited-memory'):
        import casadi as ca
        if stages < 1 or dt <= 0 or max_iter < 1 or hessian not in ('exact', 'limited-memory'):
            raise ValueError('Invalid NMPC configuration')
        self.parameters = p = parameters or Fossen6DOFParameters()
        self.dt, self.stages = dt, stages
        self.transition = transition_function(p, residual, dt)
        self.slew = np.radians([7.5, 5.])
        self.lower = np.radians([max(-15., p.rudder_min), max(-20., p.flap_min)])
        self.upper = np.radians([min(15., p.rudder_max), min(20., p.flap_max)])
        # Parameters: initial state, forcing, reference line anchor/direction,
        # previous commanded rudder and applied flap.
        par = ca.MX.sym('parameters', 14+14+4+2)
        X = ca.MX.sym('X', 14, stages+1)
        U = ca.MX.sym('U', 2)
        constraints = [X[:, 0]-par[:14]]
        objective = .03*ca.sumsqr(U/self.upper)+.08*ca.sumsqr((U-par[-2:])/self.slew)
        direction, anchor = par[30:32], par[28:30]

        def state_cost(x, previous):
            cross = direction[0]*(x[1]-anchor[1])-direction[1]*(x[0]-anchor[0])
            course = 1-ca.cos(x[5])*direction[0]-ca.sin(x[5])*direction[1]
            progress = ca.dot(direction, x[:2]-previous[:2])
            excess_roll = ca.fmax(ca.fabs(x[3])-np.radians(10), 0)
            return (cross/20)**2+2*course-.5*progress+2*(excess_roll/np.radians(10))**2

        xs = par[:14]
        rollout_cost = .03*ca.sumsqr(U/self.upper)+.08*ca.sumsqr((U-par[-2:])/self.slew)
        rollout = [xs]
        for k in range(stages):
            # The analytic KAN correction is inside this dynamics equality.
            constraints.append(X[:, k+1]-self.transition(X[:, k], U, par[14:28]))
            objective += state_cost(X[:, k+1], X[:, k])
            xn = self.transition(xs, U, par[14:28])
            rollout_cost += state_cost(xn, xs)
            rollout.append(xn)
            xs = xn
        self.rollout = ca.Function('shooting_rollout', [U, par], [ca.horzcat(*rollout), rollout_cost])
        self.grid_rollout = self.rollout.map(9)
        self.solver = ca.nlpsol('greybox_nmpc', 'ipopt',
                               {'x': ca.vertcat(ca.vec(X), U), 'p': par, 'f': objective,
                                'g': ca.vertcat(*constraints)},
                               {'ipopt.print_level': 0, 'print_time': False, 'ipopt.sb': 'yes',
                                'ipopt.max_iter': max_iter, 'ipopt.tol': 1e-5,
                                'ipopt.acceptable_tol': 1e-4,
                                'ipopt.hessian_approximation': hessian,
                                'ipopt.max_cpu_time': 4.0, 'error_on_fail': False})
        n = 14*(stages+1)
        self.lbx, self.ubx = np.full(n+2, -np.inf), np.full(n+2, np.inf)
        for k in range(1, stages+1):
            # Stay away from the Euler singularity in all shooting nodes.
            self.lbx[k*14+3:k*14+5] = -np.radians(60)
            self.ubx[k*14+3:k*14+5] = np.radians(60)
        self.last_diagnostics = {}

    def choose(self, state, forcing, anchor, direction, previous, *, mode='nmpc'):
        """Solve or use a 3x3 bounded receding-horizon grid on the same cost."""
        if mode not in ('nmpc', 'grid'):
            raise ValueError('Expected nmpc or grid')
        began = perf_counter()
        state, previous = np.asarray(state, dtype=float), np.asarray(previous, dtype=float)
        direction = np.asarray(direction, dtype=float)
        if direction.shape != (2,) or not np.isfinite(direction).all() or np.linalg.norm(direction) < 1e-10:
            raise ValueError('Reference direction must be finite and nonzero')
        direction /= np.linalg.norm(direction)
        par = np.r_[state, forcing, anchor, direction, previous]
        if par.shape != (34,) or not np.isfinite(par).all():
            raise ValueError('Invalid NMPC state, forcing or reference')
        lo, hi = np.maximum(self.lower, previous-self.slew), np.minimum(self.upper, previous+self.slew)
        if np.any(lo > hi):
            raise ValueError('No feasible actuator interval')
        middle = np.clip(previous, lo, hi)
        commands = np.array(list(product((lo[0], middle[0], hi[0]), (lo[1], middle[1], hi[1])))).T
        paths_dm, costs_dm = self.grid_rollout(commands, np.repeat(par[:, None], 9, axis=1))
        paths, costs = np.asarray(paths_dm), np.asarray(costs_dm).reshape(-1)
        valid = np.isfinite(costs)
        for j in range(9):
            segment = paths[:, j*(self.stages+1):(j+1)*(self.stages+1)]
            valid[j] &= np.isfinite(segment).all() and np.max(np.abs(segment[3:5])) <= np.radians(60)
        if not valid.any():
            raise RuntimeError('No finite grid fallback inside attitude limits')
        idx = int(np.argmin(np.where(valid, costs, np.inf)))
        action, cost = commands[:, idx].copy(), costs[idx]
        path = paths[:, idx*(self.stages+1):(idx+1)*(self.stages+1)]
        diagnostics = dict(backend='casadi_ipopt' if mode == 'nmpc' else 'casadi_grid',
                           fallback=False, status='grid', iterations=0, equality_error=0.)
        if mode == 'nmpc':
            lower, upper = self.lbx.copy(), self.ubx.copy()
            lower[-2:], upper[-2:] = lo, hi
            solution = self.solver(x0=np.r_[path.T.reshape(-1), action], p=par,
                                   lbx=lower, ubx=upper, lbg=0., ubg=0.)
            stats = self.solver.stats()
            result = np.asarray(solution['x']).reshape(-1)
            error = float(np.max(np.abs(np.asarray(solution['g']))))
            good = (stats['success'] and np.isfinite(result).all() and error < 1e-4
                    and np.all(result >= lower-1e-7) and np.all(result <= upper+1e-7))
            diagnostics.update(status=stats['return_status'], iterations=stats['iter_count'],
                               equality_error=error if np.isfinite(error) else None, fallback=not good)
            if good:
                # Score a fresh rollout, independent of shooting-state feasibility.
                trial = np.clip(result[-2:], lo, hi)
                fresh_path, fresh_cost = self.rollout(trial, par)
                if np.isfinite(float(fresh_cost)) and float(fresh_cost) <= cost+1e-6:
                    action, path, cost = trial, np.asarray(fresh_path), float(fresh_cost)
                else:
                    diagnostics.update(fallback=True, status='grid_better_than_solver')
        diagnostics.update(seconds=perf_counter()-began, cost=float(cost))
        self.last_diagnostics = diagnostics
        return action, path
