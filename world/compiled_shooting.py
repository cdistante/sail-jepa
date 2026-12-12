"""Compiled held-command NMPC for long Fossen mission experiments.

Uses exactly CasadiNMPC's rollout/cost. Shooting states are eliminated by
substitution; the residual remains inside every dynamics transition. This is
single shooting, with attitude bounds retained at the same four nodes.
It is a new solver transcription, not a byte-identical continuation of IPOPT's
multiple-shooting iterations. All arms in a mission batch use this backend.
"""
from __future__ import annotations

import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
from time import perf_counter

import numpy as np

from .casadi_nmpc import CasadiNMPC
from .fossen_6dof import Fossen6DOFParameters


OPTIONS = {'ipopt.print_level': 0, 'print_time': False, 'ipopt.sb': 'yes',
           'ipopt.max_iter': 40, 'ipopt.tol': 1e-5, 'ipopt.acceptable_tol': 1e-4,
           'ipopt.hessian_approximation': 'limited-memory',
           'ipopt.max_cpu_time': 4., 'error_on_fail': False}


def build_libraries(directory, residual_path=None, *, hessian='limited-memory'):
    import casadi as ca
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    tag = 'kan' if residual_path else 'nominal'
    residual_path = Path(residual_path).resolve() if residual_path else None
    if hessian not in ('limited-memory', 'exact'):
        raise ValueError('Invalid Hessian mode')
    options = dict(OPTIONS, **{'ipopt.hessian_approximation': hessian})
    manifest = dict(casadi=ca.__version__, gcc='-O3 -fPIC -shared, no fast-math', hessian=hessian,
                    residual_sha256=hashlib.sha256(residual_path.read_bytes()).hexdigest() if residual_path else None,
                    sources={p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in
                             ('world/compiled_shooting.py', 'world/casadi_6dof.py', 'world/casadi_nmpc.py',
                              'world/fossen.py', 'world/fossen_6dof.py', 'config.py')})
    record = directory/f'{tag}_build.json'
    if record.exists() and json.loads(record.read_text()) == manifest:
        return
    model = CasadiNMPC(residual=ca.Function.load(str(residual_path)) if residual_path else None)
    action, parameters = ca.MX.sym('command', 2), ca.MX.sym('parameters', 34)
    trajectory, objective = model.rollout(action, parameters)
    solver = ca.nlpsol('condensed', 'ipopt', dict(x=action, p=parameters, f=objective,
                                               g=ca.vec(trajectory[3:5, 1:])), options)
    previous = Path.cwd()
    try:
        os.chdir(directory)
        solver.generate_dependencies(f'{tag}_solver.c')
        model.rollout.generate(f'{tag}_rollout.c')
        model.rollout.save(f'{tag}_reference.casadi')
    finally:
        os.chdir(previous)
    for kind in ('solver', 'rollout'):
        subprocess.run(['gcc', '-O3', '-fPIC', '-shared', str(directory/f'{tag}_{kind}.c'),
                        '-lm', '-o', str(directory/f'{tag}_{kind}.so')], check=True)
    record.write_text(json.dumps(manifest, indent=2)+'\n')


class CompiledShootingNMPC:
    def __init__(self, directory, *, hybrid=False):
        import casadi as ca
        directory = Path(directory).resolve()
        tag = 'kan' if hybrid else 'nominal'
        self.parameters = Fossen6DOFParameters()
        self.solver = ca.nlpsol('compiled_mission_nmpc', 'ipopt', str(directory/f'{tag}_solver.so'), OPTIONS)
        self.rollout = ca.external('shooting_rollout', str(directory/f'{tag}_rollout.so'))
        self.grid_rollout = self.rollout.map(9)
        self.lower, self.upper = np.radians([-15., -15.]), np.radians([15., 15.])
        self.slew = np.radians([7.5, 5.])
        self.last_diagnostics = {}

    def choose(self, state, forcing, anchor, direction, previous, *, mode='nmpc'):
        if mode not in ('nmpc', 'grid'):
            raise ValueError('Unknown shooting mode')
        began = perf_counter()
        previous = np.asarray(previous)
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm < 1e-10:
            raise ValueError('Invalid reference direction')
        parameters = np.r_[state, forcing, anchor, direction/norm, previous]
        if parameters.shape != (34,) or not np.isfinite(parameters).all():
            raise ValueError('Invalid mission prediction inputs')
        lo, hi = np.maximum(self.lower, previous-self.slew), np.minimum(self.upper, previous+self.slew)
        if np.any(lo > hi):
            raise ValueError('Infeasible actuator interval')
        mid = np.clip(previous, lo, hi)
        commands = np.array(list(product((lo[0], mid[0], hi[0]), (lo[1], mid[1], hi[1])))).T
        paths_dm, costs_dm = self.grid_rollout(commands, np.repeat(parameters[:, None], 9, axis=1))
        paths, costs = np.asarray(paths_dm), np.asarray(costs_dm).ravel()
        valid = np.array([np.isfinite(costs[j]) and np.isfinite(paths[:, 5*j:5*j+5]).all()
                          and np.max(np.abs(paths[3:5, 5*j:5*j+5])) <= np.pi/3 for j in range(9)])
        if not valid.any():
            raise RuntimeError('No finite feasible grid command')
        best = int(np.argmin(np.where(valid, costs, np.inf)))
        action, path, cost = commands[:, best].copy(), paths[:, 5*best:5*best+5].copy(), float(costs[best])
        diag = dict(backend='compiled_single_shooting', status='grid', fallback=False, iterations=0)
        if mode == 'nmpc':
            try:
                result = self.solver(x0=action, p=parameters, lbx=lo, ubx=hi, lbg=-np.pi/3, ubg=np.pi/3)
                stats = self.solver.stats()
                trial = np.asarray(result['x']).ravel()
                accepted = (stats['success'] and np.isfinite(trial).all()
                            and np.all(trial >= lo-1e-7) and np.all(trial <= hi+1e-7))
                diag.update(status=stats['return_status'], fallback=not accepted, iterations=stats['iter_count'])
                if accepted:
                    trial = np.clip(trial, lo, hi)
                    newpath, newcost = self.rollout(trial, parameters)
                    newpath, newcost = np.asarray(newpath), float(newcost)
                    if (np.isfinite(newpath).all() and np.isfinite(newcost) and newcost <= cost+1e-6
                            and np.max(np.abs(newpath[3:5, 1:])) <= np.pi/3+1e-7):
                        action, path, cost = trial, newpath, newcost
                    else:
                        diag.update(status='grid_better_or_trial_infeasible', fallback=True)
            except RuntimeError as error:
                diag.update(status='solver_exception', fallback=True, error=str(error))
        diag.update(seconds=perf_counter()-began, cost=cost)
        self.last_diagnostics = diag
        return action, path
