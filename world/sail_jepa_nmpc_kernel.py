"""Compiled Fossen NMPC with a per-cycle quadratic forecast cost.

The two optimized variables are the held rudder/flap commands in radians.
The physical rollout, objective and attitude limits match the existing 20 s
single-shooting controller. Forecast coefficients are numerical parameters;
CasADi differentiates the complete objective and no neural callback runs in
IPOPT.
"""

from __future__ import annotations

import hashlib
from itertools import product
import json
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory
from time import perf_counter

import numpy as np

from .casadi_nmpc import CasadiNMPC
from .exact_shooting import EXACT_OPTIONS
from .fossen_6dof import Fossen6DOFParameters


DEFAULT_COMPILED = Path('runs/sail-jepa-nmpc-20261209/compiled')
DEFAULT_RESIDUAL = Path('runs/jepa-dynamics-weather-20261208/compiled/residual.casadi')
FORECAST_TERMS = ('constant', 'x', 'y', 'x_squared', 'x_y', 'y_squared')
PHYSICAL_PARAMS = 34
AUGMENTED_PARAMS = PHYSICAL_PARAMS + len(FORECAST_TERMS) + 4
ATTITUDE_LIMIT = np.pi / 3


def quadratic_features(commands):
    """Monomials for normalized commands whose last dimension is two."""
    values = np.asarray(commands, dtype=float)
    x, y = np.moveaxis(values, -1, 0)
    return np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)


def _digest(path):
    with Path(path).open('rb') as stream:
        return hashlib.file_digest(stream, 'sha256').hexdigest()


def _tag(hybrid):
    return 'sail_calibrated' if hybrid else 'sail_nominal'


def _prediction_graph(residual):
    import casadi as ca

    physical = CasadiNMPC(residual=residual).rollout
    command = ca.MX.sym('command', 2)
    parameters = ca.MX.sym('parameters', AUGMENTED_PARAMS)
    trajectory, physical_cost = physical(command, parameters[:PHYSICAL_PARAMS])
    coefficients = parameters[PHYSICAL_PARAMS:PHYSICAL_PARAMS + 6]
    centre, scale = parameters[-4:-2], parameters[-2:]
    normalized = (command - centre) / scale
    x, y = normalized[0], normalized[1]
    basis = ca.vertcat(1., x, y, x * x, x * y, y * y)
    forecast_cost = ca.dot(coefficients, basis)
    total = physical_cost + forecast_cost
    rollout = ca.Function('sail_jepa_rollout', [command, parameters], [trajectory, total])
    problem = dict(x=command, p=parameters, f=total, g=ca.vec(trajectory[3:5, 1:]))
    return rollout, problem


def build_libraries(directory=DEFAULT_COMPILED, residual_path=DEFAULT_RESIDUAL):
    """Build and record the forecast-aware rollout and exact IPOPT graph."""
    import casadi as ca

    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    tag = _tag(residual_path is not None)
    residual_path = Path(residual_path).resolve() if residual_path is not None else None
    source_paths = (Path(__file__), Path('world/compiled_shooting.py'), Path('world/exact_shooting.py'),
                    Path('world/casadi_6dof.py'), Path('world/casadi_nmpc.py'), Path('world/fossen.py'),
                    Path('world/fossen_6dof.py'), Path('config.py'))
    manifest = dict(casadi=ca.__version__, gcc='-O3 -fPIC -shared, no fast-math',
                    ipopt_hessian='exact', physical_horizon_seconds=20, nominal_grid_commands=9,
                    parameter_count=AUGMENTED_PARAMS, forecast_terms=FORECAST_TERMS,
                    residual_sha256=_digest(residual_path) if residual_path is not None else None,
                    sources={str(path): _digest(path) for path in source_paths})
    # JSON stores the ordered feature names as a list.
    manifest['forecast_terms'] = list(FORECAST_TERMS)
    record = directory / f'{tag}_build.json'
    libraries = [f'{tag}_{kind}.so' for kind in ('solver', 'rollout')]
    reference = f'{tag}_reference.casadi'
    if record.exists():
        existing = json.loads(record.read_text())
        artifacts = existing.pop('artifacts', {})
        if existing == manifest and all((directory / name).is_file() and _digest(directory / name) == artifacts.get(name)
                                        for name in (*libraries, reference)):
            return record
    residual = ca.Function.load(str(residual_path)) if residual_path is not None else None
    rollout, problem = _prediction_graph(residual)
    solver = ca.nlpsol('sail_jepa_condensed', 'ipopt', problem, EXACT_OPTIONS)
    with TemporaryDirectory(prefix=f'.{tag}-', dir=directory) as staging_name:
        staging = Path(staging_name)
        old_cwd = Path.cwd()
        try:
            os.chdir(staging)
            solver.generate_dependencies(f'{tag}_solver.c')
            rollout.generate(f'{tag}_rollout.c')
            rollout.save(reference)
        finally:
            os.chdir(old_cwd)
        for kind in ('solver', 'rollout'):
            subprocess.run(['gcc', '-O3', '-fPIC', '-shared', f'{tag}_{kind}.c', '-lm',
                            '-o', f'{tag}_{kind}.so'], cwd=staging, check=True)
        manifest['artifacts'] = {name: _digest(staging / name) for name in (*libraries, reference)}
        staged_record = staging / record.name
        staged_record.write_text(json.dumps(manifest, indent=2) + '\n')
        for filename in (*libraries, reference, f'{tag}_solver.c', f'{tag}_rollout.c', record.name):
            (staging / filename).replace(directory / filename)
    return record


class SailJEPANMPCKernel:
    """Exact-Hessian compiled shooting with the legacy nine-command fallback."""

    def __init__(self, directory=DEFAULT_COMPILED, *, hybrid=True):
        import casadi as ca

        directory = Path(directory).resolve()
        tag = _tag(hybrid)
        self.parameters = Fossen6DOFParameters()
        self.lower, self.upper = np.radians([-15., -15.]), np.radians([15., 15.])
        self.slew = np.radians([7.5, 5.])
        self.solver = ca.nlpsol('sail_jepa_cycle', 'ipopt', str(directory / f'{tag}_solver.so'), EXACT_OPTIONS)
        self.rollout = ca.external('sail_jepa_rollout', str(directory / f'{tag}_rollout.so'))
        self.grid_rollout = self.rollout.map(9)
        self.last_diagnostics = {}

    def feasible_coordinates(self, previous):
        """Return lower, upper, center and half-width for this command cycle."""
        previous = np.asarray(previous, dtype=float)
        if previous.shape != (2,) or not np.isfinite(previous).all():
            raise ValueError('Previous command must be a finite rudder/flap pair')
        lower = np.maximum(self.lower, previous - self.slew)
        upper = np.minimum(self.upper, previous + self.slew)
        if np.any(lower > upper):
            raise ValueError('Infeasible actuator interval')
        center = (upper + lower) / 2
        half_width = (upper - lower) / 2
        # A pinned actuator has normalized coordinate zero at its only feasible value.
        scale = np.where(half_width > 1e-12, half_width, 1.)
        return lower, upper, center, scale

    def pack_parameters(self, state, forcing, anchor, direction, previous, coefficients=None):
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if direction.shape != (2,) or not np.isfinite(norm) or norm < 1e-10:
            raise ValueError('Invalid reference direction')
        if coefficients is None:
            coefficients = np.zeros(len(FORECAST_TERMS))
        coefficients = np.asarray(coefficients, dtype=float)
        if coefficients.shape != (len(FORECAST_TERMS),) or not np.isfinite(coefficients).all():
            raise ValueError('Expected six finite quadratic forecast coefficients')
        physical = np.r_[state, forcing, anchor, direction / norm, previous]
        if physical.shape != (PHYSICAL_PARAMS,) or not np.isfinite(physical).all():
            raise ValueError('Invalid Fossen prediction state, forcing or reference')
        lower, upper, center, scale = self.feasible_coordinates(previous)
        return np.r_[physical, coefficients, center, scale], lower, upper

    def choose(self, state, forcing, anchor, direction, previous, coefficients=None, *, path_safe=None, mode='nmpc'):
        """Minimize the augmented cost subject to the existing attitude limits.

        Optional ``path_safe`` checks the predicted [node, north/east] points
        of grid and final candidates. A rejected IPOPT command leaves the best
        finite, feasible seed on the same augmented objective.
        """
        if mode not in ('nmpc', 'grid'):
            raise ValueError('Unknown shooting mode')
        began = perf_counter()
        self.last_diagnostics = {}
        parameters, lower, upper = self.pack_parameters(state, forcing, anchor, direction, previous, coefficients)
        middle = np.clip(previous, lower, upper)
        axes = zip(lower, middle, upper)
        commands = np.array(list(product(*axes)))
        paths_dm, costs_dm = self.grid_rollout(commands.T, np.repeat(parameters[:, None], len(commands), axis=1))
        paths = np.asarray(paths_dm).reshape(14, len(commands), 5).transpose(1, 0, 2)
        costs = np.asarray(costs_dm).reshape(-1)
        valid = np.isfinite(costs) & np.isfinite(paths).all(axis=(1, 2))
        valid &= np.max(np.abs(paths[:, 3:5, :]), axis=(1, 2)) <= ATTITUDE_LIMIT
        if path_safe is not None:
            for index in np.flatnonzero(valid):
                valid[index] = path_safe(paths[index, :2].T)
        if not valid.any():
            raise RuntimeError('No finite feasible grid command')
        best = int(np.argmin(np.where(valid, costs, np.inf)))
        action, path, cost = commands[best].copy(), paths[best].copy(), float(costs[best])
        diagnostics = dict(backend='compiled_sail_jepa_single_shooting', status='grid',
                           fallback=False, iterations=0, grid_cost=cost, feasible_grid_commands=int(valid.sum()))
        if mode == 'nmpc':
            try:
                result = self.solver(x0=action, p=parameters, lbx=lower, ubx=upper,
                                     lbg=-ATTITUDE_LIMIT, ubg=ATTITUDE_LIMIT)
                stats = self.solver.stats()
                candidate = np.asarray(result['x']).ravel()
                accepted = (stats['success'] and np.isfinite(candidate).all()
                            and np.all(candidate >= lower - 1e-7) and np.all(candidate <= upper + 1e-7))
                diagnostics.update(status=stats['return_status'], fallback=not accepted, iterations=stats['iter_count'])
                if accepted:
                    candidate = np.clip(candidate, lower, upper)
                    predicted, score = self.rollout(candidate, parameters)
                    predicted, score = np.asarray(predicted), float(score)
                    feasible = (np.isfinite(predicted).all() and np.isfinite(score) and score <= cost + 1e-6
                                and np.max(np.abs(predicted[3:5, 1:])) <= ATTITUDE_LIMIT + 1e-7)
                    if feasible and (path_safe is None or path_safe(predicted[:2].T)):
                        action, path, cost = candidate, predicted, score
                    else:
                        diagnostics.update(status='grid_better_or_trial_infeasible', fallback=True)
            except RuntimeError as error:
                diagnostics.update(status='solver_exception', fallback=True, error=str(error))
        normalized = (action - parameters[-4:-2]) / parameters[-2:]
        learned = float(quadratic_features(normalized) @ parameters[PHYSICAL_PARAMS:PHYSICAL_PARAMS + 6])
        diagnostics.update(seconds=perf_counter() - began, cost=cost, physical_cost=cost - learned,
                           learned_cost=learned, normalized_command=normalized.tolist())
        self.last_diagnostics = diagnostics
        return action, path


if __name__ == '__main__':
    print(build_libraries())
