"""Experimental, phase-blind SAIL-JEPA v2 cost inside the calibrated NMPC.

Construct one V2NMPC per mission. Call prepare before shared guidance, choose
after guidance, and commit only after execution. No physical trim is used in
the matched comparison. A zero-cost arm follows the same grid and checks.
"""
from __future__ import annotations

from dataclasses import dataclass
import numpy as np
import torch

from .sail_jepa import ObservationBatch, ROUTE_FEATURES
from .sail_jepa_data import physics_features
from .sail_jepa_v2 import MAX_COMMAND, physical_motion_cost
from .sail_jepa_nmpc_final import FinalForecastCostConfig, make_final_kernel
from .sail_jepa_nmpc_revised import (fit_local_objective, forecast_hessian,
                                     forecast_fit_grid, quadratic_basis)
from .sail_v2_online import SlowContext, TacticalHint

CFG = FinalForecastCostConfig()


def bounded_correction(correction, coordinates, valid=None):
    """The learned term is a correction, never a second copy of the physical cost.

    Centre before smooth saturation. Reject even a full-rank fit when the
    residual *after* PSD projection and coefficient scaling is too large.
    Returns (coefficients, acceptance reason, centred fit RMSE).
    """
    values = np.asarray(correction, dtype=float)
    xy = np.asarray(coordinates, dtype=float)
    valid = np.ones(9, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    zero = np.zeros(6)
    if values.shape != (9,) or xy.shape != (9, 2) or valid.shape != (9,):
        raise ValueError('Expected a 3 by 3 correction grid, coordinates and validity mask')
    if not np.isfinite(values[valid]).all() or not np.isfinite(xy[valid]).all():
        return zero, 'nonfinite_forecast', None
    if valid.sum() < 6 or np.linalg.matrix_rank(quadratic_basis(xy[valid])) < 6:
        return zero, 'insufficient_safe_grid', None
    if np.max(abs(xy[valid])) > 1.00001:
        return zero, 'outside_grid', None
    centered = values[valid] - values[valid].mean()
    target = np.zeros(9)
    target[valid] = CFG.cost_limit * np.tanh(centered / CFG.cost_limit)
    beta, _ = fit_local_objective(target, CFG.cost_limit, coordinates=xy, variant='revised',
                                  flap_regularization=CFG.flap_regularization, valid=valid)
    residual = quadratic_basis(xy[valid]) @ beta - target[valid]
    error = float(np.std(residual))
    if (not np.isfinite(error) or not np.isfinite(beta).all() or abs(beta).sum() > CFG.cost_limit + 1.e-12
            or np.linalg.eigvalsh(forecast_hessian(beta))[0] < -1.e-10):
        return zero, 'invalid_projection', None
    if error > CFG.local_fit_limit:
        return zero, 'local_forecast_fit', error
    if np.max(abs(beta)) < 1.e-7:
        return zero, 'flat_forecast', error
    return beta, 'active', error


@torch.inference_mode()
def calibrate_tactical(model, validation_batch):
    """Empirical bearing hit rate on validation only, not a safety probability."""
    b = validation_batch
    model.eval()
    latent = model.encode(b.observation, b.imu)
    prediction = model.tactical(latent, b.route_context, b.tactical_horizon_s).subgoal[:, :2]
    true = b.tactical_subgoal[:, :2]
    similarity = torch.nn.functional.cosine_similarity(true, prediction)
    good = (similarity >= np.cos(np.pi / 4)) & (prediction.norm(dim=1) >= .01)
    result = {}
    for h in (300, 600, 900):
        valid = b.tactical_valid & (b.tactical_horizon_s == h) & (true.norm(dim=1) >= .01)
        n = int(valid.sum())
        result[h] = dict(groups=n, confidence=float(good[valid].float().mean()) if n >= 10 else 0.)
    return result


def _tensor(a):
    # Copy to keep the delayed context independent of mutable simulator buffers.
    return torch.tensor(np.asarray(a), dtype=torch.float32)[None]


@dataclass(frozen=True)
class _Inputs:
    obs: ObservationBatch
    imu: torch.Tensor
    route: torch.Tensor


def _packet(packet, imu, route):
    if packet is None or imu is None or route is None:
        return None
    arrays = (packet['telemetry'], packet['weather'], packet['bathymetry'], imu, route)
    shapes = ((16, 24), (9, 9, 9), (3, 9, 9), (150, 6), (ROUTE_FEATURES,))
    if any(np.shape(a) != shape or not np.isfinite(a).all() for a, shape in zip(arrays, shapes)):
        return None
    telemetry, weather, bathy, imu, route = map(_tensor, arrays)
    if not bool(weather[0, 8].ne(0).any()):
        return None
    obs = ObservationBatch(telemetry, weather, bathy, torch.zeros(1, 1, 8),
                           torch.zeros(1, 1, dtype=torch.bool), torch.tensor([True]),
                           torch.tensor([True]), torch.tensor([False]))
    return _Inputs(obs, imu, route)


def _predict(model, packet, case, actions, nominal, costs):
    state, _, anchor, direction, previous = case
    offset = state[:2] - anchor
    cross0 = direction[0]*offset[1] - direction[1]*offset[0]
    return model.predict(packet.obs, packet.imu, _tensor(actions)/MAX_COMMAND,
                         _tensor(nominal), _tensor(costs), packet.route, _tensor(direction),
                         _tensor(previous)/MAX_COMMAND, _tensor(cross0))


def _motion(mean, case):
    state, _, anchor, direction, _ = case
    offset = state[:2] - anchor
    cross0 = direction[0]*offset[1] - direction[1]*offset[0]
    return physical_motion_cost(mean, _tensor(direction), _tensor(cross0))


def _make_replay(kernel, model, packet, case):
    """Freeze the decision inputs. Later only the executed action sequence is supplied."""
    x0, forcing, anchor, direction, prev = case

    @torch.inference_mode()
    def replay(actions):
        state, previous = x0, prev
        stages = []
        for command in actions:
            params, _, _ = kernel.pack_parameters(state, forcing, anchor, direction, previous)
            path, _ = kernel.rollout(command, params)
            state = np.asarray(path)[:, 1].copy()
            stages.append(state)
            previous = command
        nominal = physics_features(np.stack(stages), x0[:2])[None]
        # The cost input only affects scores. Only the predicted state is read here.
        result = _predict(model, packet, case, actions[None], nominal, np.zeros(1))
        return result.mean[0, 0].cpu().numpy()
    return replay


class V2NMPC:
    """CPU deployment path with mandatory issue / solve / execute ordering."""

    def __init__(self, model=None, *, adapt=False, tactical_calibration=None, kernel=None):
        if model is None and (adapt or tactical_calibration):
            raise ValueError('Adaptation and tactical advice require a fitted predictor')
        if model is not None and (not bool(model.normalizers_fitted) or next(model.parameters()).device.type != 'cpu'):
            raise ValueError('Use a trained, CPU-resident predictor with frozen scales')
        self.model = model.eval() if model is not None else None
        self.ctx = SlowContext(tau_s=1200.) if adapt else None
        self.kernel = make_final_kernel() if kernel is None else kernel
        self.calibration = {int(h): float(v['confidence']) for h, v in (tactical_calibration or {}).items()
                            if int(h) in (300, 600, 900) and int(v['groups']) >= 10}
        self.last_diagnostics = {}
        self._phase = 'idle'
        self._time = None

    @torch.inference_mode()
    def prepare(self, packet, imu, route_context, t):
        if self._phase != 'idle' or not np.isfinite(t) or (self._time is not None and t <= self._time):
            raise ValueError('Commit each control before the next strictly later decision')
        self._time = float(t)
        self._inputs = None if t < CFG.history_seconds else _packet(packet, imu, route_context)
        self._pending = {}
        self._phase = 'prepared'
        if not self.calibration or self._inputs is None:
            return None
        h = max(self.calibration, key=lambda x: (self.calibration[x], -x))
        batch = self._inputs
        z = self.model.encode(batch.obs, batch.imu)
        target = self.model.tactical(z, batch.route, h).subgoal[0]
        return TacticalHint.from_subgoal(target, self.calibration[h], self._time, h)

    @torch.inference_mode()
    def choose(self, state, forcing, anchor, direction, previous, *, path_safe,
               depth_m=None, coastal_clearance_m=None, recovery=False):
        if self._phase != 'prepared' or not callable(path_safe):
            raise ValueError('prepare and a chart safety check are required')
        case = tuple(np.array(a, dtype=float, copy=True) for a in (state, forcing, anchor, direction, previous))
        x, forcing, anchor, direction, prev = case
        # Do not depend on correct sanitisation by the caller.
        x[[2, 8, 12]] = 0.
        forcing[4:10] = 0.
        if (not all(np.isfinite(a).all() for a in case) or np.linalg.norm(direction) < 1.e-10):
            raise ValueError('Invalid causal control state or navigation reference')
        direction /= np.linalg.norm(direction)
        self._x = x
        kernel = self.kernel
        result, diagnostics = None, {}
        reason = None
        if recovery:
            reason = 'common_guidance_recovery'
        elif self._time < CFG.history_seconds:
            reason = 'causal_history_warmup'
        elif self._inputs is None:
            reason = 'unavailable_inputs'
        elif depth_m is None or not np.isfinite(depth_m):
            reason = 'unavailable_depth'
        shallow = not reason and (depth_m < CFG.shallow_depth_m or
                                  (coastal_clearance_m is not None and
                                   coastal_clearance_m < CFG.coast_activation_clearance_m))
        if reason or shallow:
            result = kernel.choose(*case, path_safe=path_safe)
            diagnostics = dict(kernel.last_diagnostics)
        grid = None
        beta, error = np.zeros(6), None
        if not reason:
            reference = result[0] if shallow else None
            for fraction in ((.5, .25) if shallow else (1.,)):
                trial = forecast_fit_grid(kernel, prev, CFG, reference=reference, shallow=shallow,
                                          span_fraction=fraction)
                bounds = (trial.lower, trial.upper) if shallow else None
                params, _, _ = kernel.pack_parameters(*case, command_bounds=bounds)
                screened = kernel.screen_commands(trial.commands, params, path_safe)
                paths, costs, mask, _ = screened
                if mask.sum() >= 6 and np.linalg.matrix_rank(quadratic_basis(trial.coordinates[mask])) == 6:
                    grid = trial
                    break
            if grid is None:
                reason = 'insufficient_safe_grid'
        if grid is not None:
            if self.model is None:
                reason = 'physical_only'
            else:
                nominal = physics_features(paths[mask, :, 1:].transpose(0, 2, 1), x[:2])
                actions = np.repeat(grid.commands[mask, None], 4, axis=1)
                pred = _predict(self.model, self._inputs, case, actions, nominal, costs[mask])
                correction = pred.correction
                if self.ctx is not None:
                    correction = correction + (_motion(self.ctx.apply(pred.mean), case) - _motion(pred.mean, case))
                values = np.zeros(9)
                values[mask] = correction[0].cpu().numpy()
                beta, reason, error = bounded_correction(values, grid.coordinates, mask)
            # Same grid, constraints, warm start and solver budget even when beta is zero.
            result = kernel.choose(*case, beta, path_safe=path_safe, command_bounds=bounds,
                                   grid_commands=grid.commands, screened_grid=screened, refine_grid=bool(shallow))
            diagnostics = dict(kernel.last_diagnostics)
        if result is None:
            result = kernel.choose(*case, path_safe=path_safe)
            diagnostics = dict(kernel.last_diagnostics)
        control, path = result
        if not path_safe(path[:2].T):
            raise RuntimeError('No chart-safe command')
        if self.ctx is not None and grid is not None and reason != 'nonfinite_forecast':
            # Record an actual prospective prediction of the selected command, including
            # any IPOPT refinement. A retrospective replay is separately identified.
            plan = np.repeat(control[None], 4, axis=0)
            nominal = physics_features(path[:, 1:].T, x[:2])[None]
            held = _predict(self.model, self._inputs, case, plan[None], nominal, np.zeros(1))
            self._pending = dict(prediction=self.ctx.apply(held.mean[0, 0]), planned_actions=plan,
                                 replay_predictor=_make_replay(kernel, self.model, self._inputs, case))
        self.last_diagnostics = dict(diagnostics, forecast_reason=reason,
                                     forecast_active=reason == 'active', beta_l1=float(abs(beta).sum()),
                                     coefficients=beta.tolist(), post_cap_rmse=error, shallow_grid=bool(shallow))
        self._phase = 'selected'
        return control, path

    @torch.inference_mode()
    def commit(self, command):
        if self._phase != 'selected':
            raise ValueError('Choose and execute exactly one command before committing')
        info = {} if self.ctx is None else self.ctx.after_decision(
            self._time, self._x, command, **self._pending)
        self._pending = {}
        self._phase = 'idle'
        return info
