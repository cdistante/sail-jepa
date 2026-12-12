"""Reachable, convex local SAIL-JEPA forecast costs for calibrated NMPC."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import product
from time import perf_counter
from typing import NamedTuple

import numpy as np
import torch

from . import sail_jepa_nmpc as legacy


LOCAL_NODES = legacy.LOCAL_NODES
quadratic_basis = legacy.quadratic_basis


@dataclass(frozen=True)
class ForecastCostConfig(legacy.ForecastCostConfig):
    variant: str = 'legacy'
    # Mild dimensionless ridge for the weakly identified pure flap curvature.
    flap_regularization: float = .015
    roll_energy_weight: float = .08
    roll_threshold_deg: float = 18.
    stw_aws_weight: float = .25
    shallow_depth_m: float = 15.
    coast_activation_clearance_m: float = 200.
    coverage_restore_clearance_m: float = 500.

    def __post_init__(self):
        if self.variant not in ('legacy', 'psd_only', 'revised'):
            raise ValueError(f'Unknown forecast experiment variant {self.variant!r}')
        values = (self.cost_limit, self.local_fit_limit, self.history_seconds, self.flap_regularization,
                  self.roll_energy_weight, self.roll_threshold_deg, self.stw_aws_weight, self.shallow_depth_m,
                  self.coast_activation_clearance_m,
                  self.coverage_restore_clearance_m, self.expected_motion_weight, self.confidence_weight)
        if not np.isfinite(values).all() or min(values) < 0 or self.roll_threshold_deg <= 0:
            raise ValueError('Forecast weights and thresholds must be finite and nonnegative')


class FitGrid(NamedTuple):
    lower: np.ndarray
    upper: np.ndarray
    center: np.ndarray
    scale: np.ndarray
    coordinates: np.ndarray
    commands: np.ndarray


def forecast_fit_grid(kernel, previous, config, *, reference=None, shallow=False, span_fraction=None):
    """Use each actuator's reachable interval and a distinct interior sample."""
    lower, upper, center, width = kernel.feasible_coordinates(previous)
    if shallow:
        if reference is None:
            raise ValueError('Shallow forecast fitting needs a chart-safe calibrated reference command')
        fraction = .5 if span_fraction is None else float(span_fraction)
        if not 0 < fraction <= .5:
            raise ValueError('Expected a positive shallow span fraction no larger than half')
        reference = np.clip(reference, lower, upper)
        span = fraction * (upper - lower) / 2
        left, right = np.maximum(lower, reference - span), np.minimum(upper, reference + span)
        lower, upper, center, width = kernel.feasible_coordinates(previous, (left, right))
    if config.variant == 'revised':
        pivot = previous if reference is None else reference
        # A clipped previous command can coincide with an endpoint. Keeping
        # the third point interior prevents the quadratic design losing rank.
        interior = np.clip((pivot - center) / width, -.65, .65)
        axes = [(-1., middle, 1.) if hi > lo + 1e-12 else (0., 0., 0.)
                for lo, hi, middle in zip(lower, upper, interior)]
        coordinates = np.array(list(product(*axes)))
    else:
        coordinates = LOCAL_NODES.copy()
    commands = np.clip(center + width * coordinates, lower, upper)
    return FitGrid(lower, upper, center, width, coordinates, commands)


def forecast_hessian(coefficients):
    return np.array([[2. * coefficients[3], coefficients[4]], [coefficients[4], 2. * coefficients[5]]])


def fit_local_objective(values, limit, *, coordinates=LOCAL_NODES, variant='legacy', flap_regularization=.015,
                        valid=None, return_details=False):
    """Fit, regularize Hff, and eigen-clip the learned correction in normalized units."""
    values, coordinates = np.asarray(values, dtype=float), np.asarray(coordinates, dtype=float)
    if values.shape != (9,) or coordinates.shape != (9, 2):
        raise ValueError('Nine forecast grid scores and command coordinates are required')
    if variant == 'legacy':
        coefficients, error = legacy.fit_local_objective(values, limit)
        eig = float(np.linalg.eigvalsh(forecast_hessian(coefficients))[0])
        raw, _ = legacy.fit_local_objective(values, float('inf'))
        details = dict(raw_min_hessian_eigenvalue=float(np.linalg.eigvalsh(forecast_hessian(raw))[0]),
                       deployed_min_hessian_eigenvalue=eig, samples=9, raw_fit_rmse=error,
                       cost_cap_applied=bool(abs(raw).sum() > limit), flap_curvature=float(2 * coefficients[5]))
        return (coefficients, error, details) if return_details else (coefficients, error)
    mask = np.ones(9, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    if mask.shape != (9,) or not np.isfinite(values[mask]).all() or not np.isfinite(coordinates[mask]).all():
        raise ValueError('The chart-safe forecast grid contains invalid scores')
    basis = quadratic_basis(coordinates[mask])
    if len(basis) < 6 or np.linalg.matrix_rank(basis) < 6:
        raise ValueError('Chart-safe forecast grid has insufficient independent samples')
    centered = values[mask] - values[mask].mean()
    if variant == 'revised':
        # Hff equals twice the coefficient of y² in the normalized coordinates.
        hff = np.zeros(6)
        hff[5] = 2. * np.sqrt(flap_regularization)
        coefficients = np.linalg.lstsq(np.vstack((basis, hff)), np.r_[centered, 0.], rcond=None)[0]
    elif variant == 'psd_only':
        coefficients = legacy.QUADRATIC_INVERSE @ centered if valid is None else np.linalg.lstsq(basis, centered, rcond=None)[0]
    else:
        raise ValueError(f'Unknown forecast experiment variant {variant!r}')
    raw_error = float(np.sqrt(np.mean((basis @ coefficients - centered)**2)))
    eigenvalues, vectors = np.linalg.eigh(forecast_hessian(coefficients))
    projected = (vectors * np.maximum(eigenvalues, 0.)) @ vectors.T
    coefficients[3:] = (projected[0, 0] / 2., projected[0, 1], projected[1, 1] / 2.)
    residual = basis @ coefficients - centered
    projected_error = float(np.sqrt(np.mean((residual - residual.mean())**2)))
    error = raw_error if variant == 'psd_only' else projected_error
    coefficients[0] = 0.
    norm = float(abs(coefficients).sum())
    if norm > limit:
        coefficients *= limit / norm
    details = dict(raw_min_hessian_eigenvalue=float(eigenvalues[0]),
                   deployed_min_hessian_eigenvalue=float(np.linalg.eigvalsh(forecast_hessian(coefficients))[0]),
                   samples=int(mask.sum()), raw_fit_rmse=raw_error, projected_fit_rmse=projected_error,
                   cost_cap_applied=norm > limit,
                   flap_curvature=float(2 * coefficients[5]))
    return (coefficients, error, details) if return_details else (coefficients, error)


def _stw_to_aws(physical_mean, observation):
    if observation is None:
        raise ValueError('Revised forecast scoring needs the causal STW/AWS/AWA observation')
    current = observation.telemetry[0, -1].to(physical_mean)
    aws = 15. * current[17]
    if not bool(torch.isfinite(current[[5, 6, 7, 8, 17, 18, 19]]).all()) or float(aws) <= 0.:
        return torch.zeros_like(physical_mean[..., 7])
    heading = torch.atan2(current[5], current[6])
    apparent_from = heading + torch.atan2(current[18], current[19])
    current_ne = torch.stack((heading.cos() * current[7] - heading.sin() * current[8],
                              heading.sin() * current[7] + heading.cos() * current[8]))
    wind_rel_water = current_ne - aws * torch.stack((apparent_from.cos(), apparent_from.sin()))
    future_heading = torch.atan2(physical_mean[..., 5], physical_mean[..., 6])
    u, v = physical_mean[..., 7], physical_mean[..., 8]
    future_ne = torch.stack((future_heading.cos() * u - future_heading.sin() * v,
                             future_heading.sin() * u + future_heading.cos() * v), dim=-1)
    future_aws = torch.linalg.vector_norm(wind_rel_water - future_ne, dim=-1).clamp_min(.5)
    return torch.hypot(u, v) / future_aws


@torch.inference_mode()
def forecast_action_scores(model, latent, commands, direction, config, *, observation=None, previous=None,
                          return_components=False):
    if config.variant != 'revised':
        values = legacy.forecast_action_scores(model, latent, commands, direction, config)
        return (*values, {}) if return_components else values
    actions = latent.new_tensor(commands / np.radians(15))[:, None, :].expand(-1, 4, -1)
    forecast = model.physics_distribution(model.dynamics(latent.expand(len(actions), -1), actions))
    mean, std = forecast.mean, forecast.std
    progress = 32 * (mean[:, -1, :2] @ latent.new_tensor(direction))
    motion_scale = latent.new_tensor([.5, np.radians(10), np.radians(3)])
    motion = ((mean[..., [2, 3, 4]] / motion_scale).square().mean(dim=(1, 2)) + 1e-10).sqrt()
    uncertainty = ((std[..., [2, 3, 4]] / motion_scale).square().mean(dim=(1, 2)) + 1e-10).sqrt()
    threshold = np.radians(config.roll_threshold_deg)
    roll_squared = (mean[..., 3].square() + std[..., 3].square()) / threshold**2
    rate_squared = (mean[..., 10].square() + std[..., 10].square()) / threshold**2
    # Normalize roll rate by the threshold angle per second. Excess energy
    # is charged once estimated RMS roll exceeds the angular threshold.
    roll_energy = torch.where(roll_squared > 1., roll_squared - 1. + rate_squared, 0.).mean(dim=1)
    efficiency = _stw_to_aws(mean, observation).mean(dim=1)
    score = (-.5 * progress + config.expected_motion_weight * motion + config.confidence_weight * uncertainty
             + config.roll_energy_weight * roll_energy - config.stw_aws_weight * efficiency)
    result = tuple(value.cpu().numpy() for value in (score, progress, uncertainty))
    if return_components:
        return (*result, dict(roll_energy=roll_energy.cpu().numpy(), stw_aws=efficiency.cpu().numpy()))
    return result


class ForecastIntegratedNMPC(legacy.ForecastIntegratedNMPC):
    """Keep the calibrated physical fallback and alter only the forecast objective."""

    def __init__(self, model, physical, kernel, config=None):
        super().__init__(model, physical, kernel, config or ForecastCostConfig())

    def choose(self, observation, state, forcing, anchor, direction, previous, *, elapsed, path_safe,
               recovery=False, depth_m=None, coverage_clearance_m=None, coastal_recovery=False,
               coverage_recovery=False, coverage_model_recovery=False, coastal_clearance_m=None):
        guarded = recovery or coastal_recovery or coverage_recovery or coverage_model_recovery
        if self.config.variant == 'legacy':
            return super().choose(observation, state, forcing, anchor, direction, previous,
                                  elapsed=elapsed, path_safe=path_safe, recovery=guarded)
        began = perf_counter()
        direction = np.asarray(direction, dtype=float)
        magnitude = np.linalg.norm(direction)
        if not np.isfinite(magnitude) or magnitude < 1e-10:
            raise ValueError('Invalid reference direction')
        direction = direction / magnitude
        case = (state, forcing, anchor, direction, previous)
        revised = self.config.variant == 'revised'
        shallow = bool(revised and depth_m is not None and np.isfinite(depth_m) and depth_m < self.config.shallow_depth_m)
        near_coast = bool(revised and (coastal_recovery or (
            coastal_clearance_m is not None and np.isfinite(coastal_clearance_m)
            and coastal_clearance_m < self.config.coast_activation_clearance_m
        )))
        adaptive = shallow or near_coast
        covered = (coverage_clearance_m is not None and not np.isnan(coverage_clearance_m)
                   and coverage_clearance_m >= self.config.coverage_restore_clearance_m)
        stale_latch_ignored = bool(revised and coverage_model_recovery and covered and not coverage_recovery and not recovery)
        saved_fallback = None
        fit_diagnostics = dict(forecast_variant=self.config.variant, shallow_forecast_grid=shallow,
                               coastal_forecast_grid=near_coast, adaptive_forecast_grid=adaptive,
                               stale_coverage_model_latch_ignored=stale_latch_ignored)

        def finish(result, solver_diagnostics, source, reason=None, coefficients=None, fit_error=None, progress=None, risk=None):
            active = coefficients is not None
            diagnostics = dict(solver_diagnostics)
            diagnostics.update(fit_diagnostics)
            diagnostics.update(source=source, forecast_active=active, forecast_reason=reason,
                               forecast_coefficients=coefficients.tolist() if active else None,
                               forecast_cost=diagnostics['learned_cost'] if active else 0., surrogate_fit_rmse=fit_error,
                               forecast_progress_span_m=progress, forecast_uncertainty_span=risk,
                               seconds=perf_counter() - began)
            self.last_diagnostics = diagnostics
            return result

        def find_fallback():
            nonlocal saved_fallback
            if saved_fallback is None:
                try:
                    result = self.physical.choose(*case)
                except RuntimeError as error:
                    if str(error) != 'No finite feasible grid command':
                        raise
                    result = None
                chart_grid = result is None or not path_safe(result[1][:2].T)
                if chart_grid:
                    result = self.kernel.choose(*case, path_safe=path_safe)
                solver_diagnostics = dict(self.kernel.last_diagnostics if chart_grid else self.physical.last_diagnostics)
                saved_fallback = result, solver_diagnostics, chart_grid
            return saved_fallback

        def fallback(reason, fit_error=None):
            result, solver_diagnostics, chart_grid = find_fallback()
            return finish(result, solver_diagnostics, 'calibrated_nmpc',
                          reason + ('_chart_grid' if chart_grid else ''), fit_error=fit_error)

        if revised:
            if recovery or coverage_recovery:
                return fallback('coverage_recovery')
            if coverage_model_recovery and not stale_latch_ignored:
                return fallback('coverage_model_recovery')
        elif guarded:
            return fallback('common_guidance_recovery')
        if elapsed < self.config.history_seconds:
            return fallback('causal_history_warmup')
        if observation.weather_available is not None and not bool(observation.weather_available[0]):
            return fallback('weather_unavailable')
        if observation.bathymetry_available is not None and not bool(observation.bathymetry_available[0]):
            return fallback('bathymetry_unavailable')

        reference = find_fallback()[0][0] if adaptive else None
        grid = forecast_fit_grid(self.kernel, previous, self.config, reference=reference, shallow=adaptive)
        bounds = (grid.lower, grid.upper) if adaptive else None
        screened = None
        valid = np.ones(9, dtype=bool)
        if revised:
            # First fit only commands that are physically finite, attitude-feasible
            # and chart-safe. Try one narrower shallow grid if rank is lost.
            for attempt in range(2 if adaptive else 1):
                params, _, _ = self.kernel.pack_parameters(*case, command_bounds=bounds)
                screened = self.kernel.screen_commands(grid.commands, params, path_safe)
                valid = screened[2]
                fit_diagnostics.update(fit_grid_chart_rejections=screened[3]['chart'],
                                       fit_grid_attitude_rejections=screened[3]['attitude'],
                                       fit_grid_nonfinite_rejections=screened[3]['nonfinite'],
                                       fit_grid_feasible_samples=int(valid.sum()), fit_grid_span_fraction=.5 / (2**attempt) if adaptive else 1.)
                if valid.sum() >= 6 and np.linalg.matrix_rank(quadratic_basis(grid.coordinates[valid])) == 6:
                    break
                if not adaptive or attempt:
                    return fallback('insufficient_chart_safe_forecast_samples')
                grid = forecast_fit_grid(self.kernel, previous, self.config, reference=reference,
                                         shallow=True, span_fraction=.25)
                bounds = (grid.lower, grid.upper)
        fit_diagnostics['fit_grid_bounds_deg'] = np.degrees(np.stack((grid.lower, grid.upper))).tolist()
        with torch.inference_mode():
            latent = self.model.encode(observation)
            values, progress, risk, components = forecast_action_scores(
                self.model, latent, grid.commands[valid], direction, self.config, observation=observation,
                return_components=True,
            )
        if not (np.isfinite(values).all() and np.isfinite(progress).all() and np.isfinite(risk).all()):
            return fallback('nonfinite_forecast')
        scores = np.zeros(9)
        scores[valid] = values
        coefficients, error, fit_metrics = fit_local_objective(
            scores, self.config.cost_limit, coordinates=grid.coordinates, variant=self.config.variant,
            flap_regularization=self.config.flap_regularization, valid=valid if revised else None, return_details=True,
        )
        fit_diagnostics.update(fit_metrics)
        fit_diagnostics.update(forecast_score_span=float(np.ptp(values)),
                               forecast_roll_energy_span=float(np.ptp(components['roll_energy'])) if components else None,
                               forecast_stw_aws_span=float(np.ptp(components['stw_aws'])) if components else None)
        if error > self.config.local_fit_limit:
            return fallback('local_forecast_fit', error)
        if np.max(abs(coefficients)) < 1e-7:
            return fallback('flat_forecast', error)
        try:
            result = self.kernel.choose(*case, coefficients, path_safe=path_safe, command_bounds=bounds,
                                        grid_commands=grid.commands if revised else None, screened_grid=screened, refine_grid=adaptive)
        except RuntimeError as exc:
            if str(exc) != 'No finite feasible grid command':
                raise
            return fallback('forecast_grid_infeasible', error)
        return finish(result, self.kernel.last_diagnostics, 'sail_jepa_nmpc', coefficients=coefficients,
                      fit_error=error, progress=float(np.ptp(progress)), risk=float(np.ptp(risk)))
