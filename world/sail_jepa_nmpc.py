"""Use causal SAIL-JEPA forecasts inside the calibrated IPOPT objective."""

from dataclasses import dataclass
from itertools import product
from time import perf_counter

import numpy as np
import torch


@dataclass(frozen=True)
class ForecastCostConfig:
    """Cost weights for the closed-loop integration experiment."""

    cost_limit: float = 0.12
    expected_motion_weight: float = 0.04
    confidence_weight: float = 0.10
    history_seconds: float = 75.0
    local_fit_limit: float = 0.02


LOCAL_NODES = np.array(list(product((-1.0, 0.0, 1.0), repeat=2)))


def quadratic_basis(coordinates):
    a = np.asarray(coordinates, dtype=float)
    x, y = a[..., 0], a[..., 1]
    return np.stack((np.ones_like(x), x, y, x * x, x * y, y * y), axis=-1)


QUADRATIC_INVERSE = np.linalg.pinv(quadratic_basis(LOCAL_NODES))


def fit_local_objective(values, limit):
    """Fit the candidate-dependent part. The constant term cannot affect the solve."""
    values = np.asarray(values, dtype=float)
    if values.shape != (9,) or not np.isfinite(values).all():
        raise ValueError("Nine finite forecast scores are required")
    centered = values - values.mean()
    coefficients = QUADRATIC_INVERSE @ centered
    fit_error = float(np.sqrt(np.mean((quadratic_basis(LOCAL_NODES) @ coefficients - centered) ** 2)))
    coefficients[0] = 0.0
    norm = float(np.sum(abs(coefficients)))
    if norm > limit:
        coefficients *= limit / norm
    return coefficients, fit_error


@torch.inference_mode()
def forecast_action_scores(model, latent, commands, direction, config):
    """Score progress and expected vertical/attitude variability over 20 seconds.

    The covariance contribution is a soft expected-squared-motion penalty.
    Closed-loop safety comes from the calibrated physics and chart, separate
    from this Gaussian diagnostic.
    """
    actions = latent.new_tensor(commands / np.radians(15))[:, None, :].expand(-1, 4, -1)
    prediction = model.dynamics(latent.expand(len(actions), -1), actions)
    physical = model.physics_distribution(prediction)
    progress = 32 * (physical.mean[:, -1, :2] @ latent.new_tensor(direction))
    # All candidates share the same current observation. Its decoded state
    # would add the same offset to every progress score and cancels in the fit.
    indices = [2, 3, 4]
    scale = latent.new_tensor([0.5, np.radians(10), np.radians(3)])
    mean = physical.mean[..., indices] / scale
    std = physical.std[..., indices] / scale
    motion = (mean.square().mean(dim=(1, 2)) + 1e-10).sqrt()
    uncertainty = (std.square().mean(dim=(1, 2)) + 1e-10).sqrt()
    score = (-0.5 * progress + config.expected_motion_weight * motion
             + config.confidence_weight * uncertainty)
    return score.cpu().numpy(), progress.cpu().numpy(), uncertainty.cpu().numpy()


class ForecastIntegratedNMPC:
    """Provide one bounded polynomial to IPOPT for the current observation."""

    def __init__(self, model, physical, kernel, config=None):
        self.model = model.eval()
        self.physical = physical
        self.kernel = kernel
        self.config = config or ForecastCostConfig()
        if model.config.control_dt_seconds != 5 or model.config.low_steps < 4:
            raise ValueError("Forecast integration requires four 5 s action predictions")
        self.last_diagnostics = {}

    def choose(self, observation, state, forcing, anchor, direction, previous, *,
               elapsed, path_safe, recovery=False):
        began = perf_counter()
        direction = np.asarray(direction, dtype=float)
        norm = np.linalg.norm(direction)
        if not np.isfinite(norm) or norm < 1e-10:
            raise ValueError("Invalid reference direction")
        direction = direction / norm

        def finish(physics, result, reason, active, coefficients=None, fit_error=None, progress=None, risk=None):
            command, _ = result
            diagnostics = dict(physics.last_diagnostics)
            if active:
                _, _, centre, scale = self.kernel.feasible_coordinates(previous)
                cost = float(quadratic_basis((command - centre) / scale) @ coefficients)
            else:
                cost = 0.0
            diagnostics.update(
                source="sail_jepa_nmpc" if active else "calibrated_nmpc", forecast_active=active,
                forecast_reason=reason, forecast_coefficients=coefficients.tolist() if active else None,
                forecast_cost=cost, surrogate_fit_rmse=fit_error,
                forecast_progress_span_m=progress, forecast_uncertainty_span=risk,
                seconds=perf_counter() - began,
            )
            self.last_diagnostics = diagnostics
            return result

        def baseline(reason, fit_error=None):
            result = self.physical.choose(state, forcing, anchor, direction, previous)
            if not path_safe(result[1][:2].T):
                # The kernel can check the same calibrated candidate grid against
                # the chart when the ordinary physical selection fails the check.
                zero = np.zeros(6)
                result = self.kernel.choose(state, forcing, anchor, direction, previous, zero, path_safe=path_safe)
                return finish(self.kernel, result, reason + "_chart_grid", False, fit_error=fit_error)
            return finish(self.physical, result, reason, False, fit_error=fit_error)

        if recovery:
            return baseline("common_guidance_recovery")
        if elapsed < self.config.history_seconds:
            return baseline("causal_history_warmup")
        if observation.weather_available is not None and not bool(observation.weather_available[0]):
            return baseline("weather_unavailable")
        if observation.bathymetry_available is not None and not bool(observation.bathymetry_available[0]):
            return baseline("bathymetry_unavailable")
        _, _, centre, scale = self.kernel.feasible_coordinates(previous)
        commands = centre[None] + scale[None] * LOCAL_NODES
        with torch.inference_mode():
            latent = self.model.encode(observation)
            scores, progress, risk = forecast_action_scores(self.model, latent, commands, direction, self.config)
        if not (np.isfinite(scores).all() and np.isfinite(progress).all() and np.isfinite(risk).all()):
            return baseline("nonfinite_forecast")
        coefficients, fit_error = fit_local_objective(scores, self.config.cost_limit)
        if fit_error > self.config.local_fit_limit:
            return baseline("local_forecast_fit")
        if np.max(abs(coefficients)) < 1e-7:
            return baseline("flat_forecast")
        try:
            result = self.kernel.choose(state, forcing, anchor, direction, previous, coefficients, path_safe=path_safe)
        except RuntimeError as exc:
            if str(exc) != "No finite feasible grid command":
                raise
            return baseline("forecast_grid_infeasible", fit_error)
        return finish(self.kernel, result, None, True, coefficients, fit_error,
                      float(np.ptp(progress)), float(np.ptp(risk)))
