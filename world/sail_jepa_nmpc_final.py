"""Combine the checked grid-first optimizer with calibrated physical heel trim."""

from __future__ import annotations

from dataclasses import asdict, dataclass
from time import perf_counter

import numpy as np

from .sail_jepa_heel_trim import HeelTrimConfig, PhysicalHeelTrim
from .sail_jepa_nmpc_kernel import DEFAULT_COMPILED, PHYSICAL_PARAMS, quadratic_features
from .sail_jepa_nmpc_kernel_grid_first import GridFirstKernel
from .sail_jepa_nmpc_revised import ForecastCostConfig, ForecastIntegratedNMPC


FINAL_MAX_ITER = 20
FINAL_ACCEPT_TRUNCATED = True
FINAL_HEEL_TRIM_CONFIG = HeelTrimConfig(heel_soft_limit_deg=10., max_positive_progress_loss_fraction=.05)
TRIM_RECOVERY_FLAGS = ('recovery', 'coastal_recovery', 'coverage_recovery', 'coverage_model_recovery', 'clearance_recovery')


@dataclass(frozen=True)
class FinalForecastCostConfig(ForecastCostConfig):
    variant: str = 'revised'
    roll_threshold_deg: float = 18.

    def __post_init__(self):
        super().__post_init__()
        if self.variant != 'revised' or self.roll_threshold_deg != 18.:
            raise ValueError('The final controller uses revised SAIL-JEPA with the 18 degree learned roll threshold')


def make_final_kernel(directory=DEFAULT_COMPILED):
    return GridFirstKernel(directory, max_iter=FINAL_MAX_ITER, accept_truncated=FINAL_ACCEPT_TRUNCATED)


def final_configuration():
    """JSON-serializable promoted defaults for a mission manifest."""
    return dict(
        forecast=asdict(FinalForecastCostConfig()), heel_trim=asdict(FINAL_HEEL_TRIM_CONFIG),
        optimizer=dict(max_iter=FINAL_MAX_ITER, accept_truncated=FINAL_ACCEPT_TRUNCATED,
                       iteration_policy='verify_truncated_trial'),
        heel_trim_requires_active_forecast=True, heel_trim_recovery_guards=list(TRIM_RECOVERY_FLAGS),
        heel_trim_objective='Flap-only heel reduction within 5% positive progress loss. Reevaluate the chosen command in the same augmented graph.',
    )


class FinalForecastIntegratedNMPC(ForecastIntegratedNMPC):
    """Use physical trim after a safe forecast solve and report the command's cost."""

    def __init__(self, model, physical, kernel, config=None):
        config = FinalForecastCostConfig() if config is None else config
        if config.variant != 'revised' or config.roll_threshold_deg != 18.:
            raise ValueError('The final controller requires revised SAIL-JEPA with the 18 degree learned roll threshold')
        if kernel.max_iter != FINAL_MAX_ITER or not kernel.accept_truncated:
            raise ValueError('The final controller requires the 20-iteration kernel with verified truncation')
        super().__init__(model, physical, kernel, config)
        self.heel_trim = PhysicalHeelTrim(physical, FINAL_HEEL_TRIM_CONFIG)

    def choose(self, observation, state, forcing, anchor, direction, previous, *, path_safe,
               clearance_recovery=False, **context):
        began = perf_counter()
        case = (state, forcing, anchor, direction, previous)
        command, path = super().choose(observation, *case, path_safe=path_safe, **context)
        diagnostics = self.last_diagnostics
        guards = [flag for flag in TRIM_RECOVERY_FLAGS if context.get(flag)]
        if clearance_recovery:
            guards.append('clearance_recovery')
        if not diagnostics['forecast_active'] or guards:
            reason = 'recovery_guard' if guards else 'forecast_inactive'
            diagnostics['heel_trim'] = dict(heel_trim_triggered=False, heel_trim_applied=False,
                                            reason=reason, recovery_guards=guards)
            diagnostics.update(heel_trim_triggered=False, heel_trim_applied=False,
                               seconds=perf_counter() - began)
            return command, path

        bounds = np.radians(diagnostics['fit_grid_bounds_deg'])
        choice = self.heel_trim.apply(command, path, *case, path_safe=path_safe, command_bounds=bounds)
        trim = dict(choice.diagnostics)
        diagnostics['heel_trim'] = trim
        diagnostics['heel_trim_triggered'] = trim['heel_trim_triggered']
        diagnostics['heel_trim_applied'] = False
        if trim['heel_trim_applied']:
            # Use the same normalized reference as the forecast solver, which
            # packs an already normalized local course for single shooting.
            course = np.asarray(direction, dtype=float)
            normalized_case = (state, forcing, anchor, course / np.linalg.norm(course), previous)
            coeff = np.asarray(diagnostics['forecast_coefficients'], dtype=float)
            params, _, _ = self.kernel.pack_parameters(*normalized_case, coeff, command_bounds=bounds)
            pre_cost = float(self.kernel.rollout(command, params)[1])
            predicted, post_cost = self.kernel.rollout(choice.command, params)
            predicted, post_cost = np.asarray(predicted, dtype=float), float(post_cost)
            if not (np.isfinite(pre_cost) and np.isfinite(post_cost) and predicted.shape == choice.path.shape
                    and np.allclose(predicted, choice.path, atol=1e-10, rtol=1e-10)):
                # The calibrated path was already checked by the trim layer.
                # Preserve the selected safe seed/trial if verification disagrees.
                trim.update(heel_trim_applied=False, reason='compiled_rescore_mismatch',
                            rejected_flap_deg=float(np.degrees(choice.command[1])),
                            final_peak_heel_deg=trim['base_peak_heel_deg'],
                            final_heel_excess_deg_sq=trim['base_heel_excess_deg_sq'],
                            final_progress_m=trim['base_progress_m'], final_physical_cost=trim['base_physical_cost'])
            else:
                center, scale = params[-4:-2], params[-2:]
                coordinates = (choice.command - center) / scale
                learned = float(quadratic_features(coordinates) @ params[PHYSICAL_PARAMS:PHYSICAL_PARAMS + len(coeff)])
                diagnostics.update(heel_trim_applied=True, pre_trim_cost=pre_cost, post_trim_cost=post_cost,
                                   heel_trim_augmented_cost_delta=post_cost - pre_cost, cost=post_cost,
                                   physical_cost=post_cost - learned, forecast_cost=learned,
                                   learned_cost=learned, normalized_command=coordinates.tolist(),
                                   post_solver_action_source='physical_heel_trim')
                command, path = choice.command, choice.path
        diagnostics['seconds'] = perf_counter() - began
        return command, path
