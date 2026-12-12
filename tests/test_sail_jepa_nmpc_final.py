"""Verify the final wrapper's control wiring and compiled cost attribution."""

import json
import unittest
from unittest.mock import patch

import numpy as np

from tests.test_sail_jepa_heel_trim import FixturePlant
from world.sail_jepa_nmpc_final import (
    FinalForecastCostConfig, FinalForecastIntegratedNMPC, final_configuration, make_final_kernel,
)
from world.sail_jepa_nmpc_kernel import quadratic_features
from world.sail_jepa_nmpc_revised import ForecastIntegratedNMPC


class Model:
    config = type('ModelConfig', (), dict(control_dt_seconds=5, low_steps=6))

    def eval(self):
        return self


class CheckedKernel:
    max_iter = 20
    accept_truncated = True

    def __init__(self, physical, *, mismatched_path=False):
        self.physical = physical
        self.mismatched_path = mismatched_path
        self.checked = []

    def pack_parameters(self, state, forcing, anchor, direction, previous, coefficients, *, command_bounds):
        lower, upper = command_bounds
        center, width = (lower + upper) / 2, (upper - lower) / 2
        return np.r_[state, forcing, anchor, direction, previous, coefficients, center, width], lower, upper

    def rollout(self, command, parameters):
        path, physical_cost = self.physical.rollout(command, parameters[:34])
        if self.mismatched_path:
            path[0, -1] += .02
        self.checked.append(command.copy())
        coordinates = (command - parameters[-4:-2]) / parameters[-2:]
        return path, physical_cost + float(quadratic_features(coordinates) @ parameters[34:40])


class FinalControllerTests(unittest.TestCase):
    def setUp(self):
        self.physical = FixturePlant(lambda flap: flap, lambda flap: 20 + .2 * (flap - 15))
        self.command = np.radians([4, 15])
        self.current = (np.zeros(14), np.zeros(14), np.zeros(2), [2., 0.], self.command.copy())
        self.coefficients = np.array([0., .08, .02, 0., 0., .03])
        self.bounds = np.radians([[-2., 10.], [8., 15.]])

    def selected(self, forecast_active=True):
        def result(wrapper, observation, *case, **context):
            path, _ = self.physical.rollout(self.command, None)
            wrapper.last_diagnostics = dict(forecast_active=forecast_active, cost=-10.,
                fit_grid_bounds_deg=np.degrees(self.bounds).tolist(), forecast_coefficients=self.coefficients.tolist(),
                truncated_trial_accepted=True, ipopt_candidate_accepted=True)
            return self.command.copy(), path
        return result

    def test_promoted_configuration_has_separate_thresholds(self):
        manifest = final_configuration()
        self.assertEqual(json.loads(json.dumps(manifest)), manifest)
        self.assertEqual(manifest['forecast']['roll_threshold_deg'], 18.)
        self.assertEqual(manifest['heel_trim']['heel_soft_limit_deg'], 10.)
        self.assertEqual(manifest['heel_trim']['max_positive_progress_loss_fraction'], .05)
        with patch('world.sail_jepa_nmpc_final.GridFirstKernel', return_value=object()) as kernel:
            make_final_kernel('library-dir')
            kernel.assert_called_once_with('library-dir', max_iter=20, accept_truncated=True)
        with self.assertRaises(ValueError):
            FinalForecastCostConfig(roll_threshold_deg=10.)

    def test_heel_trim_returns_and_rescores_the_actual_command(self):
        kernel = CheckedKernel(self.physical)
        wrapper = FinalForecastIntegratedNMPC(Model(), self.physical, kernel)
        with patch.object(ForecastIntegratedNMPC, 'choose', new=self.selected()):
            command, path = wrapper.choose(None, *self.current, path_safe=lambda p: True)
        diag = wrapper.last_diagnostics
        np.testing.assert_allclose(np.degrees(command), [4., 10.])
        self.assertTrue(diag['heel_trim_applied'])
        self.assertTrue(diag['truncated_trial_accepted'])
        self.assertEqual(diag['post_solver_action_source'], 'physical_heel_trim')
        self.assertEqual(diag['heel_trim']['progress_loss_budget_m'], 1.)
        self.assertAlmostEqual(path[0, -1], 19.)
        self.assertEqual(len(kernel.checked), 2)
        np.testing.assert_array_equal(kernel.checked[0], self.command)
        np.testing.assert_array_equal(kernel.checked[1], command)
        self.assertAlmostEqual(diag['cost'], diag['physical_cost'] + diag['learned_cost'])
        self.assertAlmostEqual(diag['physical_cost'], 10.)
        self.assertAlmostEqual(diag['heel_trim_augmented_cost_delta'], diag['cost'] - diag['pre_trim_cost'])

    def test_preserves_recovery_fallback_and_rejects_rescore_disagreement(self):
        kernel = CheckedKernel(self.physical, mismatched_path=True)
        wrapper = FinalForecastIntegratedNMPC(Model(), self.physical, kernel)
        with patch.object(ForecastIntegratedNMPC, 'choose', new=self.selected()):
            for flag in ('recovery', 'coastal_recovery', 'coverage_recovery', 'coverage_model_recovery', 'clearance_recovery'):
                command, _ = wrapper.choose(None, *self.current, path_safe=lambda p: True, **{flag: True})
                np.testing.assert_array_equal(command, self.command)
                self.assertEqual(wrapper.last_diagnostics['heel_trim']['recovery_guards'], [flag])
            self.assertEqual(kernel.checked, [])
            command, path = wrapper.choose(None, *self.current, path_safe=lambda p: True)
            np.testing.assert_array_equal(command, self.command)
            self.assertEqual(path[0, -1], 20.)
            self.assertFalse(wrapper.last_diagnostics['heel_trim_applied'])
            self.assertEqual(wrapper.last_diagnostics['heel_trim']['reason'], 'compiled_rescore_mismatch')
        with patch.object(ForecastIntegratedNMPC, 'choose', new=self.selected(False)):
            command, _ = wrapper.choose(None, *self.current, path_safe=lambda p: True)
            np.testing.assert_array_equal(command, self.command)
            self.assertEqual(wrapper.last_diagnostics['heel_trim']['reason'], 'forecast_inactive')


if __name__ == '__main__':
    unittest.main()
