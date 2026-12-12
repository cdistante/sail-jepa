import unittest

import numpy as np
import torch

from tests import test_sail_jepa_nmpc_kernel
from tests.test_sail_jepa_model import observations
from world.jepa_dynamics_control import DissipativeNMPC
from world.sail_jepa import GaussianPrediction, SailJEPA, SailJEPAConfig
from world.sail_jepa_nmpc_kernel import DEFAULT_RESIDUAL
from world.sail_jepa_nmpc_kernel_revised import SailJEPANMPCKernel
from world.sail_jepa_nmpc_revised import (
    LOCAL_NODES, ForecastCostConfig, ForecastIntegratedNMPC, fit_local_objective,
    forecast_action_scores, forecast_fit_grid, forecast_hessian, quadratic_basis,
)


class RevisedForecastTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        torch.set_num_threads(1)
        self.kernel = SailJEPANMPCKernel()
        self.physical = DissipativeNMPC(DEFAULT_RESIDUAL.parent)
        self.config = ForecastCostConfig(variant='revised')

    def test_asymmetric_reachable_grid_and_shallow_bounds(self):
        previous = np.radians([14., -13.])
        full = forecast_fit_grid(self.kernel, previous, self.config)
        self.assertEqual(full.commands.shape, (9, 2))
        self.assertAlmostEqual(full.coordinates.min(), -1.)
        self.assertAlmostEqual(full.coordinates.max(), 1.)
        self.assertFalse(np.array_equal(full.coordinates, LOCAL_NODES))
        self.assertEqual(np.linalg.matrix_rank(quadratic_basis(full.coordinates)), 6)
        reference = full.center.copy()
        shallow = forecast_fit_grid(self.kernel, previous, self.config, reference=reference, shallow=True)
        np.testing.assert_allclose(shallow.upper - shallow.lower, .5 * (full.upper - full.lower), atol=1e-12)
        np.testing.assert_allclose(shallow.center, reference)
        limited = forecast_fit_grid(self.kernel, previous, self.config, reference=full.upper, shallow=True)
        self.assertTrue((limited.upper <= full.upper).all())
        self.assertTrue((limited.lower >= full.lower).all())
        self.assertTrue(((limited.upper - limited.lower) <= .5 * (full.upper - full.lower) + 1e-12).all())

    def test_psd_projection_and_dedicated_flap_penalty(self):
        values = quadratic_basis(LOCAL_NODES) @ np.array([3., 1., 0., -2., 4., 1.])
        coeff, _, stats = fit_local_objective(values, .12, variant='psd_only', return_details=True)
        self.assertLess(stats['raw_min_hessian_eigenvalue'], 0.)
        self.assertGreaterEqual(float(np.linalg.eigvalsh(forecast_hessian(coeff))[0]), -1e-12)
        self.assertLessEqual(float(abs(coeff).sum()), .12 + 1e-12)
        positive = quadratic_basis(LOCAL_NODES) @ np.array([0., .1, .2, .4, 0., 1.])
        without, _ = fit_local_objective(positive, 100., variant='revised', flap_regularization=0.)
        with_regularization, _ = fit_local_objective(positive, 100., variant='revised', flap_regularization=.8)
        self.assertLess(with_regularization[5], without[5])
        self.assertAlmostEqual(with_regularization[3], without[3])

    def test_revised_score_penalizes_roll_exceedance_and_rewards_efficiency(self):
        class Fixture(torch.nn.Module):
            @staticmethod
            def dynamics(latent, actions):
                return actions

            @staticmethod
            def physics_distribution(actions):
                state = torch.zeros((*actions.shape[:2], 13))
                state[..., 6] = 1.
                state[..., 3] = actions[..., 0] * np.radians(25)
                state[..., 7] = .5 + .4 * actions[..., 1]
                state[..., 10] = .1 * actions[..., 0]
                return GaussianPrediction(state, torch.zeros_like(state))

        packet = observations(1)
        packet.telemetry[0, -1, [5, 6, 7, 8, 17, 18, 19]] = torch.tensor([0., 1., .5, 0., 1. / 3., 0., 1.])
        commands = np.radians([[0., 0.], [15., 0.], [0., 15.]])
        values, _, _, components = forecast_action_scores(Fixture(), torch.zeros(1, 128), commands, [1., 0.],
                                                           self.config, observation=packet, return_components=True)
        self.assertEqual(components['roll_energy'][0], 0.)
        self.assertGreater(components['roll_energy'][1], 0.)
        self.assertGreater(values[1], values[0])
        self.assertGreater(components['stw_aws'][2], components['stw_aws'][0])
        self.assertLess(values[2], values[0])

    def test_strict_recovery_and_stale_latch_shallow_activation(self):
        model = SailJEPA(SailJEPAConfig())
        control = ForecastIntegratedNMPC(model, self.physical, self.kernel, self.config)
        packet = observations(1)
        case = test_sail_jepa_nmpc_kernel.SailJEPANMPCKernelTests.inputs()
        reference, _ = self.physical.choose(*case)
        action, _ = control.choose(packet, *case, elapsed=100., path_safe=lambda path: True, depth_m=12.,
                                   coverage_recovery=True, coverage_model_recovery=True, coverage_clearance_m=1000.)
        np.testing.assert_allclose(action, reference, atol=1e-12)
        self.assertEqual(control.last_diagnostics['forecast_reason'], 'coverage_recovery')
        checked = []

        def chart(path):
            checked.append(path)
            return True

        action, _ = control.choose(packet, *case, elapsed=100., path_safe=chart, depth_m=12., coastal_recovery=True,
                                   coverage_model_recovery=True, coverage_clearance_m=800.)
        diagnostic = control.last_diagnostics
        self.assertTrue(diagnostic['stale_coverage_model_latch_ignored'])
        self.assertTrue(diagnostic['forecast_active'], diagnostic)
        self.assertTrue(diagnostic['shallow_forecast_grid'])
        self.assertEqual(diagnostic['fit_grid_feasible_samples'], 9)
        self.assertGreaterEqual(len(checked), 10)
        lower, upper = np.radians(diagnostic['fit_grid_bounds_deg'])
        self.assertTrue((action >= lower - 1e-12).all() and (action <= upper + 1e-12).all())


if __name__ == '__main__':
    unittest.main()
