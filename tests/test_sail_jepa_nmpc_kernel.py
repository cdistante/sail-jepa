import unittest

import casadi as ca
import numpy as np

from world.exact_shooting import ExactShootingNMPC
from world.sail_jepa_nmpc_kernel import (
    DEFAULT_COMPILED, DEFAULT_RESIDUAL, PHYSICAL_PARAMS,
    SailJEPANMPCKernel, build_libraries, quadratic_features,
)


class SailJEPANMPCKernelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        build_libraries()
        cls.kernel = SailJEPANMPCKernel()
        cls.reference_directory = DEFAULT_RESIDUAL.parent
        cls.physical = ExactShootingNMPC(cls.reference_directory, hybrid=True)

    @staticmethod
    def inputs(wind=(4., -3.), angles=(.022, -.012, 1.15), previous=(1., -2.)):
        state = np.array([3., 2., .016, *angles, .68, -.045, .023, .017, .015, -.013, 0., -.02])
        forcing = np.r_[wind, [.04, -.03], np.zeros(9), np.radians(40.)]
        return state, forcing, np.array([0., .1]), np.array([.5, 1.]), np.radians(previous)

    def test_zero_coefficients_match_existing_physical_solver(self):
        cases = [self.inputs(), self.inputs(wind=(-2., 4.), previous=(14., -14.)),
                 self.inputs(wind=(-7., -4.), angles=(-.04, .03, -.8)),
                 self.inputs(wind=(0., 0.), angles=(0., 0., .1), previous=(0., 0.))]
        for case in cases:
            physical_action, physical_path = self.physical.choose(*case)
            action, path = self.kernel.choose(*case, coefficients=np.zeros(6))
            np.testing.assert_array_equal(action, physical_action)
            np.testing.assert_array_equal(path, physical_path)
            self.assertEqual(self.kernel.last_diagnostics['fallback'], self.physical.last_diagnostics['fallback'])
            self.assertEqual(self.kernel.last_diagnostics['cost'], self.physical.last_diagnostics['cost'])

    def test_augmented_gradient_hessian_and_rollout(self):
        case = self.inputs(previous=(13., -13.))
        coefficient = np.array([.5, .15, -.17, .4, .11, -.6])
        params, _, _ = self.kernel.pack_parameters(*case, coefficients=coefficient)
        center, width = params[-4:-2], params[-2:]
        normalized = np.array([.3, -.15])
        command = center + width * normalized
        learned_path, learned_value = self.kernel.rollout(command, params)
        base_path, base_value = self.physical.rollout(command, params[:PHYSICAL_PARAMS])
        np.testing.assert_array_equal(np.asarray(learned_path), np.asarray(base_path))
        self.assertAlmostEqual(float(learned_value - base_value), float(quadratic_features(normalized) @ coefficient))

        compiled_graph = ca.Function.load(str(DEFAULT_COMPILED / 'sail_calibrated_reference.casadi'))
        physical_graph = ca.Function.load(str(self.reference_directory / 'kan_reference.casadi'))
        action = ca.MX.sym('action', 2)
        residual = compiled_graph(action, ca.DM(params))[1] - physical_graph(action, ca.DM(params[:PHYSICAL_PARAMS]))[1]
        jacobian = ca.Function('forecast_cost_gradient', [action], [ca.gradient(residual, action)])
        hessian = ca.Function('forecast_cost_curvature', [action], [ca.hessian(residual, action)[0]])
        curvature = np.array([[2 * coefficient[3], coefficient[4]], [coefficient[4], 2 * coefficient[5]]])
        np.testing.assert_allclose(np.asarray(jacobian(command)).ravel(), (coefficient[1:3] + curvature @ normalized) / width)
        np.testing.assert_allclose(np.asarray(hessian(command)), curvature / np.outer(width, width))

    def test_smooth_forecast_cost_moves_optimum_beyond_grid(self):
        case = self.inputs()
        desired = np.array([.35, -.45])
        regularizer = 30.
        loss = regularizer * np.r_[desired @ desired, -2 * desired, [1., 0., 1.]]
        grid, _ = self.kernel.choose(*case, coefficients=loss, mode='grid')
        command, path = self.kernel.choose(*case, coefficients=loss)
        diagnostic = self.kernel.last_diagnostics
        self.assertFalse(diagnostic['fallback'])
        self.assertLess(diagnostic['cost'], diagnostic['grid_cost'])
        self.assertFalse(np.allclose(command, grid))
        np.testing.assert_allclose(diagnostic['normalized_command'], desired, atol=.08, rtol=0.)
        self.assertLessEqual(np.abs(path[3:5]).max(), np.pi / 3)

    def test_chart_mask_and_slew_bounds(self):
        case = self.inputs(previous=(-15., 15.))
        checked_paths = []

        def chart(points):
            checked_paths.append(points)
            return True

        command, _ = self.kernel.choose(*case, path_safe=chart)
        self.assertGreaterEqual(len(checked_paths), 9)
        self.assertTrue(all(path.shape == (5, 2) for path in checked_paths))
        lower, upper, center, width = self.kernel.feasible_coordinates(case[-1])
        np.testing.assert_allclose((lower - center) / width, -1.)
        np.testing.assert_allclose((upper - center) / width, 1.)
        self.assertTrue((lower <= command).all() and (command <= upper).all())
        with self.assertRaisesRegex(RuntimeError, 'No finite feasible grid command'):
            self.kernel.choose(*case, path_safe=lambda points: False)


if __name__ == '__main__':
    unittest.main()
