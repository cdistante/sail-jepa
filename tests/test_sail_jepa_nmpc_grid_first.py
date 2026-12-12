import unittest

import numpy as np

from tests import test_sail_jepa_nmpc_kernel
from world.sail_jepa_nmpc_kernel import ATTITUDE_LIMIT
from world.sail_jepa_nmpc_kernel_grid_first import GridFirstKernel, ITERATION_LIMIT
from world.sail_jepa_nmpc_kernel_revised import SailJEPANMPCKernel as FrozenKernel


class CappedSolver:
    def __init__(self, candidate, status=ITERATION_LIMIT):
        self.candidate = np.asarray(candidate, dtype=float)
        self.status = status
        self.seed = None

    def __call__(self, *, x0, **kwargs):
        self.seed = x0.copy()
        return {"x": self.candidate, "f": -99.0}

    def stats(self):
        return {"return_status": self.status, "success": False, "iter_count": 20}


class GridFirstTests(unittest.TestCase):
    def fixture(self, candidate, *, allow=True, status=ITERATION_LIMIT, attitude_violation=False):
        kernel = GridFirstKernel(max_iter=20, accept_truncated=allow)
        kernel.solver = CappedSolver(candidate, status)
        axes = np.linspace(0, 1, 5)

        def rollout(command, _):
            command = np.asarray(command)
            path = np.zeros((14, 5))
            path[0] = command[0] * axes
            if attitude_violation and np.allclose(command, candidate):
                path[3, -1] = ATTITUDE_LIMIT + .01
            return path, float((command[0] - .07) ** 2 + command[1] ** 2)

        def screen(commands, params, callback):
            paths, costs = zip(*(rollout(command, params) for command in commands))
            valid = np.array([callback(path[:2].T) if callback else True for path in paths])
            return np.stack(paths), np.array(costs), valid, {"chart": int((~valid).sum())}

        kernel.rollout = rollout
        kernel.screen_commands = screen
        return kernel

    def case(self):
        return test_sail_jepa_nmpc_kernel.SailJEPANMPCKernelTests.inputs(previous=(0, 0))

    def test_strict_warm_starts_from_grid_and_fallbacks_on_timeout(self):
        kernel = self.fixture([.07, 0], allow=False)
        grid, _ = kernel.choose(*self.case(), mode="grid")
        command, _ = kernel.choose(*self.case(), path_safe=lambda path: True)
        np.testing.assert_array_equal(kernel.solver.seed, grid)
        np.testing.assert_array_equal(command, grid)
        self.assertTrue(kernel.last_diagnostics["iteration_limit_reached"])
        self.assertTrue(kernel.last_diagnostics["fallback"])
        self.assertFalse(kernel.last_diagnostics["truncated_trial_accepted"])

    def test_verified_truncated_path_preserves_raw_ipopt_failure(self):
        kernel = self.fixture([.07, 0])
        command, _ = kernel.choose(*self.case(), path_safe=lambda path: True, refine_grid=True)
        diagnostic = kernel.last_diagnostics
        np.testing.assert_array_equal(command, [.07, 0])
        self.assertFalse(diagnostic["solver_success"])
        self.assertEqual(diagnostic["ipopt_return_status"], ITERATION_LIMIT)
        self.assertTrue(diagnostic["truncated_trial_accepted"])
        self.assertFalse(diagnostic["fallback"])
        self.assertLessEqual(diagnostic["trial_grid_cost_delta"], 0)

    def test_truncated_result_must_improve_actual_safe_incumbent(self):
        # Better than the coarse grid; worse than its safe adaptive refinement.
        kernel = self.fixture([.095, 0])
        _, _ = kernel.choose(*self.case(), path_safe=lambda path: True, refine_grid=True)
        diagnostic = kernel.last_diagnostics
        self.assertFalse(diagnostic["truncated_trial_accepted"])
        self.assertTrue(diagnostic["adaptive_grid_selected"])
        self.assertEqual(diagnostic["trial_rejection"], "objective_above_grid")
        self.assertGreater(diagnostic["trial_grid_cost_delta"], 0)
        self.assertLess(diagnostic["raw_trial_grid_cost_delta"], 0)

    def test_chart_attitude_and_ipopt_status_cannot_be_bypassed(self):
        fixtures = (
            (self.fixture([.07, 0]), None, "truncated_chart_unavailable"),
            (self.fixture([.07, 0]), lambda path: not np.isclose(path[-1, 0], .07), "chart"),
            (self.fixture([.07, 0], attitude_violation=True), lambda path: True, "attitude"),
            (self.fixture([.5, 0]), lambda path: True, "actuator_bounds"),
            (self.fixture([.07, 0], status="Restoration_Failed"), lambda path: True, "ipopt_status"),
        )
        for kernel, chart, reason in fixtures:
            with self.subTest(reason=reason):
                kernel.choose(*self.case(), path_safe=chart)
                self.assertEqual(kernel.last_diagnostics["trial_rejection"], reason)
                self.assertFalse(kernel.last_diagnostics["truncated_trial_accepted"])

    def test_40_iteration_path_matches_frozen_when_disabled(self):
        frozen, pilot = FrozenKernel(), GridFirstKernel(max_iter=40)
        instruments = (
            self.case(),
            test_sail_jepa_nmpc_kernel.SailJEPANMPCKernelTests.inputs(wind=(-2., 4.), previous=(14., -14.)),
            test_sail_jepa_nmpc_kernel.SailJEPANMPCKernelTests.inputs(wind=(-7., -4.), angles=(-.04, .03, -.8)),
        )
        for state in instruments:
            coeff = np.array([0., .013, -.004, .03, 0., .024])
            expected = frozen.choose(*state, coefficients=coeff, path_safe=lambda path: True, refine_grid=True)
            result = pilot.choose(*state, coefficients=coeff, path_safe=lambda path: True, refine_grid=True)
            for actual, target in zip(result, expected):
                np.testing.assert_array_equal(actual, target)
            for field in ("status", "iterations", "fallback", "cost"):
                self.assertEqual(pilot.last_diagnostics[field], frozen.last_diagnostics[field])


if __name__ == "__main__":
    unittest.main()
