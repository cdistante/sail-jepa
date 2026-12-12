"""Behavior of the optional Fossen heel trim layer."""

import unittest

import numpy as np

from world.sail_jepa_heel_trim import PhysicalHeelTrim


class FixturePlant:
    lower, upper = np.radians([-15, -15]), np.radians([15, 15])
    slew = np.radians([7.5, 5])

    def __init__(self, roll, progress, *, pitch=None):
        self.roll, self.progress, self.pitch = roll, progress, pitch
        self.calls = 0

    def rollout(self, command, parameters):
        self.calls += 1
        _, flap = np.degrees(command)
        path = np.zeros((14, 5))
        path[0] = np.linspace(0, self.progress(flap), 5)
        path[3, 1:] = np.radians(self.roll(flap))
        if self.pitch is not None:
            path[4, 1:] = np.radians(self.pitch(flap))
        return path, float(flap)


class HeelTrimTests(unittest.TestCase):
    def apply(self, physical, *, safe=lambda _: True, command_bounds=None):
        original = np.radians([4, 15])
        preliminary, _ = physical.rollout(original, None)
        result = PhysicalHeelTrim(physical).apply(
            original, preliminary, np.zeros(14), np.zeros(14), np.zeros(2), [1, 0], np.radians([4, 15]),
            path_safe=safe, command_bounds=command_bounds,
        )
        return original, result

    def test_selects_flap_only_with_progress_budget(self):
        physical = FixturePlant(lambda flap: flap, lambda flap: 20 + .2 * (flap - 15))
        original, result = self.apply(physical)
        self.assertEqual(result.command[0], original[0])
        self.assertAlmostEqual(np.degrees(result.command[1]), 10)
        self.assertTrue(result.diagnostics["heel_trim_applied"])
        self.assertAlmostEqual(result.diagnostics["final_progress_m"], 19)
        self.assertAlmostEqual(result.diagnostics["final_peak_heel_deg"], 10)
        self.assertAlmostEqual(result.diagnostics["final_physical_cost"], 10)

    def test_ignores_outside_chart_attitude_and_progress_candidates(self):
        physical = FixturePlant(lambda flap: flap, lambda flap: 20 + .55 * (flap - 15),
                                pitch=lambda flap: 65 if flap < 11 else 0)
        original, result = self.apply(physical, safe=lambda path: path[-1, 0] > 18)
        self.assertAlmostEqual(np.degrees(result.command[1]), 13.75)
        self.assertEqual(result.command[0], original[0])
        rejected = result.diagnostics["rejected_alternatives"]
        self.assertGreaterEqual(rejected["chart_or_attitude"], 1)
        self.assertGreaterEqual(rejected["progress_budget"], 1)

    def test_no_trim_below_threshold_or_if_negative_progress_worsens(self):
        calm = FixturePlant(lambda flap: 8, lambda flap: 20)
        original, result = self.apply(calm)
        np.testing.assert_array_equal(result.command, original)
        self.assertEqual(calm.calls, 1)
        self.assertEqual(result.diagnostics["reason"], "under_heel_threshold")
        adverse = FixturePlant(lambda flap: flap, lambda flap: -2 + .2 * (flap - 15))
        _, result = self.apply(adverse)
        self.assertFalse(result.diagnostics["heel_trim_applied"])
        self.assertEqual(result.diagnostics["progress_loss_budget_m"], 0)
        self.assertEqual(result.diagnostics["rejected_alternatives"]["progress_budget"], 4)

    def test_intersects_flap_trust_box_and_validates_geometry(self):
        physical = FixturePlant(lambda flap: flap, lambda _flap: 20)
        original, limited = self.apply(physical, command_bounds=np.radians([[2, 13.3], [8, 20]]))
        self.assertAlmostEqual(np.degrees(limited.command[1]), 13.3)
        self.assertEqual(limited.command[0], original[0])
        self.assertTrue(limited.diagnostics["trust_bounds_applied"])
        np.testing.assert_allclose(limited.diagnostics["command_bounds_deg"], [[2, 13.3], [8, 15]])
        for invalid in (
            np.radians([[2, 20], [8, 21]]),
            np.radians([[8, 13], [2, 15]]),
            np.radians([2, 13]),
            np.array([[0, np.nan], [1, 2]]),
        ):
            with self.subTest(invalid=invalid):
                with self.assertRaises(ValueError):
                    self.apply(physical, command_bounds=invalid)


if __name__ == "__main__":
    unittest.main()
