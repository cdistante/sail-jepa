"""Verify that robustness cases perturb their specified channels and preserve timing."""

from dataclasses import replace
import math
import unittest

import numpy as np

from scripts.train_greybox_demo import demo_plant_parameters
from world.boat import BoatAction
from world.currents import Current
from world.fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics
from world.plant_mismatch import SCENARIOS, OnboardMismatch, _apparent, build_truth_plant, plant_forcing
from world.waves import Wave
from world.weather import Wind
from world.world import WorldObservation


class PlantMismatchTests(unittest.TestCase):
    def setUp(self):
        self.parameters = demo_plant_parameters()
        self.plant = Fossen6DOFSaildroneDynamics(self.parameters)
        self.boat = BoatState6DOF(40.0, 18.0, 60.0, 0.6, surge_speed=0.6, sway_speed=0.05)
        self.environment = WorldObservation(
            np.datetime64("2026-11-19T00:00:00"), self.boat,
            Wind(0.0, -6.0, 6.0, 0.0), Wave(0.6, 40.0, 6.0),
            Current(0.1, 0.0, 0.1, 90.0, 0.0), None, None, None, (),
        )

    def test_exact_nominal_and_signed_quadratic_load_increment(self):
        variant = SCENARIOS["nominal"]
        plant = build_truth_plant(self.parameters, variant)
        action = BoatAction(2.0, 4.0)
        self.assertEqual(self.plant.step(self.boat, action, self.environment, 5),
                         plant.step(self.boat, action, self.environment, 5))
        stressed = build_truth_plant(self.parameters, SCENARIOS["hydrodynamics"])
        self.assertEqual(stressed.parameters.surge_resistance_table, self.parameters.surge_resistance_table)
        self.assertAlmostEqual(stressed.parameters.quadratic_sway_damping / self.parameters.quadratic_sway_damping, 1.15)
        for surge in (-2.0, -0.5, 0, 0.5, 2.0):
            increase = stressed._surge_resistance(surge) - self.plant._surge_resistance(surge)
            self.assertAlmostEqual(increase, 0.20 * self.parameters.quadratic_surge_damping * surge * abs(surge))

    def test_roll_stability_scales_realized_damping_and_gm(self):
        for sign, value in (("plus", 1.15), ("minus", 0.85)):
            plant = build_truth_plant(self.parameters, SCENARIOS[f"stability_{sign}"])
            self.assertAlmostEqual(plant._roll_damping / self.plant._roll_damping, value)
            self.assertAlmostEqual(plant.parameters.roll_stiffness / self.parameters.roll_stiffness, value)
            self.assertEqual(plant.parameters.effective_inertia, self.parameters.effective_inertia)

    def test_aero_reduces_realized_cl_and_offsets_applied_trim(self):
        for sign, trim in (("minus", -3.0), ("plus", 3.0)):
            plant = build_truth_plant(self.parameters, SCENARIOS[f"aero_{sign}"])
            for flap in (0.0, 12.0, -15.0, 150.0):
                # With forward wind and zero body motion, Y isolates CL.
                data = ((5.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.0, 0.0, 0.0))
                cl_load = plant._wing_force(*data, flap)[1]
                expected = 0.85 * self.plant._wing_force(*data, flap + trim)[1]
                self.assertAlmostEqual(cl_load, expected)

    def test_weather_changes_plant_wind_only(self):
        for sign, factor, delta in (("minus", 0.8, -15.0), ("plus", 1.2, 15.0)):
            variant = SCENARIOS[f"weather_{sign}"]
            truth = plant_forcing(self.environment, variant)
            self.assertAlmostEqual(truth.wind.speed, factor * self.environment.wind.speed)
            self.assertAlmostEqual(truth.wind.direction, delta % 360.0)
            self.assertIs(truth.current, self.environment.current)
            self.assertIs(truth.wave, self.environment.wave)
            measured, sensor_env, diagnostics = OnboardMismatch(variant, 42, "route").sense(
                self.boat, self.environment, truth, 0.0, 0,
            )
            self.assertIs(measured, self.boat)
            self.assertIs(sensor_env.wind, truth.wind)
            self.assertIsNot(self.environment.wind, truth.wind)
            self.assertAlmostEqual(diagnostics["apparent_wind_angle_deg"], _apparent(self.boat, truth)[1])

    def test_sensor_uses_exact_substep_and_matched_bounded_noise(self):
        action = BoatAction(2.0, 4.0)
        trace = self.plant.step_trace(self.boat, action, self.environment, 5.0)
        delay_states = []
        singleton = []
        for sign, bias in (("minus", -5.0), ("plus", 5.0)):
            sensor = OnboardMismatch(SCENARIOS[f"sensor_{sign}"], 42, "route")
            sensor.record_substeps(trace, self.environment, 0.0, 5.0)
            state = trace[-1]
            observed, sensor_env, diag = sensor.sense(state, self.environment, self.environment, 5.0, 1)
            self.assertIs(sensor.delayed.state, trace[-17])
            self.assertAlmostEqual(diag["source_time_s"], 4.2)
            self.assertAlmostEqual(diag["delay_s"], 0.8)
            self.assertLessEqual(abs(diag["stw_noise_draw_mps"]), 0.15)
            self.assertEqual(observed, replace(state, surge_speed=observed.surge_speed, sway_speed=observed.sway_speed))
            self.assertAlmostEqual(math.hypot(observed.surge_speed, observed.sway_speed), diag["measured_stw_mps"])
            _, awa = _apparent(observed, sensor_env)
            error = (awa - _apparent(trace[-17], self.environment)[1] + 180) % 360 - 180
            self.assertAlmostEqual(error, bias)
            delay_states.append(diag["stw_noise_draw_mps"])
            singleton.append(sensor.sense(state, self.environment, self.environment, 5.0, 1)[2])
            self.assertEqual(singleton[-1], diag)
        self.assertEqual(delay_states[0], delay_states[1])


if __name__ == "__main__":
    unittest.main()
