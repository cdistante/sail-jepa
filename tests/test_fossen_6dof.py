"""Plant regression tests, including the two standalone canonical V2 physics cases."""

from dataclasses import replace
import unittest
from unittest.mock import Mock

import numpy as np

from world import BoatAction, BoatState, Current, Wave, Wind, WorldObservation
from world._geo import local_east_north_metres
from world.fossen_6dof import BoatState6DOF, Fossen6DOFSaildroneDynamics


class Fossen6DOFTests(unittest.TestCase):
    def test_rudder_is_passive_in_forward_reverse_and_cross_flow(self):
        plant = Fossen6DOFSaildroneDynamics()
        for u in (-1., -.2, 0., .2, 1.):
            for v in (-.3, 0., .3):
                for rudder in (-.25, 0., .25):
                    force = plant._rudder_force((u,v,0.), (0.,0.,0.), rudder)
                    self.assertLessEqual(u*force[0]+v*force[1], 1.e-12)

    def setUp(self):
        self.plant = Fossen6DOFSaildroneDynamics()
        self.state = BoatState(40.15, 18.49, 20.0, 0.0)
        self.observation = WorldObservation(np.datetime64("2026-11-25T20:00:00"), self.state,
                                            Wind(0.0, 0.0, 0.0, 0.0), None, None, None, None, None, ())

    def test_calm_equilibrium_and_displaced_free_decay(self):
        action = BoatAction(0.0, 0.0)
        equilibrium = self.plant.step(self.state, action, self.observation, 5.0)
        self.assertIsInstance(equilibrium, BoatState6DOF)
        self.assertEqual((equilibrium.latitude, equilibrium.longitude, equilibrium.heading, equilibrium.speed),
                         (self.state.latitude, self.state.longitude, self.state.heading, 0.0))
        self.assertTrue(np.all(np.linalg.eigvalsh(self.plant.parameters.mass_matrix) > 0.0))
        state = replace(equilibrium, heave_m=0.1, heel=10.0, pitch=4.0)
        settled = self.plant.step(state, action, self.observation, 25.0)
        np.testing.assert_allclose((settled.heave_m, settled.heel, settled.pitch), 0.0, atol=0.01)

    def test_current_translation_and_wave_excitation(self):
        action = BoatAction(0.0, 0.0)
        drift = replace(self.observation, wind=Wind(0.4, 0.0, 0.4, 270.0),
                        current=Current(0.4, 0.0, 0.4, 90.0, 0.0))
        state = self.plant.step(self.state, action, drift, 5.0)
        east, north = local_east_north_metres(state.latitude, state.longitude,
                                              self.state.latitude, self.state.longitude)
        self.assertAlmostEqual(east, 2.0, places=5)
        self.assertAlmostEqual(north, 0.0, places=8)
        wave = replace(drift, wave=Wave(1.2, 75.0, 5.0))
        trace = self.plant.step_trace(self.state, action, wave, 5.0)
        self.assertEqual(len(trace), 100)
        self.assertEqual(trace[-1], self.plant.step(self.state, action, wave, 5.0))
        self.assertGreater(max(abs(state.heave_m) for state in trace), 0.1)
        self.assertGreater(max(abs(state.pitch) for state in trace), 0.05)
        self.assertGreater(max(abs(state.heel) for state in trace), 0.05)

    def test_zero_residual_preserves_nominal_on_every_substep(self):
        action = BoatAction(12.0, -15.0)
        observation = replace(self.observation, wind=Wind(3.0, -4.0, 5.0, 323.13),
                              current=Current(0.4, 0.0, 0.4, 90.0, 0.0), wave=Wave(1.1, 27.0, 6.0))
        residual = Mock()
        residual.predict.return_value = (0.0,) * 6
        hybrid = Fossen6DOFSaildroneDynamics(residual=residual)
        reference = self.plant.step_trace(self.state, action, observation, 2.0)
        self.assertEqual(hybrid.step_trace(self.state, action, observation, 2.0), reference)
        self.assertEqual(residual.predict.call_count, len(reference))

    def test_six_residual_loads_act_before_effective_inertia(self):
        residual = Mock()
        loads = (11.0, -23.0, 37.0, -41.0, 53.0, -67.0)
        residual.predict.return_value = loads
        plant = Fossen6DOFSaildroneDynamics(residual=residual)
        dt = plant.parameters.max_integration_step
        state = plant.step(self.state, BoatAction(0.0, 0.0), self.observation, dt)
        velocity = (state.surge_speed, state.sway_speed, state.heave_speed,
                    state.roll_rate, state.pitch_rate, state.yaw_rate)
        expected = dt * np.asarray(loads) / plant.parameters.effective_inertia
        np.testing.assert_allclose(velocity, expected, rtol=1e-14, atol=1e-15)


if __name__ == "__main__":
    unittest.main()
