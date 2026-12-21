"""Causality checks for v2 using tiny in-memory grids and no mission logs."""
from dataclasses import replace
from importlib.util import find_spec
from types import SimpleNamespace
import unittest

import numpy as np
import xarray as xr

from scripts.prepare_sail_v2 import cases, commands
from scripts.sail_v2_data import (
    causal_packet, latest_epoch, latest_valid_observation, measured_vector, phase_blind_nominal,
)
from world.adajepa_spatial import _Field
from world.fossen_6dof import BoatState6DOF
from world.sail_jepa_data import SailJEPAObservationBuilder
from world.sail_jepa_nmpc_kernel import DEFAULT_COMPILED


ORIGIN = (40., 18.)
NOW = np.datetime64("2026-11-19T02:45:00")
BOAT = BoatState6DOF(*ORIGIN, 50., 1., surge_speed=1., heave_m=.15,
                     heave_speed=.43, wave_phase_rad=1.5)


def _layer(hours, names, base, poison):
    axes = dict(time=np.datetime64("2026-11-19T00") + np.array(hours, dtype="timedelta64[h]"),
                latitude=[39., 41.], longitude=[17., 19.])
    data = {}
    for name, value in zip(names, base):
        x = np.full((len(hours), 2, 2), value, dtype=float)
        x[axes["time"] > NOW] = poison
        data[name] = (tuple(axes), x)
    field = _Field(xr.Dataset(data, coords=axes), "time", tuple(names))

    def sample(lat, lon, when):
        values = field.sample(np.array([lat]), np.array([lon]), when)[0]
        return SimpleNamespace(epoch=when, **dict(zip(names, values)))

    return SimpleNamespace(field=field, _field=field, sample=sample)


def _world(poison):
    return SimpleNamespace(
        weather=_layer([0, 3], ["u", "v"], [4., 1.], poison),
        currents=_layer([1, 2, 3], ["u", "v"], [.1, -.02], poison),
        waves=_layer([1, 2, 3], ["height", "peak_period", "east", "direction"],
                     [1., 6., 0., 1.], poison),
        bathymetry=SimpleNamespace(loaded=True, _require_dataset=lambda: None,
                                   sample=lambda *_: SimpleNamespace(depth=30., elevation=-30.)),
        enc=None,
    )


def _packet(world, boat, end=NOW):
    history = [latest_valid_observation(world, boat, end - np.timedelta64(5 * i, "s"))
               for i in reversed(range(16))]
    return causal_packet(SailJEPAObservationBuilder(world), [boat] * 16, history, ORIGIN, NOW)


class CausalDataTests(unittest.TestCase):
    def test_latest_valid_epoch_is_product_specific(self):
        world = _world(100.)
        obs = latest_valid_observation(world, BOAT, NOW)
        self.assertEqual(obs.wind.epoch, np.datetime64("2026-11-19T00"))
        self.assertEqual(obs.current.epoch, np.datetime64("2026-11-19T02"))
        self.assertEqual(obs.wave.epoch, obs.current.epoch)
        self.assertEqual((obs.boat.heave_m, obs.boat.heave_speed, obs.boat.wave_phase_rad), (0., 0., 0.))
        with self.assertRaises(ValueError):
            latest_epoch(world.weather.field, NOW - np.timedelta64(1, "D"))
        with self.assertRaises(ValueError):
            latest_epoch(world.weather.field, NOW + np.timedelta64(1, "D"))

    def test_hidden_state_and_future_grid_do_not_enter_sensors_or_maps(self):
        original = _packet(_world(900.), BOAT)
        altered = _packet(_world(-250.), replace(BOAT, heave_m=-7., heave_speed=8., wave_phase_rad=5.))
        for key in ("telemetry", "weather", "bathymetry"):
            np.testing.assert_array_equal(original[key], altered[key])
        np.testing.assert_array_equal(original["telemetry"][:, [2, 9, 15]], 0.)
        self.assertGreater(original["weather"][8].min(), .99)
        with self.assertRaisesRegex(ValueError, "causal"):
            _packet(_world(900.), BOAT, NOW + np.timedelta64(5, "s"))

    @unittest.skipUnless(find_spec("casadi") and all(
        (DEFAULT_COMPILED / f"sail_calibrated_{part}.so").is_file() for part in ("rollout", "solver")
    ), "Requires the optional calibrated CasADi libraries")
    def test_phase_blind_screening_matches_constant_action_replay(self):
        measured = measured_vector(BOAT, ORIGIN)
        previous = np.zeros(2)
        grid = commands(previous)
        forecast = latest_valid_observation(_world(99.), BOAT, NOW)
        nominal = phase_blind_nominal(measured, ORIGIN, forecast, grid, previous, [1., 0.])
        measured[[2, 8, 12]] = [.13, 1., 3.14]
        replay = phase_blind_nominal(measured, ORIGIN, forecast, np.repeat(grid[:, None, :], 4, axis=1),
                                     previous, [1., 0.])
        self.assertEqual(nominal[0].shape, (9, 4, 13))
        for a, b in zip(nominal, replay):
            np.testing.assert_allclose(a, b, atol=2e-6, rtol=0.)

    def test_protocol_disjoins_routes_dates_and_seeds(self):
        jobs = cases(42, train_count=2, held_count=12)
        self.assertEqual(len(jobs["train"]), 5 * 12 * 2)
        for index in (1, 2, 7):
            seen = set()
            for samples in jobs.values():
                values = {row[index] for row in samples}
                self.assertFalse(seen.intersection(values))
                seen.update(values)
        self.assertFalse(any("corfu" in row[1].lower() for rows in jobs.values() for row in rows))


if __name__ == "__main__":
    unittest.main()
