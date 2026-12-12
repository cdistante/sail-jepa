"""Causality and missing-modality semantics for SAIL-JEPA observations."""

import unittest
from types import SimpleNamespace

import numpy as np
import torch
import xarray as xr

from world._geo import offset_latitude_longitude
from world.adajepa_spatial import _Field
from world.ais import AISTarget
from world.fossen_6dof import BoatState6DOF
from world.sail_jepa_data import SailJEPAObservationBuilder, _read_point_field, route_features
from world.weather import Wind
from world.world import WorldObservation


class ObservationTests(unittest.TestCase):
    def test_spatial_weather_uses_only_the_latest_valid_epoch(self):
        axes = {
            "time": np.asarray(["2026-11-19T00", "2026-11-19T03"], dtype="datetime64[h]"),
            "latitude": [39.0, 40.0],
            "longitude": [18.0, 19.0],
        }
        values = np.asarray([[[1.0, 2.0], [3.0, 4.0]], [[99.0, 99.0], [99.0, 99.0]]])
        dataset = xr.Dataset({"u": (tuple(axes), values)}, coords=axes)
        field = _Field(dataset, "time", ("u",))
        lat, lon = np.array([39.0, 39.5, 38.0]), np.array([18.0, 18.5, 18.0])
        read = _read_point_field(field, lat, lon, np.datetime64("2026-11-19T02:59:59"))
        np.testing.assert_equal(read[:, 0], [1.0, 2.5, np.nan])
        read = _read_point_field(field, lat, lon, np.datetime64("2026-11-19T03:00:00"))
        np.testing.assert_equal(read[:, 0], [99.0, 99.0, np.nan])

    def test_live_ais_tracks_compute_relative_motion_and_distinguish_missing_feed(self):
        world = SimpleNamespace(weather=None, waves=None, currents=None, bathymetry=None, ais=None, enc=None)
        builder = SailJEPAObservationBuilder(world, history_steps=4, max_ais=3)
        boat = BoatState6DOF(40.0, 18.0, 0.0, 2.0, surge_speed=2.0)
        north, east = offset_latitude_longitude(boat.latitude, boat.longitude, 0.0, 1000.0)
        target = AISTarget(123, north, east, 3.0, 180.0, 180.0)
        time = np.datetime64("2026-11-19T00:00:00")
        wind = Wind(0.0, -5.0, 5.0, 0.0)
        missing = WorldObservation(time, boat, wind, None, None, None, None, None, ())
        empty_packet = builder.observe(boat, missing)
        self.assertFalse(empty_packet.ais_available.item())
        self.assertFalse(empty_packet.ais_mask.any().item())

        builder.reset()
        world.ais = SimpleNamespace(loaded=True)
        available_empty = builder.observe(boat, missing)
        self.assertTrue(available_empty.ais_available.item())
        self.assertFalse(available_empty.ais_mask.any().item())

        observation = WorldObservation(
            time + np.timedelta64(5, "s"), boat, wind, None, None, None, None, None, (target,),
        )
        packet = builder.observe(boat, observation)
        self.assertEqual(packet.telemetry.shape, (1, 4, 24))
        self.assertEqual(packet.ais_mask.tolist(), [[True, False, False]])
        expected = torch.tensor([1.0 / 3.0, 0.0, -1.0, 0.0, 0.0, 200.0 / 900.0, 1.0 / 3.0, 1.0])
        torch.testing.assert_close(packet.ais[0, 0], expected, atol=1e-6, rtol=0.0)
        self.assertTrue(torch.isfinite(packet.telemetry).all())
        self.assertIs(builder.packet(), packet)
        with self.assertRaises(ValueError):
            builder.observe(boat, observation)

    def test_tactical_route_features_keep_navigation_frame(self):
        plan = route_features([200.0, 100.0], [0.0, 0.0], [1000.0, 0.0])
        np.testing.assert_allclose(plan, [0.8, -0.1, 1.0, 0.0, 0.1, 0.2])


if __name__ == "__main__":
    unittest.main()
