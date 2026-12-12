import unittest
from dataclasses import replace

import torch

from world.sail_jepa import (
    AIS_FEATURES, BATHYMETRY_CHANNELS, PHYSICS_DIM, ROUTE_FEATURES, SUBGOAL_DIM,
    TELEMETRY_DIM, WEATHER_CHANNELS, GaussianPrediction, ObservationBatch,
    SailJEPA, SailJEPABatch, SailJEPAConfig,
)


def observations(*prefix, contacts=5):
    return ObservationBatch(
        telemetry=torch.randn(*prefix, 8, TELEMETRY_DIM),
        weather=torch.randn(*prefix, WEATHER_CHANNELS, 7, 7),
        bathymetry=torch.randn(*prefix, BATHYMETRY_CHANNELS, 7, 7),
        ais=torch.randn(*prefix, contacts, AIS_FEATURES),
        ais_mask=torch.rand(*prefix, contacts) > .3,
    )


class SailJEPAModelTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(19)
        torch.set_num_threads(1)
        self.model = SailJEPA()

    def test_ais_is_permutation_invariant_and_missing_inputs_are_masked(self):
        obs = observations(4)
        availability = torch.tensor([True, False, True, False])
        obs = replace(obs, ais_available=availability, weather_available=availability)
        order = torch.randperm(obs.ais.shape[-2])
        changed_ais = obs.ais[:, order].clone()
        changed_mask = obs.ais_mask[:, order]
        changed_ais[~(changed_mask & availability[:, None])] = float('nan')
        changed_weather = obs.weather.clone()
        changed_weather[~availability] = float('nan')
        changed = replace(obs, ais=changed_ais, ais_mask=changed_mask, weather=changed_weather)
        torch.testing.assert_close(self.model.encode(obs), self.model.encode(changed))
        self.assertTrue(bool(torch.isfinite(self.model.encode(observations(2, contacts=0))).all()))

    def test_prediction_is_causal_and_differentiable_in_controls(self):
        z = self.model.encode(observations(3))
        action = torch.randn(3, 6, 2).requires_grad_()
        result = self.model.dynamics(z, action)
        permuted = action.detach().clone()
        permuted[:, 3:] += 3.
        alternative = self.model.dynamics(z, permuted)
        self.assertEqual(result.mean.shape, (3, 6, 128))
        self.assertTrue(bool((result.std > 0).all()))
        torch.testing.assert_close(result.mean[:, :3], alternative.mean[:, :3], atol=0, rtol=0)
        torch.testing.assert_close(result.std[:, :3], alternative.std[:, :3], atol=0, rtol=0)
        self.assertGreater(float((result.mean[:, 3:] - alternative.mean[:, 3:]).abs().max()), 1e-4)
        physical = self.model.physics_distribution(result)
        self.assertEqual(physical.mean.shape, (3, 6, PHYSICS_DIM))
        torch.testing.assert_close(physical.mean, self.model.physics(result.mean))
        physical.mean.square().mean().backward()
        self.assertGreater(float(action.grad.abs().sum()), 0.)

    def test_variational_marginal_and_physics_jacobian(self):
        latent = self.model.encode(observations(1))
        actions = torch.rand(1, 1, 2)
        with torch.no_grad():
            low = self.model.low_predictor
            _, prior, base, gain, noise = low._parameters_for_actions(latent, actions)
            actual = low(latent, actions)
            variation = prior.mean + prior.std * torch.randn(16_384, 1, 1, 128)
            samples = base + gain * variation + noise * torch.randn_like(variation)
            torch.testing.assert_close(samples.mean(dim=0), actual.mean, atol=.018, rtol=0)
            torch.testing.assert_close(samples.std(dim=0), actual.std, atol=.018, rtol=0)
        point = latent[0].detach()
        latent_std = torch.rand_like(point).mul(.05)
        jacobian = torch.autograd.functional.jacobian(self.model.physics, point)
        expected = ((jacobian * latent_std).square().sum(dim=-1) + 1e-10).sqrt()
        torch.testing.assert_close(self.model.physics_distribution(GaussianPrediction(point, latent_std)).std, expected)

    def test_objective_gradients_and_ema_update(self):
        batch = SailJEPABatch(
            context=observations(3), actions=torch.randn(3, 6, 2), low_target=observations(3, 6),
            physics_current=torch.randn(3, PHYSICS_DIM), physics_future=torch.randn(3, 6, PHYSICS_DIM),
            route_context=torch.randn(3, ROUTE_FEATURES), tactical_horizon_seconds=torch.tensor([600., 900., 21_600.]),
            tactical_target=observations(3), tactical_subgoal=torch.randn(3, SUBGOAL_DIM),
        )
        self.model.train()
        self.assertFalse(self.model.target_encoder.training)
        loss, metrics = self.model.loss(batch)
        self.assertTrue(bool(torch.isfinite(loss)))
        self.assertGreater(float(metrics['variational_kl']), 0.)
        loss.backward()
        for component in (self.model.encoder, self.model.upper_encoder, self.model.low_predictor.prior,
                          self.model.low_predictor.posterior, self.model.tactical_predictor, self.model.physics_probe):
            self.assertTrue(any(p.grad is not None and float(p.grad.abs().sum()) > 0. for p in component.parameters()))
        for target in (self.model.target_encoder, self.model.target_upper_encoder):
            self.assertTrue(all(not p.requires_grad and p.grad is None for p in target.parameters()))
        source = next(self.model.encoder.parameters())
        target = next(self.model.target_encoder.parameters())
        previous = target.clone()
        with torch.no_grad():
            source.add_(1.)
        self.model.update_target_encoder()
        torch.testing.assert_close(target, previous.lerp(source, .01))
        self.assertEqual(self.model.encode(batch.low_target, target=True).shape, (3, 6, 128))

    def test_horizons_and_tactical_route_conditioning(self):
        model = SailJEPA(SailJEPAConfig(control_dt_seconds=1))
        latent = model.encode(observations(2))
        route = torch.randn(2, ROUTE_FEATURES)
        long = model.tactical(latent, route, 21_600.)
        self.assertEqual(long.subgoal.shape, (2, SUBGOAL_DIM))
        self.assertFalse(torch.allclose(long.subgoal, model.tactical(latent, route, 600.).subgoal))
        self.assertFalse(torch.allclose(long.subgoal, model.tactical(latent, route + 1., 21_600.).subgoal))
        self.assertEqual(model.dynamics(latent, torch.rand(2, 30, 2)).mean.shape, (2, 30, 128))
        with self.assertRaises(ValueError):
            model.tactical(latent, route, 300.)
        with self.assertRaises(ValueError):
            model.dynamics(latent, torch.rand(2, 31, 2))


if __name__ == '__main__':
    unittest.main()
