"""Numerical, causal and ablation contracts for the isolated SAIL-JEPA v2."""
from dataclasses import replace
import unittest

import numpy as np
import torch

from world.sail_jepa_v2 import (
    IMUEncoder, SailJEPAV2, V2Batch, V2Config, action_pair_loss, physical_motion_cost,
)


def sample():
    b, a = 3, 5
    x = torch.randn
    nominal = .2 * x(b, a, 4, 13)
    return V2Batch.from_mapping(dict(
        telemetry=x(b, 16, 24), weather=x(b, 9, 9, 9), bathymetry=x(b, 3, 9, 9),
        imu=x(b, 150, 6), commands=.25 * x(b, a, 2).tanh(), nominal=nominal,
        target=nominal + .01 * x(b, a, 4, 13), cost=x(b, a), nominal_cost=x(b, a),
        direction=torch.tensor([[1., 0.], [0., 1.], [.6, .8]]),
        previous=.25 * x(b, 2).tanh(), route_context=x(b, 6),
        future_telemetry=x(b, a, 16, 24), tactical_subgoal=x(b, 5),
        tactical_horizon_s=torch.tensor([300., 600., 900.]), tactical_valid=torch.tensor([1, 0, 1]),
        tactical_future_telemetry=x(b, 16, 24),
    ))


class V2Tests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(42)
        self.b = sample()
        self.m = SailJEPAV2(V2Config(latent_dim=24))

    def test_scaling_train_only_once_and_saved(self):
        m, b = self.m, self.b
        with self.assertRaises(ValueError):
            m.fit_normalizers(b, split='test')
        m.fit_normalizers(b, split='train')
        scales = m.physics_scale.clone()
        with self.assertRaises(ValueError):
            m.fit_normalizers(b, split='train')
        clone = SailJEPAV2(m.config)
        clone.load_state_dict(m.state_dict())
        clone.eval()(replace(b, target=b.target * 1e5))
        torch.testing.assert_close(clone.physics_scale, scales)
        self.assertTrue(clone.normalizers_fitted)
        ix = torch.tensor([2, 0])
        torch.testing.assert_close(b.index(ix).to('cpu').observation.weather, b.observation.weather[ix])

    def test_imu_sequence_is_causal(self):
        enc = IMUEncoder()
        inp = self.b.imu
        alt = inp.clone()
        alt[:, 75:] = 1e3
        torch.testing.assert_close(enc.sequence(inp)[:, :75], enc.sequence(alt)[:, :75], rtol=0, atol=0)
        self.assertFalse(torch.allclose(enc(inp), enc(alt)))
        with self.assertRaises(ValueError):
            self.m.encode(self.b.observation, inp[:, :-1])

    def test_zero_initial_correction_and_no_future_inputs(self):
        m, b = self.m.eval(), self.b
        p = m(b)
        torch.testing.assert_close(p.mean, b.nominal, rtol=0, atol=0)
        torch.testing.assert_close(p.scores, b.nominal_cost, rtol=0, atol=0)
        self.assertTrue((p.std > 0).all())
        poisoned = replace(b, **{k: torch.full_like(getattr(b, k), float('nan')) for k in (
            'target', 'cost', 'tactical_subgoal', 'future_telemetry',
            'tactical_future_telemetry', 'tactical_horizon_s')})
        torch.testing.assert_close(m(poisoned), p, rtol=0, atol=0)

    def test_earlier_prediction_ignores_later_action_and_other_branches(self):
        m, b = self.m.eval(), self.b
        with torch.no_grad():
            m.probe[-1].weight.normal_(std=.05)
            m.critic[-1].weight.normal_(std=.05)
        p = m(b)
        alt = b.actions.clone()
        alt[:, 0, 3] *= -1.
        q = m(replace(b, actions=alt))
        torch.testing.assert_close(p.mean[:, :, :3], q.mean[:, :, :3], rtol=0, atol=0)
        torch.testing.assert_close(p.std[:, :, :3], q.std[:, :, :3], rtol=0, atol=0)
        torch.testing.assert_close(p.scores[:, 1:], q.scores[:, 1:], rtol=0, atol=0)
        self.assertFalse(torch.allclose(p.mean[:, 0, -1], q.mean[:, 0, -1]))

    def test_ranking_only_compares_branches_from_the_same_state(self):
        scores = torch.tensor([[.2, .4, .6], [.1, -.2, .3]], requires_grad=True)
        target = scores.detach().clone()
        loss = action_pair_loss(scores, target)
        self.assertLess(float(loss.detach()), float(action_pair_loss(-scores.detach(), target)))
        torch.testing.assert_close(action_pair_loss(scores, target + torch.tensor([[50.], [-50.]])), loss)
        loss.backward()
        self.assertTrue(torch.isfinite(scores.grad).all())
        self.assertEqual(action_pair_loss(scores, torch.ones_like(scores)).item(), 0.)
        self.assertEqual(action_pair_loss(scores[:, :1], target[:, :1]).item(), 0.)

    def test_eq3_motion_matches_exact_command_cost_difference(self):
        from scripts.collect_sail_ranking import eq3
        from world.sail_jepa_data import physics_features
        rng = np.random.default_rng(42)
        x = rng.normal(size=(5, 14))
        y = x.copy()
        y[1:] += rng.normal(size=(4, 14)) * .3
        direction = np.array([.6, .8])
        anchor = np.array([9., -16.])
        previous, command = np.array([.08, .03]), np.array([.12, .02])
        diff = eq3(y, command, previous, anchor, direction) - eq3(x, command, previous, anchor, direction)
        dx = x[0, :2] - anchor
        cross0 = direction[0] * dx[1] - direction[1] * dx[0]
        paths = torch.tensor(np.stack([physics_features(a[1:], x[0, :2]) for a in (x, y)]))[None]
        vals = physical_motion_cost(paths.double(), torch.tensor(direction)[None], torch.tensor([cross0]))
        self.assertAlmostEqual(float(vals[0, 1] - vals[0, 0]), diff, delta=2e-5)

    def test_ema_film_tactical_mask_and_backprop(self):
        m, b = self.m.train(), self.b
        b.tactical_subgoal[1] = torch.nan
        b.tactical_future_telemetry[1] = torch.nan
        b.tactical_horizon_s[1] = torch.nan
        m.fit_normalizers(b, split='train')
        self.assertFalse(m.target_encoder.training)
        initial = next(m.target_encoder.parameters()).clone()
        opt = torch.optim.AdamW(m.parameters(), lr=2e-3)
        loss, metrics = m.loss(b)
        self.assertTrue(all(torch.isfinite(x) for x in metrics.values()))
        loss.backward()
        for mod in (m.imu_encoder, m.fuse, m.low_predictor.posterior, m.low_predictor.film,
                    m.log_scale, m.critic, m.probe, m.tactical_predictor, m.subgoal_decoder):
            self.assertTrue(any(x.grad is not None and x.grad.abs().max().item() > 0 for x in mod.parameters()))
        self.assertTrue(all(p.grad is None for p in m.target_encoder.parameters()))
        opt.step()
        torch.testing.assert_close(initial, next(m.target_encoder.parameters()))
        m.update_target_encoder()
        self.assertFalse(torch.equal(initial, next(m.target_encoder.parameters())))
        z = m(b).latent
        self.assertEqual(m.tactical(z, b.route_context, 900.).subgoal.shape, (3, 5))
        with self.assertRaises(ValueError):
            m.tactical(z, b.route_context, 901.)

    def test_supervised_no_imu_no_tactical_no_ranking(self):
        m = SailJEPAV2(V2Config(use_imu=False, use_jepa=False, use_film=False,
                                 use_ranking=False, use_tactical=False, use_residual=False))
        b = self.b
        b.future_telemetry.fill_(torch.nan)
        b.imu.fill_(torch.nan)
        b.cost.fill_(torch.nan)
        original = next(m.target_encoder.parameters()).clone()
        loss, metrics = m.loss(b)
        self.assertTrue(torch.isfinite(loss))
        for k in ('variational', 'tactical', 'contrast', 'ranking', 'regularization'):
            self.assertEqual(metrics[k].item(), 0.)
        loss.backward()
        self.assertTrue(all(x.grad is None for x in m.low_predictor.posterior.parameters()))
        m.update_target_encoder()
        torch.testing.assert_close(next(m.target_encoder.parameters()), original)
        self.assertEqual(m(b).mean.abs().max().item(), 0.)


if __name__ == '__main__':
    unittest.main()
