"""Synthetic tests only. No branch archive or held-out output is needed."""
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from world.paired_tack_model import (
    HORIZONS, VERSION, PairedTackHead, load_head, pair_loss, progress_gap,
)


class PairedTackTests(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(281)
        n = 20
        self.x = (torch.randn(n, 64), torch.randn(n, 2), torch.randn(n), torch.randn(n, 2),
                  torch.randn(n, 2), torch.randn(n))
        self.model = PairedTackHead('jepa')
        self.model.fit_normalizers(*self.x, split='train')
        self.dir = torch.tensor([[1., 0.]]).expand(n, 2)

    def test_scales_are_training_only(self):
        for split in ('test', 'validation'):
            with self.assertRaises(ValueError):
                PairedTackHead('features').fit_normalizers(*self.x, split=split)
        with self.assertRaises(ValueError):
            self.model.fit_normalizers(*self.x, split='train')
        with self.assertRaises(ValueError):
            PairedTackHead('jepa')(*self.x)

    def test_permutation_and_query_independence(self):
        original = self.model(*self.x)
        z, h, *rest = self.x
        swapped = self.model(z, h.flip(1), *rest)
        torch.testing.assert_close(original, swapped.flip(1))
        h2 = h.clone()
        h2[:, 1] += .2
        torch.testing.assert_close(self.model(z, h2, *rest)[:, 0], original[:, 0])
        torch.testing.assert_close(self.model(z, h + 2*np.pi, *rest), original, rtol=2e-5, atol=2e-4)

    def test_known_current_and_output_units(self):
        for p in self.model.parameters():
            p.data.zero_()
        expected = self.x[4][:, None, None] * torch.tensor(HORIZONS)[None, None, :, None]
        torch.testing.assert_close(self.model(*self.x), expected.expand(-1, 2, -1, -1))

    def test_frozen_encoder_and_ablation(self):
        z, *rest = self.x
        self.model(z.requires_grad_(), *rest).sum().backward()
        self.assertIsNone(z.grad)
        control = PairedTackHead('features')
        control.fit_normalizers(*self.x, split='train')
        torch.testing.assert_close(control(*self.x), control(None, *rest))
        poison = torch.full_like(z, torch.nan)
        torch.testing.assert_close(control(*self.x), control(poison, *rest))
        with self.assertRaises(ValueError):
            self.model(poison, *rest)

    def test_loss_respects_pairs_and_units(self):
        y = torch.zeros(len(self.dir), 2, 3, 2)
        y[:, 0, :, 0] = torch.tensor(HORIZONS)
        self.assertTrue((progress_gap(y, self.dir) == torch.tensor(HORIZONS)).all())
        baseline = pair_loss(y, y, self.dir)
        self.assertLess(float(baseline), float(pair_loss(y.flip(1), y, self.dir)))
        estimate = self.model(*self.x)
        torch.testing.assert_close(pair_loss(estimate, y, self.dir),
                                   pair_loss(estimate.flip(1), y.flip(1), self.dir))
        pair_loss(estimate, y, self.dir).backward()
        self.assertTrue(all(torch.isfinite(p.grad).all() for p in self.model.parameters()))

    def test_checkpoint_and_cpu_query(self):
        with tempfile.TemporaryDirectory() as d:
            filename = Path(d)/'head.pt'
            torch.save(dict(version=VERSION, arm='jepa', horizons_s=HORIZONS,
                            state=self.model.state_dict()), filename)
            head = load_head(filename)
            args = [v[0].numpy() for v in self.x]
            query = head.predict(*args)
            self.assertEqual(query.shape, (2, 3, 2))
            np.testing.assert_allclose(query, self.model(*self.x)[0].detach().numpy(), rtol=1e-5, atol=1e-4)
            args[1] = np.zeros(3)
            with self.assertRaises(ValueError):
                head.predict(*args)

    def test_exact_gate_threshold_and_tie_credit(self):
        from scripts.fit_tack_pairs import calibration, accuracy
        y = torch.zeros(4, 2, 3, 2)
        p = y.clone()
        y[:, 0, 2, 0] = torch.tensor([24., -24., 40., 23.])
        p[:, 0, 2, 0] = torch.tensor([50., 5., 0., -50.])
        d = self.dir[:4]
        self.assertEqual(calibration(p, y, d), dict(groups=3, confidence=.5))
        summary = accuracy(p, y, d)[-1]
        self.assertEqual(summary['separated_pct'], 50.)
        self.assertAlmostEqual(summary['mean_regret_m'], (24. + 20. + 23.)/4)
        self.assertEqual(calibration(p.flip(1), y.flip(1), d), calibration(p, y, d))

    def test_missing_seal_prevents_any_test_read(self):
        from scripts import fit_tack_pairs as trainer
        with tempfile.TemporaryDirectory() as folder, patch.object(trainer, 'arrays') as access:
            with self.assertRaises(FileNotFoundError):
                trainer.group_data(Path(folder), Path(folder), 'test')
            access.assert_not_called()

    def test_synthetic_fit_validation_checkpoint(self):
        from scripts import fit_tack_pairs as trainer
        rng = np.random.default_rng(42)
        _, *values = self.x
        data = {k: v.numpy() for k, v in zip(trainer.FEATURES, values)}
        data.update(group_id=np.arange(len(self.dir)), direction=self.dir.numpy(),
                    displacement_m=rng.normal(size=(len(self.dir), 2, 3, 2))*120.)
        train = {k:v[:12] for k, v in data.items()}
        validation = {k:v[12:] for k, v in data.items()}
        with tempfile.TemporaryDirectory() as folder, patch.object(trainer, 'EPOCHS', 3):
            root = Path(folder)
            (root/'design.json').write_text('{}')
            metrics, gate = trainer.fit_one(root, 'features', None, train, validation)
            self.assertEqual(min(metrics['history']), metrics['validation_loss'])
            self.assertLessEqual(gate['groups'], len(validation['group_id']))
            self.assertEqual(load_head(root/'features.pt').arm, 'features')


if __name__ == '__main__':
    unittest.main()

