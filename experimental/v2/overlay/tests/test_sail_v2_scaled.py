"""Numerical invariants of the exploratory shared-gain projection."""
import unittest
import numpy as np
from world.sail_jepa_nmpc_revised import LOCAL_NODES, forecast_hessian, quadratic_basis
from world.sail_v2_scaled import scaled_correction


class CommonScale(unittest.TestCase):
    def test_outsize_linear_preference_retains_relative_slopes(self):
        y = LOCAL_NODES @ np.array([4., 1.])
        coefficients, reason, error = scaled_correction(y+41., LOCAL_NODES)
        self.assertEqual(reason, 'active')
        self.assertLess(error, 1.e-10)
        np.testing.assert_allclose(coefficients, [0., .096, .024, 0., 0., 0.], atol=1e-12)

    def test_rank_and_error_vetoes(self):
        pts = LOCAL_NODES
        self.assertEqual(scaled_correction(-np.square(pts[:,0]), pts)[1], 'local_forecast_fit')
        self.assertEqual(scaled_correction(np.arange(9), pts, np.arange(9)<6)[1], 'insufficient_safe_grid')
        self.assertEqual(scaled_correction(np.ones(9), pts)[1], 'flat_forecast')
        self.assertEqual(scaled_correction(np.full(9,np.nan),pts)[1],'nonfinite_forecast')

    def test_bound_and_order_before_projection(self):
        rng=np.random.default_rng(42)
        for _ in range(100):
            xy=LOCAL_NODES.copy()
            for j in (0,1): xy[xy[:,j]==0,j]=rng.uniform(-.65,.65)
            y=rng.normal(size=9)*10**rng.uniform(-4,3)
            b,reason,err=scaled_correction(y,xy)
            self.assertLessEqual(np.linalg.norm(b,1),.12+1.e-10)
            self.assertGreaterEqual(np.linalg.eigvalsh(forecast_hessian(b))[0],-1.e-10)
            self.assertLessEqual(abs(quadratic_basis(xy)@b).max(),.12+1.e-10)
            if reason=='active':
                self.assertLessEqual(err,.02)
            else:
                self.assertFalse(b.any())
