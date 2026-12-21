"""The deployment path must not use a privileged predictor, even in fallback."""
import unittest
import numpy as np
import torch

from world.sail_jepa_v2 import SailJEPAV2
from world.sail_jepa_nmpc_revised import LOCAL_NODES, forecast_hessian
from world.sail_v2_nmpc import V2NMPC, bounded_correction, _packet, _make_replay, _predict
from world.sail_jepa_nmpc_final import make_final_kernel
from world.sail_jepa_data import physics_features


class ProjectionTests(unittest.TestCase):
    def test_constant_offset_invariance_and_projection(self):
        xy = LOCAL_NODES
        y = .04*xy[:, 0] - .012*xy[:, 1]**2
        b, reason, error = bounded_correction(y, xy)
        self.assertEqual(reason, 'active')
        self.assertLessEqual(error, .02)
        self.assertGreaterEqual(np.linalg.eigvalsh(forecast_hessian(b))[0], -1e-10)
        np.testing.assert_allclose(b, bounded_correction(y+43., xy)[0], atol=1e-12)

    def test_deployed_cap_and_veto(self):
        rng = np.random.default_rng(42)
        for _ in range(100):
            y = rng.normal(size=9)*10**rng.uniform(-4, 3)
            b, reason, error = bounded_correction(y, LOCAL_NODES)
            self.assertLessEqual(np.abs(b).sum(), .120000000001)
            if reason == 'active':
                self.assertLessEqual(error, .02)
                self.assertGreaterEqual(np.linalg.eigvalsh(forecast_hessian(b))[0], -1e-10)
                target = .12*np.tanh((y-y.mean())/.12)
                from world.sail_jepa_nmpc_revised import quadratic_basis
                self.assertAlmostEqual(np.std(quadratic_basis(LOCAL_NODES)@b-target), error)
            else:
                self.assertFalse(b.any())
        for y, m, expected in ((np.full(9,np.nan),None,'nonfinite_forecast'),
                               (np.ones(9),None,'flat_forecast'),
                               (np.arange(9),np.arange(9)<6,'insufficient_safe_grid')):
            b, reason, _ = bounded_correction(y, LOCAL_NODES, m)
            self.assertFalse(b.any())
            self.assertEqual(reason, expected)

    def test_unsafe_branches_are_excluded(self):
        y = .01*LOCAL_NODES[:,0]
        safe = np.ones(9, dtype=bool)
        safe[4] = False
        reference = bounded_correction(y, LOCAL_NODES, safe)[0]
        y[4] = np.nan
        np.testing.assert_array_equal(reference, bounded_correction(y, LOCAL_NODES, safe)[0])
        self.assertGreater(np.linalg.norm(reference), 1e-4)


class Integration(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        try:
            cls.kernel = make_final_kernel()
        except (RuntimeError, ImportError, FileNotFoundError) as err:
            raise unittest.SkipTest('Local compiled Fossen graph unavailable') from err

    def setUp(self):
        self.x = np.zeros(14)
        self.x[6] = .7
        self.f = np.array([4., 1., 0., 0., *([0.]*6), .4, 6., .3, .7])
        self.case = (self.x, self.f, np.zeros(2), np.array([1.,0.]), np.zeros(2))
        self.safe = lambda points: True
        self.packet = dict(telemetry=np.zeros((16,24)), weather=np.ones((9,9,9)), bathymetry=np.ones((3,9,9)))
        self.args = (self.packet, np.zeros((150,6)), np.ones(6))
        torch.manual_seed(42)
        self.model = SailJEPAV2()
        self.model.normalizers_fitted.fill_(True)
        self.model.eval()

    def test_controller_rejects_future_hidden_phase(self):
        def run():
            c = V2NMPC(kernel=self.kernel)
            c.prepare(*self.args, 75.)
            control, path = c.choose(*self.case, path_safe=self.safe, depth_m=30.)
            self.assertEqual(c.last_diagnostics['forecast_reason'], 'physical_only')
            c.commit(control)
            with self.assertRaises(ValueError):
                c.commit(control)
            return control, path
        a, pa = run()
        self.x[[2, 8, 12]] = [18., 23., -2.]
        self.f[4:10] = np.arange(6)*.8
        b, pb = run()
        np.testing.assert_allclose(a, b, atol=1e-10)
        np.testing.assert_allclose(pa, pb, atol=1e-10)

    def test_no_decision_when_chart_excludes_all(self):
        c = V2NMPC(self.model, kernel=self.kernel)
        c.prepare(*self.args, 75.)
        with self.assertRaises(RuntimeError):
            c.choose(*self.case, path_safe=lambda pts: False, depth_m=20.)

    def test_unavailable_imu_and_recovery_use_physical_solver(self):
        c = V2NMPC(self.model, kernel=self.kernel)
        for t, imu, recovery, reason in [(60.,self.args[1],False,'causal_history_warmup'),
                (75.,None,False,'unavailable_inputs'),(80.,self.args[1],True,'common_guidance_recovery')]:
            c.prepare(self.packet, imu, self.args[2], t)
            u, _ = c.choose(*self.case, path_safe=self.safe, depth_m=25., recovery=recovery)
            self.assertEqual(c.last_diagnostics['forecast_reason'], reason)
            self.assertEqual(c.last_diagnostics['beta_l1'], 0.)
            c.commit(u)

    def test_delayed_replay_equals_issue_for_held_commands(self):
        packet = _packet(*self.args)
        plan = np.tile([.03,-.05],(4,1))
        replay = _make_replay(self.kernel, self.model, packet, self.case)
        params,_,_ = self.kernel.pack_parameters(*self.case)
        path, score = self.kernel.rollout(plan[0], params)
        nominal = physics_features(np.asarray(path)[:,1:].T, self.x[:2])[None]
        with torch.inference_mode():
            original = _predict(self.model,packet,self.case,plan[None],nominal,[float(score)])
        np.testing.assert_allclose(replay(plan),original.mean[0,0].numpy(),atol=1.e-6)

    def test_prequential_and_narrow_grid(self):
        controller = V2NMPC(self.model, adapt=True, kernel=self.kernel)
        for tick in range(5):
            controller.prepare(*self.args,75.+5.*tick)
            command,_ = controller.choose(*self.case, path_safe=self.safe, depth_m=13.)
            self.assertTrue(controller.last_diagnostics['shallow_grid'])
            self.assertEqual(controller.ctx.updates,0)
            diagnostic = controller.commit(command)
        self.assertEqual(diagnostic['issued_s'],75.)
        self.assertEqual(controller.ctx.updates,1)
        self.assertEqual(diagnostic['mode'],'matched')
