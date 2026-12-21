"""Checks of the prequential controller boundary. No experiment logs are required."""
from dataclasses import replace
from types import SimpleNamespace
import unittest

import numpy as np

from world.fossen_6dof import BoatState6DOF
from world.persistent_coastal_guidance import PersistentCoastalGuidance
from world.sail_v2_online import IMUBuffer, SlowContext, TacticalGuidance, TacticalHint, simulate_imu


class IMUBufferTests(unittest.TestCase):
    @staticmethod
    def states():
        return [BoatState6DOF(40., 18., 0., 1., surge_speed=1., heave_speed=.1*i,
                              roll_rate=.01*i, pitch_rate=.003*i, yaw_rate=.001*i)
                for i in range(401)]

    def test_strictly_backward_vertical_acceleration_and_delivery(self):
        states = self.states()
        history = simulate_imu(states, noise=False)
        self.assertIsNone(history.window(15.))
        x = history.window(15.1)
        self.assertEqual(x.shape, (150, 6))
        self.assertEqual(x.dtype, np.float32)
        np.testing.assert_allclose(x[:, 2], 2.)
        np.testing.assert_allclose(x[[0, -1], 3], [.02, 3.])
        altered = [replace(s, wave_phase_rad=9.9, heave_m=-7.) for s in states]
        for i in range(301, len(altered)):
            altered[i] = replace(altered[i], heave_speed=500., heel=90.)
        np.testing.assert_array_equal(x, simulate_imu(altered, noise=False).window(15.1))

    def test_live_and_retrospective_windows_agree(self):
        states, rng = self.states(), np.random.default_rng(44)
        online = IMUBuffer()
        for i in range(4):
            online.extend_states(states[100*i:100*i+101], start_s=5*i, rng=rng)
        np.testing.assert_array_equal(online.window(20.), simulate_imu(states, seed=44).window(20.))
        online.reset()
        self.assertIsNone(online.window(20.))

    def test_missing_late_and_out_of_order_samples(self):
        imu = IMUBuffer()
        for i in range(151):
            imu.push(i/10., np.full(6, i), received_s=15.1 if i==50 else (i+1)/10.)
        self.assertIsNone(imu.window(15.))
        self.assertIsNotNone(imu.window(15.1))
        with self.assertRaises(ValueError):
            imu.push(14., np.ones(6))
        with self.assertRaises(ValueError):
            imu.push(16., np.ones(6), received_s=15.9)


def measured(t=0.):
    x = np.zeros(14)
    x[0] = 100. + .2*t
    x[1] = -300.
    x[6] = .45
    x[[2, 7, 8, 12, 13]] = np.nan
    return x


def raw_forecast():
    y = np.zeros(13)
    y[0] = 4/32
    y[6] = 1.
    y[7] = .25
    return y


def scheduled(ctx, t, x=None, action=None, **kwargs):
    return ctx.after_decision(t, measured(t) if x is None else x,
                              np.zeros(2) if action is None else action,
                              prediction=ctx.apply(raw_forecast()), planned_actions=np.zeros((4, 2)), **kwargs)


class SlowContextTests(unittest.TestCase):
    def test_exact_maturity_decision_order_and_reset(self):
        ctx = SlowContext()
        for t in (0., 5., 10., 15.):
            self.assertFalse(scheduled(ctx, t)['updated'])
        committed = ctx.apply(raw_forecast())
        # The command at t=20 belongs to the NEXT horizon, not the mature one.
        diag = scheduled(ctx, 20., action=[.01, .01])
        self.assertEqual((diag['issued_s'], diag['mode'], diag['updates']), (0., 'matched', 1))
        np.testing.assert_array_equal(committed, raw_forecast())
        self.assertGreater(ctx.correction()[7], 0.)
        np.testing.assert_array_equal(ctx.correction()[[0, 1, 2, 8, 9]], np.zeros(5))
        self.assertEqual(scheduled(ctx, 25.)['reason'], 'plan_mismatch')
        with self.assertRaises(ValueError):
            scheduled(ctx, 25.)
        ctx.reset()
        self.assertEqual(ctx.updates, 0)
        np.testing.assert_array_equal(ctx.correction(), np.zeros(13))
        self.assertEqual(scheduled(ctx, 0.)['reason'], 'warmup')

    def test_replay_sees_exact_executed_history_and_never_todays_command(self):
        captured = []
        ctx = SlowContext()
        def replay(actual):
            captured.append(actual.copy())
            return np.tile(raw_forecast(), (4,1))
        for i in range(4):
            d = ctx.after_decision(5*i, measured(5*i), [.01*i, .02*i],
                                   prediction=raw_forecast(), planned_actions=np.zeros((4,2)),
                                   replay_predictor=replay)
            self.assertFalse(d['updated'])
            self.assertEqual(len(captured), 0)
        diag = ctx.after_decision(20., measured(20.), [-.1, -.1])
        self.assertTrue(diag['updated'])
        self.assertEqual(diag['mode'], 'replay')
        np.testing.assert_allclose(captured[0], np.arange(4)[:,None]*[[.01, .02]])
        self.assertGreater(ctx.correction()[7], 0.)
        self.assertEqual(ctx.matched_updates, 0)

    def test_input_aliases_gaps_delayed_labels_and_invalid_measurements(self):
        ctx = SlowContext()
        command = np.zeros(2)
        plan = np.zeros((4, 2))
        issued = raw_forecast()
        ctx.after_decision(0., measured(), command, prediction=issued, planned_actions=plan)
        command[:] = .1
        plan[:] = -.1
        issued[:] = 1.e6
        for t in (5.,10.,15.):
            scheduled(ctx, t)
        self.assertTrue(scheduled(ctx, 20.)['updated'])
        prior = ctx.correction()
        for t, kw in [(25., dict(measurement_s=24.2)),(30., dict(received_s=30.1))]:
            self.assertEqual(scheduled(ctx, t, **kw)['reason'], 'unavailable_measurement')
        outlier = measured(35.)
        outlier[0] = 2.e6
        self.assertEqual(scheduled(ctx, 35., outlier)['reason'], 'outlier')
        invalid = measured(40.)
        invalid[4] = np.nan
        self.assertEqual(scheduled(ctx, 40., invalid)['reason'], 'invalid_measurement_or_prediction')
        np.testing.assert_array_equal(ctx.correction(), prior)
        self.assertEqual(scheduled(ctx, 50.)['reason'], 'missing_cycle')
        self.assertEqual(scheduled(ctx, 55.)['reason'], 'warmup')

    def test_steady_bias_is_bounded_and_bad_context_is_rolled_back(self):
        ctx = SlowContext(tau_s=900.)
        for t in range(0, 1200, 5):
            x = measured(t)
            x[6] = 1.2
            scheduled(ctx, t, x=x)
        self.assertAlmostEqual(ctx.correction()[7], .30)
        correction = ctx.apply(np.zeros((3,4,13)))
        np.testing.assert_allclose(correction[0,:,7], [.075, .15, .225, .30])
        for t in range(1200,1220,5):
            x = measured(t)
            x[6] = raw_forecast()[7]
            diag = scheduled(ctx, t, x=x)
        self.assertEqual(diag['reason'], 'rollback')
        self.assertEqual(diag['rollbacks'], 1)
        np.testing.assert_equal(ctx.correction(), np.zeros(13))

    def test_limited_sensor_mask_and_invalid_replay(self):
        ctx = SlowContext()
        for i in range(4):
            ctx.after_decision(i*5, measured(i*5), np.zeros(2), replay_predictor=lambda a: np.full(13,np.nan))
        self.assertFalse(scheduled(ctx,20.)['updated'])
        ctx.reset()
        for t in range(0,25,5):
            scheduled(ctx, t, observed_mask=np.arange(13)==0)
        np.testing.assert_equal(ctx.correction(), np.zeros(13))


def config():
    return dict(last_refresh=0., wind_at_refresh=0., leg=0, selected=-np.pi/3.,
                headings=[-np.pi/3., np.pi/3.], velocities=[[.4,-.6],[.4,.6]])


def options():
    def clear(p):
        return 800., np.array([1.,0.])
    coverage = SimpleNamespace(coast=clear, safe_ray=lambda p, v: True,
                               query=lambda p:(np.full(len(p),800.),None))
    return dict(controller=None, forcing=np.zeros(14), coast=clear, coverage=coverage,
                safe_course=lambda p,v: True, recovery_course=lambda p,v: True)


def choose(guide, t=100., hint=None, depth=30., path_safe=lambda p: True, opts=None):
    state = np.zeros(14)
    state[5] = -np.pi/3
    if isinstance(guide,TacticalGuidance):
        extra = dict(tactical=hint, depth_m=depth, path_safe=path_safe)
    else:
        extra = {}
    return guide.reference(state, np.zeros(2), np.array([2500.,0.]), 0., t, 0,
                           **(options() if opts is None else opts), **extra)


class TacticalGuidanceTests(unittest.TestCase):
    hint = TacticalHint.from_subgoal([.12,.18,.86,.5,.75], .95, issued_s=100.)

    def test_safe_tack_intervention_and_minimum_dwell(self):
        guide = TacticalGuidance(**config())
        anchor, direction, info = choose(guide, hint=self.hint)
        self.assertTrue(info['tactical_active'])
        self.assertEqual(guide.selected, np.pi/3)
        np.testing.assert_allclose(anchor, [0.,0.])
        np.testing.assert_allclose(direction, [.5, np.sqrt(.75)])
        other = replace(self.hint, displacement_ne_m=(120.,-180.), issued_s=105.)
        _, _, info = choose(guide, t=105., hint=other)
        self.assertFalse(info['tactical_active'])
        self.assertEqual(guide.switches, 1)
        self.assertEqual(guide.last_switch, 100.)

    def test_bad_hints_missing_chart_and_shallow_water_preserve_baseline(self):
        original = PersistentCoastalGuidance(**config())
        a0, d0, i0 = choose(original)
        for arguments in [
            {}, dict(hint=replace(self.hint, issued_s=101.)),
            dict(hint=replace(self.hint, issued_s=30.)), dict(hint=replace(self.hint, horizon_s=20.)),
            dict(hint=replace(self.hint, confidence=.2)), dict(hint=self.hint, depth=5.),
            dict(hint=self.hint, path_safe=lambda p: False), dict(hint=self.hint, path_safe=None),
        ]:
            guide = TacticalGuidance(**config())
            anchor, direction, info = choose(guide, **arguments)
            self.assertFalse(info['tactical_active'])
            np.testing.assert_array_equal(anchor,a0)
            np.testing.assert_array_equal(direction,d0)
            for k, v in i0.items():
                self.assertEqual(info[k],v)
            self.assertEqual(guide.selected, original.selected)
            self.assertEqual(guide.last_switch, original.last_switch)

    def test_protected_recovery_never_redirects_and_coverage_guard_is_independent(self):
        for kind in ('near_coast', 'polar_recovery', 'coverage_path', 'coverage_ray'):
            opts = options()
            if kind=='near_coast':
                opts['coast'] = lambda p: (400. if p[0]==0. else 900., np.array([1.,0.]))
            elif kind=='polar_recovery':
                opts['safe_course'] = lambda p,v: False
            elif kind=='coverage_path':
                opts['coverage'].query = lambda p:(np.full(len(p),10.),None)
            else:
                opts['coverage'].safe_ray = lambda p,v: False
            a, d, info = choose(TacticalGuidance(**config()),hint=self.hint,opts=opts)
            ref, heading, _ = choose(PersistentCoastalGuidance(**config()),opts=opts)
            self.assertFalse(info['tactical_active'])
            np.testing.assert_array_equal(a,ref)
            np.testing.assert_array_equal(d,heading)
