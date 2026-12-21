"""Synthetic polar and map checks. No simulator, checkpoints or archived data."""
from dataclasses import replace
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import numpy as np

from world.paired_tack_guidance import PairedHint, PairedTackGuidance
from world.persistent_coastal_guidance import PersistentCoastalGuidance


def polar(**overrides):
    settings = dict(last_refresh=0., wind_at_refresh=0., leg=0, selected=-np.pi/3.,
                    headings=[-np.pi/3., np.pi/3.], velocities=[[.4,-.6],[.4,.6]])
    return {**settings, **overrides}


def forecasts():
    return np.array([[[30., -70.], [100., -220.], [205., -320.]],
                     [[50., 40.], [180., 85.], [345., 180.]]])


def hint(offsets=None, **options):
    prediction = Mock(return_value=forecasts() if offsets is None else offsets)
    return replace(PairedHint(prediction, .85, 100.), **options)


def options():
    def clear(point):
        return 800., np.array([1.,0.])
    coverage = SimpleNamespace(coast=clear, safe_ray=lambda p, v: True,
                               query=lambda p: (np.full(len(p),800.),None))
    return dict(controller=None, forcing=np.zeros(14), coast=clear, coverage=coverage,
                safe_course=lambda p,v: True, recovery_course=lambda p,v: True)


def choose(guide, advice=None, *, t=100., depth=30., path_safe=lambda p: True,
           opts=None, position=(0.,0.), target=(2500.,0.)):
    state = np.zeros(14)
    state[:2] = position
    state[5] = -np.pi/3.
    extra = {}
    if isinstance(guide, PairedTackGuidance):
        extra.update(tactical=advice, depth_m=depth, path_safe=path_safe)
    return guide.reference(state, np.zeros(2), np.array(target), 0., t, 0,
                           **(options() if opts is None else opts), **extra)


class PairedTackTests(unittest.TestCase):
    def assert_veto(self, reason, advice=None, config=None, **kwargs):
        base = PersistentCoastalGuidance(**(config or polar()))
        guide = PairedTackGuidance(**(config or polar()))
        anchor, direction, info = choose(guide, advice, **kwargs)
        a0, d0, expected = choose(base, **kwargs)
        self.assertEqual(info['tactical_reason'], reason)
        self.assertFalse(info['tactical_active'])
        self.assertEqual(guide.tactical_switches, 0)
        np.testing.assert_array_equal(anchor, a0)
        np.testing.assert_array_equal(direction, d0)
        for key, value in expected.items():
            self.assertEqual(info[key], value)
        for key, value in vars(base).items():
            self.assertEqual(getattr(guide,key), value)
        return info

    def test_switch_uses_only_two_headings_and_keeps_mandatory_dwell(self):
        advice = hint()
        guide = PairedTackGuidance(**polar())
        anchor, direction, info = choose(guide, advice)
        self.assertEqual(advice.horizon_s, 600.)
        advice.predict.assert_called_once()
        args, kwargs = advice.predict.call_args
        self.assertEqual((len(args), kwargs), (1, {}))
        np.testing.assert_allclose(args[0], [-np.pi/3., np.pi/3.])
        self.assertTrue(info['tactical_active'])
        self.assertEqual(info['tactical_reason'], 'safe_pair_preference')
        self.assertEqual(guide.selected, np.pi/3.)
        self.assertEqual(guide.last_switch, 100.)
        self.assertEqual((guide.switches, guide.tactical_switches), (1, 1))
        np.testing.assert_allclose(anchor, [0.,0.])
        np.testing.assert_allclose(direction, [.5, np.sqrt(.75)])
        other = hint(issued_s=105.)
        _, _, second = choose(guide, other, t=105.)
        self.assertEqual(second['tactical_reason'], 'required_switch_or_dwell')
        other.predict.assert_not_called()
        self.assertEqual(guide.switches, 1)

    def test_utility_uses_distance_gain_and_mean_soft_excess(self):
        guide = PairedTackGuidance(**polar())
        _, _, info = choose(guide, hint())
        # Width 250 m, soft boundary 200 m. Only the selected trajectory
        # exceeds it here, by 0, 20 and 120 m at the three requested times.
        penalty = np.array([.5*(0.+20.+120.)/3., 0.])
        gain = 2500. - np.hypot([2295.,2155.],[-320.,180.])
        np.testing.assert_allclose(info['tactical_corridor_penalty_m'], penalty)
        np.testing.assert_allclose(info['tactical_gain_m'], gain)
        np.testing.assert_allclose(info['tactical_utility_m'], gain-penalty)
        advantage = float(np.diff(gain-penalty)[0])
        self.assertAlmostEqual(info['tactical_advantage_m'], advantage)
        self.assertAlmostEqual(info['tactical_improvement_mps'], advantage/600.)
        self.assertAlmostEqual(info['tactical_weighted_advantage_m'], .85*advantage)
        self.assertEqual(info['tactical_required_advantage_m'], 24.)

    def test_soft_corridor_can_break_a_distance_tie(self):
        pair = forecasts()
        pair[0] = [[30.,-70.], [150.,-410.], [345.,-180.]]
        _, _, info = choose(PairedTackGuidance(**polar()), hint(pair))
        self.assertTrue(info['tactical_active'])
        self.assertAlmostEqual(info['tactical_advantage_m'], 35.)
        # At equal endpoint distance and equally low corridor cost keep the tack.
        pair[0,1,1] = -150.
        self.assert_veto('insufficient_improvement', hint(pair))

    def test_threshold_uses_confidence_and_requires_nontrivial_gain(self):
        pair = forecasts()
        pair[0] = [[20., 0.], [100., 0.], [200., 0.]]
        pair[1] = [[25., 0.], [105., 0.], [230., 0.]]
        info = self.assert_veto('insufficient_improvement', hint(pair, confidence=.79))
        self.assertAlmostEqual(info['tactical_weighted_advantage_m'], 23.7)
        _, _, info = choose(PairedTackGuidance(**polar()), hint(pair, confidence=.8))
        self.assertTrue(info['tactical_active'])
        self.assert_veto('insufficient_improvement', hint(pair[::-1]))

    def test_shared_preconditions_veto_before_prediction(self):
        self.assert_veto('no_hint')
        for reason, advice, kwargs in [
                ('invalid_horizon_or_age', hint(issued_s=101.), {}),
                ('invalid_horizon_or_age', hint(issued_s=39.), {}),
                ('low_confidence', hint(confidence=.699), {}),
                ('low_confidence', hint(confidence=np.nan), {}),
                ('insufficient_depth', hint(), dict(depth=14.9)),
                ('missing_safety_callback', hint(), dict(path_safe=None)),
                ('waypoint_approach', hint(), dict(target=(490.,0.))),
                ('required_switch_or_dwell', hint(), dict(config=polar(last_switch=50.))),
                ('not_an_established_tack', hint(), dict(config=polar(leg=-1))),
                ('insufficient_vmg', hint(), dict(config=polar(velocities=[[.4,-.6],[.2,.6]]))),
                ('dwell_outside_corridor', hint(), dict(position=(0.,210.),
                    config=polar(velocities=[[.4,-.6],[.7,.6]]))),
                ('corridor_edge', hint(), dict(position=(0.,255.)))]:
            with self.subTest(reason=reason):
                self.assert_veto(reason, advice, **kwargs)
                advice.predict.assert_not_called()

    def test_chart_and_recovery_guards_are_independent(self):
        for reason, key in [('protected_recovery','recovery'), ('insufficient_clearance','coast'),
                            ('protected_recovery','near_coast'),
                            ('protected_recovery','coverage'), ('unsafe_tactical_path','ray')]:
            with self.subTest(key=key):
                opts = options()
                if key == 'recovery':
                    opts['safe_course'] = lambda p,v: False
                if key == 'coast':
                    opts['coast'] = lambda p: (400., np.array([1.,0.]))
                if key == 'near_coast':
                    opts['coast'] = lambda p: (400. if p[0]==0. else 900., np.array([1.,0.]))
                if key == 'coverage':
                    opts['coverage'].coast = lambda p: (400., np.array([1.,0.]))
                if key == 'ray':
                    opts['coverage'].safe_ray = lambda p,v: False
                self.assert_veto(reason, hint(), opts=opts)

    def test_bad_trajectories_never_replace_the_native_command(self):
        self.assert_veto('invalid_trajectories', hint(np.zeros((2,2,2))))
        self.assert_veto('prediction_failed', hint(predict=Mock(side_effect=RuntimeError('offline'))))
        for reason, branch, knot, offset in [
                ('invalid_trajectories', 0, 2, [np.nan, 0.]),
                ('implausible_trajectory', 0, 0, [800., 0.]),
                ('implausible_trajectory', 1, 1, [-1690., 0.]),
                ('invalid_forward_displacement', 1, 2, [-20., 100.]),
                ('invalid_forward_displacement', 1, 2, [9., 0.]),
                ('predicted_dwell_outside_corridor', 1, 0, [30., 251.])]:
            with self.subTest(reason=reason):
                pair = forecasts()
                pair[branch,knot] = offset
                self.assert_veto(reason, hint(pair))

    def test_origin_knots_and_interior_checks_on_both_paths(self):
        paths = []
        def capture(path):
            paths.append(path.copy())
            return True
        _, _, info = choose(PairedTackGuidance(**polar()), hint(), position=(40.,0.), path_safe=capture)
        self.assertTrue(info['tactical_active'])
        self.assertEqual([p.shape for p in paths], [(121,2)]*2)
        np.testing.assert_allclose(paths[0][[0,18,60,120]], [40.,0.]+np.vstack(([0.,0.],forecasts()[1])))
        np.testing.assert_allclose(paths[0][39], [155.,62.5])
        np.testing.assert_allclose(paths[1][-1], [280.,360.])
        for blocked, reason in zip(paths, ('unsafe_learned_path', 'unsafe_tactical_path')):
            # The unsafe point is between prediction knots, off the other path.
            point = blocked[39]-[40.,0.]
            def clear(p):
                return np.linalg.norm(p-point, axis=1) > 1.e-6
            self.assert_veto(reason, hint(), path_safe=lambda p: clear(p).all())
            opts = options()
            opts['coverage'].query = lambda p: (np.where(clear(p), 800., 74.), None)
            self.assert_veto(reason, hint(), opts=opts)
