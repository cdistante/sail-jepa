"""Numerical and causal checks on the independent IMU-to-motion path."""
import unittest
import numpy as np
from world.sail_v2_wave import harmonic_features, WaveReadout


class ReadoutTest(unittest.TestCase):
    def setUp(self):
        n = 30
        self.t = np.zeros((n,16,24))
        self.imu = np.zeros((n,150,6))
        self.w = np.zeros((n,9,9,9))
        self.y = np.zeros((n,9,4,13))
        self.w[:,4:,4,4]=[.4,.6,0.,-1.,1.]
        self.y[...,6]=1.
        phase = np.arange(n)[:,None]*2*np.pi/n
        times = -np.arange(150,0,-1)/10. - .05
        omega = 2*np.pi/6.
        self.imu[:,:,2] = .4*omega**2*np.cos(phase-omega*times)
        self.truth = .4*np.cos(phase-omega*np.arange(5.,21.,5.))
        self.args = (self.t,self.imu,self.w,self.y)

    def test_synthetic_harmonic_has_correct_sign_and_delay(self):
        features, ok = harmonic_features(*self.args)
        self.assertTrue(ok.all())
        np.testing.assert_allclose(features[:,0,:,0],self.truth,atol=1.e-7)

    def test_stage_causality_and_channel_restriction(self):
        other = self.y.copy()
        other[:,2,-1,:2] = .3
        first = harmonic_features(*self.args)[0]
        second = harmonic_features(self.t,self.imu,self.w,other)[0]
        np.testing.assert_array_equal(first[:,:,:3],second[:,:,:3])
        np.testing.assert_array_equal(first[:,:2],second[:,:2])
        self.assertFalse(np.allclose(first,second))
        truth = self.y.copy()
        truth[...,2] = self.truth[:,None]
        fitted = WaveReadout.fit(*self.args,truth,split='train')
        updated,_=fitted.apply(*self.args)
        np.testing.assert_array_equal(updated[...,5:],self.y[...,5:])
        np.testing.assert_array_equal(updated[...,:2],self.y[...,:2])
        np.testing.assert_allclose(updated[...,2],truth[...,2],atol=.002)

    def test_invalid_wave_and_missing_acceleration_fall_back(self):
        with self.assertRaises(ValueError):
            WaveReadout.fit(*self.args,self.y,split='test')
        truth = self.y.copy()
        truth[...,2] = self.truth[:,None]
        fitted = WaveReadout.fit(*self.args,truth,split='train')
        self.w[0,8,4,4]=0.
        self.w[1,5,4,4]=np.nan
        self.imu[2,0,2]=np.nan
        updated, valid=fitted.apply(*self.args)
        self.assertFalse(valid[:3].any())
        self.assertTrue(valid[3:].all())
        np.testing.assert_array_equal(updated[:3],self.y[:3])
