"""Experimental causal harmonic readout of the vertical and attitude residual.

This module has no simulator dependency. It consumes only a trailing IMU
window, the last four GNSS fixes, present local weather, and predicted paths.
No ground-truth phase is used as input or as a fitting target. The dispersion
approximation is for a deep-water, single dominant component.
"""
from dataclasses import dataclass
import numpy as np


def harmonic_features(telemetry, imu, weather, prediction):
    """Output [G,A,4,12] features and the per-history availability mask.

    The centre weather cell contains Hs/2, Tp/10, east and north 'from'
    components. Phase is transported with the predicted NE displacement
    for each action. Predicted yaw is represented by its sine and cosine.
    """
    t, u, w, path = (np.asarray(a,dtype=np.float64) for a in (telemetry,imu,weather,prediction))
    n = len(t)
    if (t.shape != (n,16,24) or u.shape != (n,150,6) or w.shape != (n,9,9,9)
            or path.ndim!=4 or path.shape[0]!=n or path.shape[2:]!=(4,13)):
        raise ValueError('Expected aligned v2 observation and four-stage candidate paths')
    sea = w[:,4:8,4,4]
    direction = -sea[:,[3,2]]
    norm = np.linalg.norm(direction,axis=1)
    period = sea[:,1]*10.
    valid = (np.isfinite(sea).all(1) & (sea[:,0] > 0) & (norm>.1)
             & (period >= 2.) & (period <= 30.) & (w[:,8,4,4]>=4/7.-1.e-6)
             & np.isfinite(u).all((1,2)) & np.isfinite(t[:,-4:,:2]).all((1,2)))
    if not np.isfinite(path).all():
        raise ValueError('Nonfinite forecast')
    direction = np.where(valid[:,None],direction/np.where(valid,norm,1.)[:,None],0.)
    omega = 2*np.pi / np.where(valid,period,6.)
    k = omega**2/9.81
    # IMU observations are delivered 100 ms late. Acceleration is a backward
    # 100 ms difference, so its midpoint is another 50 ms earlier.
    age = -np.arange(150,0,-1)/10. - .05
    pos = np.where(valid[:,None,None],t[:,-4:,:2],0.)*32.
    pos -= pos[:,-1:].copy()
    along = np.einsum('gtj,gj->gt',pos,direction)
    # Interpolate just the past GNSS fixes. The oldest midpoint uses 50 ms
    # of linear extrapolation from the first observed interval.
    left = np.clip(np.floor((age+15.)/5.).astype(int),0,2)
    velocity = np.diff(along,axis=1)[:,left]/5.
    distance = along[:,left]+velocity*(age+15.-5.*left)
    phase_lag = k[:,None]*distance-omega[:,None]*age
    encounter_sq = (omega[:,None]-k[:,None]*velocity)**2
    acc = np.where(valid[:,None],u[:,:,2],0.)
    basis = np.stack((encounter_sq*np.cos(phase_lag),encounter_sq*np.sin(phase_lag),
                      np.ones_like(acc),np.broadcast_to(age/15.,acc.shape)),axis=-1)
    gram = np.einsum('gti,gtj->gij',basis,basis)
    rhs = np.einsum('gti,gt->gi',basis,acc)
    coeff = np.linalg.solve(gram + 1.e-6*np.eye(4),rhs[:,:,None])[:,:,0]
    # The last two coefficients absorb constant bias and slow drift.
    c, s = coeff[:,0,None,None], coeff[:,1,None,None]
    offset = np.einsum('gatj,gj->gat',path[...,:2]*32.,direction)
    freq = omega[:,None,None]
    wave_k = k[:,None,None]
    lag = wave_k*offset - freq*np.arange(5.,21.,5.)
    cosine, sine = np.cos(lag),np.sin(lag)
    vertical = c*cosine + s*sine
    quadrature = s*cosine - c*sine
    north,east = direction[:,0,None,None],direction[:,1,None,None]
    yaw_s,yaw_c = path[...,5],path[...,6]
    fore = north*yaw_c+east*yaw_s
    starboard = -north*yaw_s+east*yaw_c
    encounter = freq-wave_k*np.diff(offset,axis=2,prepend=0.)/5.
    return np.stack([scale*oscillation for scale in (
        1.,encounter,wave_k*fore,wave_k*starboard,
        wave_k*fore*encounter,wave_k*starboard*encounter)
        for oscillation in (vertical,quadrature)],axis=-1),valid


@dataclass(frozen=True)
class WaveReadout:
    """Stage-specific linear residual fit with train-only feature scales."""
    center: np.ndarray
    scale: np.ndarray
    weights: np.ndarray

    @classmethod
    def fit(cls,telemetry,imu,weather,prediction,target,*,split,alpha=1.):
        if split!='train' or alpha<=0:
            raise ValueError('Fit only on training groups with a positive ridge penalty')
        features, ok = harmonic_features(telemetry,imu,weather,prediction)
        x = features[ok].reshape(-1,4,12)
        y = (target[ok,...,2:5]-prediction[ok,...,2:5]).reshape(-1,4,3)
        if ok.sum()<20 or not np.isfinite(y).all():
            raise ValueError('Missing training targets or usable histories')
        center=x.mean(0)
        scale=x.std(0).clip(min=1e-6)
        weights=[]
        for stage in range(4):
            a=(x[:,stage]-center[stage])/scale[stage]
            a=np.column_stack([np.ones(len(a)),a])
            weights.append(np.linalg.solve(a.T@a+np.diag([0.]+12*[alpha]),a.T@y[:,stage]))
        return cls(center,scale,np.stack(weights))

    def apply(self,telemetry,imu,weather,prediction):
        features, ok=harmonic_features(telemetry,imu,weather,prediction)
        x=(features-self.center)/self.scale
        residual=np.einsum('gatj,tjk->gatk',x,self.weights[:,1:])+self.weights[:,0]
        updated=np.array(prediction,copy=True)
        updated[ok,...,2:5]+=residual[ok]
        return updated,ok
