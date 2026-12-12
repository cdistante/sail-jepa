"""Dissipative JEPA-conditioned residual loads for the existing Fossen NMPC.

The representation estimates corrections to three nominal damping bases.
It does not replace navigation or predict commands. Constant coefficients are
a nested, context-free calibration baseline, not evidence for JEPA itself.
"""
import numpy as np
import torch
from world.fossen_6dof import Fossen6DOFParameters


def damping_basis(features, parameters=None):
    p = parameters or Fossen6DOFParameters()
    f = np.asarray(features)
    u, v, r, h = f[..., 0], f[..., 1], f[..., 5], f[..., 14]
    table = np.array(p.surge_resistance_table)
    speed = np.abs(u)
    if len(table):
        resistance = np.interp(speed, table[:, 0], table[:, 1])
        resistance = np.where(speed < table[0, 0], table[0, 1]*speed/table[0, 0], resistance)
        resistance = np.where(speed > table[-1, 0], table[-1, 1]*(speed/table[-1, 0])**2, resistance)*np.sign(u)
    else:
        resistance = (p.linear_surge_damping+p.quadratic_surge_damping*speed)*u
    wave = 1+p.wave_damping_per_metre*h
    return -wave[..., None]*np.stack((resistance,
        (p.linear_sway_damping+p.quadratic_sway_damping*np.abs(v))*v,
        (p.linear_yaw_damping+p.quadratic_yaw_damping*np.abs(r))*r), -1)


def symbolic_residual(coefficients):
    import casadi as ca
    p = Fossen6DOFParameters()
    f = ca.SX.sym('features', 18)
    u, v, r = f[0], f[1], f[5]
    speed = ca.fabs(u)
    table = p.surge_resistance_table
    resistance = table[-1][1]*(speed/table[-1][0])**2
    for (lo, rlo), (hi, rhi) in reversed(list(zip(table[:-1], table[1:]))):
        resistance = ca.if_else(speed <= hi, rlo+(speed-lo)*(rhi-rlo)/(hi-lo), resistance)
    resistance = ca.if_else(speed <= table[0][0], table[0][1]*u/table[0][0], ca.sign(u)*resistance)
    wave = 1+p.wave_damping_per_metre*f[14]
    c = ca.DM(coefficients)
    loads = -wave*ca.vertcat(c[0]*resistance,
        c[1]*(p.linear_sway_damping+p.quadratic_sway_damping*ca.fabs(v))*v,
        0, 0, 0, c[2]*(p.linear_yaw_damping+p.quadratic_yaw_damping*ca.fabs(r))*r)
    return ca.Function('jepa_dissipative_residual', [f], [loads])


def context_latent(model, arm, images):
    z = model.encode(images[:, :16])
    if arm == 'h_jepa':
        return torch.cat((z, model.upper_encoder(z)), -1)
    return z.flatten(1)


def fit_head(latents, basis, targets, ridge=.1):
    """Weighted residual regression; constant and contextual terms compete fairly."""
    z = np.asarray(latents, dtype=np.float64)
    mean, scale = z.mean(0), np.maximum(z.std(0), 1e-5)
    design = np.c_[np.ones(len(z)), (z-mean)/scale]
    weights = []
    for j in range(3):
        normalizer = max(np.sqrt(np.mean(basis[:, j]**2)), 1e-8)
        a = design*(basis[:, j]/normalizer)[:, None]
        y = targets[:, j]/normalizer
        penalty = np.eye(design.shape[1])*ridge
        penalty[0, 0] = 0
        weights.append(np.linalg.solve(a.T@a+penalty, a.T@y))
    return dict(mean=mean.tolist(), scale=scale.tolist(), weights=np.array(weights).T.tolist())


def predict_head(head, latents):
    z = (np.asarray(latents)-head['mean'])/head['scale']
    # Nonnegative bounded additional damping cannot inject mechanical energy.
    return np.clip(np.c_[np.ones(len(z)), z]@np.asarray(head['weights']), 0., 1.)
