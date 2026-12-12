"""Portable analytic exports of the project's additive B-spline residual KAN.

This is not pykan.auto_symbolic. It offers an exact piecewise cubic export and
a smaller polynomial distillation, with acceptance decided on held-out data.
CasADi is an optional dependency, imported only by the symbolic entry points.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .kan_residual import FEATURE_NAMES, LOAD_NAMES, SplineKANResidual, _basis


def spline_function(model: SplineKANResidual):
    """Export the actual clipped spline; exact values, C2 at interior knots.

    Clipping at the training bounds can introduce derivative discontinuities.
    No claim of global smoothness is made for this exact export.
    """
    import casadi as ca
    x = ca.SX.sym('features', len(FEATURE_NAMES))
    raw = ca.DM(model.bias)
    for j in range(len(FEATURE_NAMES)):
        span = model.upper[j] - model.lower[j]
        if span == 0:
            raw += ca.DM((model.coefficients[j, :3] * np.array([1, 4, 1])[:, None]).sum(0) / 6)
            continue
        z = ca.fmin(ca.fmax((x[j] - model.lower[j]) / span, 0), 1) * model.intervals
        pieces = []
        for k in range(model.intervals):
            f = z - k
            weights = ca.vertcat((1-f)**3, 4-6*f*f+3*f**3, 1+3*f+3*f*f-3*f**3, f**3) / 6
            pieces.append(ca.DM(model.coefficients[j, k:k+4].T) @ weights)
        edge = pieces[-1]
        for k in reversed(range(model.intervals - 1)):
            edge = ca.if_else(z < k+1, pieces[k], edge)
        raw += edge
    return ca.Function('kan_residual', [x], [ca.DM(model.limits) * ca.tanh(raw)])


class PolynomialKANResidual:
    """Distilled edges in normalized coordinates, with the original tanh caps.

    No clipping: polynomial + tanh is smooth. Predictions outside the training
    box are extrapolations, and must be monitored by the caller.
    """
    def __init__(self, lower, upper, limits, coefficients, bias):
        self.lower, self.upper, self.limits, self.coefficients, self.bias = (
            np.asarray(a, dtype=float) for a in (lower, upper, limits, coefficients, bias))
        if (self.lower.shape != (18,) or self.upper.shape != (18,) or self.limits.shape != (6,)
                or self.bias.shape != (6,) or self.coefficients.ndim != 3
                or self.coefficients.shape[0] != 18 or self.coefficients.shape[2] != 6
                or not all(np.isfinite(a).all() for a in
                           (self.lower, self.upper, self.limits, self.coefficients, self.bias))
                or np.any(self.upper < self.lower) or np.any(self.limits <= 0)):
            raise ValueError('Invalid distilled KAN arrays')

    def predict(self, features):
        x = np.asarray(features, dtype=float)
        if x.ndim not in (1, 2) or x.shape[-1] != 18 or not np.isfinite(x).all():
            raise ValueError('Expected finite [18] or [batch,18] features')
        span = self.upper-self.lower
        z = 2*np.divide(x-self.lower, span, out=np.zeros_like(x), where=span != 0)-1
        raw = np.broadcast_to(self.bias, (*x.shape[:-1], 6)).copy()
        for k in range(self.coefficients.shape[1]):
            raw += np.einsum('...j,jq->...q', z**k, self.coefficients[:, k])
        return self.limits*np.tanh(raw)

    def casadi_function(self):
        import casadi as ca
        x = ca.SX.sym('features', 18)
        raw = ca.DM(self.bias)
        for j, span in enumerate(self.upper-self.lower):
            z = 2*(x[j]-self.lower[j])/span-1 if span else -1
            edge = ca.DM.zeros(6)
            for k in reversed(range(self.coefficients.shape[1])):
                edge = edge*z + ca.DM(self.coefficients[j, k])
            raw += edge
        return ca.Function('kan_residual', [x], [ca.DM(self.limits)*ca.tanh(raw)])

    def save(self, path):
        data = dict(format='maritime_world.distilled_kan.v1', features=FEATURE_NAMES,
                    loads=LOAD_NAMES, lower=self.lower.tolist(), upper=self.upper.tolist(),
                    limits=self.limits.tolist(), coefficients=self.coefficients.tolist(), bias=self.bias.tolist())
        Path(path).write_text(json.dumps(data, indent=2, allow_nan=False)+'\n')

    @classmethod
    def load(cls, path):
        data = json.loads(Path(path).read_text())
        if (data['format'] != 'maritime_world.distilled_kan.v1' or data['features'] != list(FEATURE_NAMES)
                or data['loads'] != list(LOAD_NAMES)):
            raise ValueError('Incompatible distilled KAN schema')
        return cls(*(data[k] for k in ('lower', 'upper', 'limits', 'coefficients', 'bias')))


def distill_polynomial(model: SplineKANResidual, degree=5, samples=257):
    """Least-squares compression of each trained edge, not a refit to labels."""
    if not 1 <= degree <= 9 or samples < degree+1:
        raise ValueError('Use degree 1..9 and sufficient edge samples')
    z = np.linspace(-1, 1, samples)
    x = model.lower + (z[:, None]+1)/2*(model.upper-model.lower)
    indices, weights = _basis(x, model.lower, model.upper, model.intervals)
    edges = (model.coefficients[np.arange(18)[None, :, None], indices] * weights[..., None]).sum(2)
    coefficients = np.zeros((18, degree+1, 6))
    for j in range(18):
        coefficients[j] = np.polynomial.polynomial.polyfit(z, edges[:, j], degree)
    return PolynomialKANResidual(model.lower, model.upper, model.limits, coefficients, model.bias)


def export_functions(function, directory):
    """Save CasADi functions and compilable C for values, Jacobian and Hessians."""
    import casadi as ca
    directory = Path(directory).resolve()
    directory.mkdir(parents=True, exist_ok=True)
    x = ca.SX.sym('features', 18)
    y = function(x)
    jac = ca.Function('kan_jacobian', [x], [ca.jacobian(y, x)])
    hess = ca.Function('kan_hessians', [x], [ca.vertcat(*(ca.hessian(y[i], x)[0] for i in range(6)))])
    generator = ca.CodeGenerator('kan_equations.c', {'with_header': True})
    for f in (function, jac, hess):
        f.save(str(directory / (f.name()+'.casadi')))
        generator.add(f)
    generator.generate(str(directory)+'/')
