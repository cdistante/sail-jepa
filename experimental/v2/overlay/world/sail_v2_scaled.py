"""Follow-up projection. One scale per decision retains relative score differences."""
import numpy as np
from .sail_v2_nmpc import CFG
from .sail_jepa_nmpc_revised import fit_local_objective, forecast_hessian, quadratic_basis


def scaled_correction(correction, coordinates, valid=None):
    """Preserve score order before PSD fitting and account for deployed scaling.

    A single positive gain multiplies both the desired correction and the fit.
    The gain enforces the requested score range and coefficient budget. It is
    never chosen from the fitting error or the realized plant costs.
    """
    z, xy = np.asarray(correction, dtype=float), np.asarray(coordinates, dtype=float)
    mask = np.ones(9, dtype=bool) if valid is None else np.asarray(valid, dtype=bool)
    zero = np.zeros(6)
    if z.shape != (9,) or xy.shape != (9,2) or mask.shape != (9,):
        raise ValueError('Expected nine corrections, xy coordinates and a validity mask')
    if not np.isfinite(z[mask]).all() or not np.isfinite(xy[mask]).all():
        return zero, 'nonfinite_forecast', None
    if mask.sum()<6 or np.linalg.matrix_rank(quadratic_basis(xy[mask])) < 6:
        return zero, 'insufficient_safe_grid', None
    if np.max(abs(xy[mask])) > 1.00001:
        return zero, 'outside_grid', None
    centered = z[mask] - z[mask].mean()
    target = np.zeros(9)
    target[mask] = centered
    beta, _ = fit_local_objective(target, np.inf, coordinates=xy, variant='revised',
                                  flap_regularization=CFG.flap_regularization, valid=mask)
    gain = CFG.cost_limit/max(CFG.cost_limit, float(abs(centered).max()), float(abs(beta).sum()))
    beta *= gain
    error = float(np.std(quadratic_basis(xy[mask]) @ beta - gain*centered))
    if (not np.isfinite(error) or not np.isfinite(beta).all() or abs(beta).sum() > CFG.cost_limit + 1.e-12
            or np.linalg.eigvalsh(forecast_hessian(beta))[0] < -1.e-10):
        return zero, 'invalid_projection', None
    if error > CFG.local_fit_limit:
        return zero, 'local_forecast_fit', error
    if np.max(abs(beta)) < 1.e-7:
        return zero, 'flat_forecast', error
    return beta, 'active', error
