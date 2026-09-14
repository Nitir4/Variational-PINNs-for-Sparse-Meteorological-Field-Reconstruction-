"""Non-physics baselines.

Ordinary kriging is the essential one -- the classical reference a reader asks
about first. It is univariate by construction: each field is interpolated from its
own observations with no knowledge of the others. That is deliberate. The joint
three-output MLP supplies the multivariate control, so any advantage the physics
methods later show cannot be credited to cross-variable coupling alone.

Two implementation choices worth stating:

1. The covariance is fitted by profile maximum likelihood on the SPARSE
   OBSERVATIONS ONLY. Fitting on the dense reference field would hand kriging
   information no deployment has, and would bias the comparison against the
   hypothesis under test.

2. Hyperparameters are fitted once per observation network, pooled over snapshots,
   and then held fixed -- which is what operational optimal interpolation does with
   a seasonal covariance model, and is far more stable than refitting on 7 points
   per map. It also makes the solve cheap: the ordinary-kriging weights depend only
   on where the observations ARE, not what they say, so one factorisation serves
   every snapshot and every field.
"""
from __future__ import annotations
import numpy as np
from scipy.linalg import cho_factor, cho_solve

SQRT3 = np.sqrt(3.0)


def idw(obs_xy, obs_val, qry_xy, power=2.0, eps=1e-9):
    """Inverse distance weighting. Sanity floor only -- not a reported baseline."""
    d = np.linalg.norm(qry_xy[:, None, :] - obs_xy[None, :, :], axis=-1)
    w = 1.0 / np.maximum(d, eps) ** power
    return (w @ np.atleast_2d(obs_val.T).T) / w.sum(1, keepdims=True)


def _matern32(d, ell):
    a = SQRT3 * d / ell
    return (1.0 + a) * np.exp(-a)


def _pdist(a, b):
    return np.linalg.norm(a[:, None, :] - b[None, :, :], axis=-1)


def fit_covariance(obs_xy, Y, ells=None, taus=None):
    """Profile-ML fit of (length scale, nugget ratio) pooled over snapshots.

    Y is (T, n) -- T snapshots observed at the same n locations. The sill has a
    closed form given the correlation matrix, so only two parameters are searched,
    on a grid. No optimiser to fail silently at n = 7.
    """
    Y = np.atleast_2d(Y)
    T, n = Y.shape
    D = _pdist(obs_xy, obs_xy)
    scale = np.median(D[D > 0]) if np.any(D > 0) else 1.0
    ells = ells if ells is not None else np.geomspace(0.15 * scale, 6.0 * scale, 18)
    taus = taus if taus is not None else np.array([1e-6, 1e-4, 1e-3, 1e-2, 1e-1])
    ones = np.ones((n, 1))

    best, best_nll = (ells[len(ells) // 2], 1e-3), np.inf
    for ell in ells:
        R0 = _matern32(D, ell)
        for tau in taus:
            R = R0 + tau * np.eye(n)
            try:
                c = cho_factor(R, lower=True)
            except np.linalg.LinAlgError:
                continue
            Rinv1 = cho_solve(c, ones)
            mu = (ones.T @ cho_solve(c, Y.T)) / (ones.T @ Rinv1)   # GLS mean, (1,T)
            Z = Y.T - ones @ mu
            s2 = float(np.sum(Z * cho_solve(c, Z)) / (n * T))
            logdet = 2.0 * np.sum(np.log(np.diag(c[0])))
            nll = 0.5 * (n * T * np.log(max(s2, 1e-300)) + T * logdet)
            if nll < best_nll:
                best, best_nll = (float(ell), float(tau)), nll
    return best


def kriging_weights(obs_xy, qry_xy, ell, tau):
    """Ordinary-kriging weights. Depend only on geometry, so they are reused across
    every snapshot and every field.

        [ R  1 ] [ w ]   [ r ]
        [ 1' 0 ] [ m ] = [ 1 ]
    """
    n = len(obs_xy)
    R = _matern32(_pdist(obs_xy, obs_xy), ell) + tau * np.eye(n)
    r = _matern32(_pdist(obs_xy, qry_xy), ell)
    A = np.zeros((n + 1, n + 1))
    A[:n, :n] = R
    A[:n, n] = A[n, :n] = 1.0
    b = np.ones((n + 1, len(qry_xy)))
    b[:n] = r
    return np.linalg.solve(A, b)[:n]          # (n, n_query)


def kriging(obs_xy, obs_val, qry_xy, ell=None, tau=None, fit_Y=None):
    """Ordinary kriging. `fit_Y` (T, n) supplies the data the covariance is fitted
    from; when omitted the covariance is fitted from the values being predicted."""
    V = np.atleast_2d(obs_val.T).T
    if ell is None:
        ell, tau = fit_covariance(obs_xy, fit_Y if fit_Y is not None else V.T)
    return kriging_weights(obs_xy, qry_xy, ell, tau).T @ V
