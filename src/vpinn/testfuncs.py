"""Legendre test functions for the weak form.

    phi_k(xi) = P_{k+1}(xi) - P_{k-1}(xi),   k = 1..p

These vanish at xi = +-1 because P_n(1) = 1 and P_n(-1) = (-1)^n, so both
differences cancel. Tensor-producted in 2D they vanish on the whole element
boundary, which is what kills every boundary term the integration by parts
produces -- the property v5.1 insists on calling boundary-DECOUPLING rather than a
natural boundary condition, since no boundary term is being weakly enforced, it is
simply never generated.

Their derivatives are exact and cheap, via the standard identity

    d/dxi [ P_{k+1} - P_{k-1} ] = (2k+1) P_k

so no numerical differentiation of the basis is needed anywhere.

Everything here is evaluated at FIXED reference quadrature nodes and is independent
of the network, so it is precomputed once in numpy and passed to torch as constants.
"""
from __future__ import annotations
import numpy as np


def legendre(n, x):
    if n == 0:
        return np.ones_like(x)
    if n == 1:
        return x.copy()
    Pm, P = np.ones_like(x), x.copy()
    for k in range(1, n):
        Pm, P = P, ((2 * k + 1) * x * P - k * Pm) / (k + 1)
    return P


def phi_1d(p, xi):
    """(p, n) test functions and their derivatives at nodes xi."""
    f = np.stack([legendre(k + 1, xi) - legendre(k - 1, xi) for k in range(1, p + 1)])
    d = np.stack([(2 * k + 1) * legendre(k, xi) for k in range(1, p + 1)])
    return f, d


def tensor_basis(p, ref):
    """2-D tensor-product basis at reference nodes `ref` (n, 2) in [-1,1]^2.

    Returns PHI, dPHI/dxi, dPHI/deta each (p*p, n).
    """
    xi, eta = ref[:, 0], ref[:, 1]
    fx, dx = phi_1d(p, xi)
    fy, dy = phi_1d(p, eta)
    PHI = (fx[:, None, :] * fy[None, :, :]).reshape(p * p, -1)
    PXI = (dx[:, None, :] * fy[None, :, :]).reshape(p * p, -1)
    PETA = (fx[:, None, :] * dy[None, :, :]).reshape(p * p, -1)
    return PHI, PXI, PETA
