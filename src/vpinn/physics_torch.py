"""The non-dimensional momentum residual, differentiated by autodiff.

    R_u = Ro (u u_x + v u_y) - F v + Pi P_x + E u
    R_v = Ro (u v_x + v v_y) + F u + Pi P_y + E v

all quantities non-dimensional; F = f(lat)/f0 evaluated EXACTLY, not on an f-plane.

The map factor is not optional. The network differentiates with respect to its own
tangent-plane input, and a true zonal derivative needs multiplying by
cos(phi0)/cos(phi). Stage 1 Gate 1d measured the error from omitting it at 3.95% of
dP/dx -- larger than several terms this model is trying to resolve.

`terms` and `flip_f` are how Stage 6 builds deliberately incorrect constraints, so
they live here rather than being reimplemented later against a different code path.
"""
from __future__ import annotations
import numpy as np
import torch


def derivatives(net, x):
    """Returns fields (B,M,3) and d/dx, d/dy each (B,M,3), by reverse-mode autodiff.

    The network is pointwise, so summing an output component over batch and points
    before differentiating gives exactly the per-point derivative.
    """
    x = x.requires_grad_(True)
    f = net(x)
    dx, dy = [], []
    for c in range(f.shape[-1]):
        g = torch.autograd.grad(f[..., c].sum(), x, create_graph=True)[0]
        dx.append(g[..., 0]); dy.append(g[..., 1])
    return f, torch.stack(dx, -1), torch.stack(dy, -1)


def residual(net, x, Ro, Pi, E, F, mx, terms=None, flip_f=False):
    """Non-dimensional residual at the points x. F and mx are (M,) or (B,M)."""
    on = {"advection": True, "coriolis": True, "pressure": True, "drag": True}
    if terms:
        on.update(terms)
    f, dfx, dfy = derivatives(net, x)
    u, v, P = f[..., 0], f[..., 1], f[..., 2]
    ux, vx, Px = (dfx[..., i] * mx for i in range(3))     # map factor on d/dx only
    uy, vy = dfy[..., 0], dfy[..., 1]
    Py = dfy[..., 2]
    Fv = -F if flip_f else F

    Ru = torch.zeros_like(u); Rv = torch.zeros_like(v)
    if on["advection"]:
        Ru = Ru + Ro * (u * ux + v * uy); Rv = Rv + Ro * (u * vx + v * vy)
    if on["coriolis"]:
        Ru = Ru - Fv * v; Rv = Rv + Fv * u
    if on["pressure"]:
        Ru = Ru + Pi * Px; Rv = Rv + Pi * Py
    if on["drag"]:
        Ru = Ru + E * u; Rv = Rv + E * v
    return Ru, Rv


def strong_loss(net, x, **kw):
    Ru, Rv = residual(net, x, **kw)
    return (Ru ** 2 + Rv ** 2).mean()


def smoothness_loss(net, x, mx, **_):
    """The generic-smoothness control: penalises roughness with no physics in it.

    Same tuning protocol as every constraint -- its own lambda grid, selected on
    validation. Matching by loss magnitude instead would be an arbitrary choice, and
    every candidate matching rule disagrees with the others.
    """
    _, dfx, dfy = derivatives(net, x)
    return ((dfx * mx.unsqueeze(-1)) ** 2 + dfy ** 2).mean()


# ---------------------------------------------------------------- weak form
def _fields_and_div(net, X, mx):
    """Fields plus ONLY the derivatives the weak form still needs.

    After integration by parts the pressure carries no derivative at all, and the
    advection keeps derivatives only through the horizontal divergence. That is the
    real, partial order reduction: how much of it is available is controlled by
    whether one is willing to impose div(u) = 0, and Stage 2 measured why that would
    be wrong here (the divergence is signal, not noise).
    """
    X = X.requires_grad_(True)
    f = net(X)
    u, v, P = f[..., 0], f[..., 1], f[..., 2]
    ux = torch.autograd.grad(u.sum(), X, create_graph=True)[0][..., 0] * mx
    vy = torch.autograd.grad(v.sum(), X, create_graph=True)[0][..., 1]
    return u, v, P, ux + vy


def weak_residual(net, X, PHI, PHIX, PHIY, W, area, Ro, Pi, E, F, mx,
                  terms=None, flip_f=False):
    """Weak residual (B, E, K), integrated by parts and normalised by element area.

    X (B, E*Q, 2); PHI/PHIX/PHIY (E, K, Q); W (E, Q); area (E,); F, mx (E, Q).
    Normalising by |Omega_e| makes this a phi-weighted MEAN of the residual, so its
    magnitude is directly comparable to the pointwise strong residual -- without
    that, element size silently rescales lambda and the element sweep becomes a
    disguised lambda sweep.
    """
    on = {"advection": True, "coriolis": True, "pressure": True, "drag": True}
    if terms:
        on.update(terms)
    B = X.shape[0]
    nE, K, Q = PHI.shape          # nE, not E: E is the drag coefficient E~
    u, v, P, div = _fields_and_div(net, X, mx.reshape(1, nE * Q))
    u, v, P, div = (t.reshape(B, nE, Q) for t in (u, v, P, div))
    Fv = -F if flip_f else F

    def ip(g, basis):                      # (B,E,Q) x (E,K,Q) -> (B,E,K)
        return torch.einsum("beq,ekq->bek", g * W.unsqueeze(0), basis)

    Ru = torch.zeros(B, nE, K, device=X.device, dtype=X.dtype)
    Rv = torch.zeros_like(Ru)
    if on["advection"]:
        Ru = Ru - Ro * (ip(u * u * mx, PHIX) + ip(u * v, PHIY) + ip(u * div, PHI))
        Rv = Rv - Ro * (ip(u * v * mx, PHIX) + ip(v * v, PHIY) + ip(v * div, PHI))
    if on["coriolis"]:
        Ru = Ru - ip(Fv * v, PHI); Rv = Rv + ip(Fv * u, PHI)
    if on["pressure"]:
        Ru = Ru - Pi * ip(P * mx, PHIX); Rv = Rv - Pi * ip(P, PHIY)
    if on["drag"]:
        Ru = Ru + E * ip(u, PHI); Rv = Rv + E * ip(v, PHI)
    a = area.reshape(1, nE, 1)
    return Ru / a, Rv / a


def weak_residual_direct(net, X, PHI, W, area, **kw):
    """Same functional, computed WITHOUT integration by parts: integrate the
    pointwise strong residual against phi. Gate 5c requires the two to agree, which
    is what validates the IBP derivation, every sign, and the vanishing of the
    boundary terms. A shared code path would make that check vacuous, so this one
    deliberately reuses `residual`."""
    E, K, Q = PHI.shape
    B = X.shape[0]
    kw = dict(kw); kw["F"] = kw["F"].reshape(E * Q); kw["mx"] = kw["mx"].reshape(E * Q)
    ru, rv = residual(net, X, **kw)
    ru, rv = ru.reshape(B, E, Q), rv.reshape(B, E, Q)
    a = area.reshape(1, E, 1)
    ip = lambda g: torch.einsum("beq,ekq->bek", g * W.unsqueeze(0), PHI) / a
    return ip(ru), ip(rv)


def weak_loss(net, X, **kw):
    Ru, Rv = weak_residual(net, X, **kw)
    return (Ru ** 2 + Rv ** 2).mean()


def averaged_loss(net, X, W, area, **kw):
    """The middle rung: phi = 1, no integration by parts -- pure element averaging.

    phi = 1 does not vanish on the element boundary, so integrating by parts here
    would leave only a boundary flux and say nothing. That is precisely why this rung
    isolates AVERAGING from projection and order reduction: it is the weak form
    stripped of everything except the integral.
    """
    E, Q = W.shape
    B = X.shape[0]
    kw = dict(kw); kw["F"] = kw["F"].reshape(E * Q); kw["mx"] = kw["mx"].reshape(E * Q)
    ru, rv = residual(net, X, **kw)
    ru, rv = ru.reshape(B, E, Q), rv.reshape(B, E, Q)
    a = area.reshape(1, E)
    mu = lambda g: (g * W.unsqueeze(0)).sum(-1) / a
    return (mu(ru) ** 2 + mu(rv) ** 2).mean()
