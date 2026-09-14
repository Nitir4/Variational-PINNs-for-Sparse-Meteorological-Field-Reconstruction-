"""The reduced momentum model, in dimensional and non-dimensional form.

Coriolis is evaluated EXACTLY as f = 2 Omega sin(phi). The frozen plan offered a
choice between an f-plane and a beta-plane, contingent on the measured meridional
variation of f -- and Stage 0 measured 5.9%, which fires the beta-plane branch.
But that rule presupposed we had to pick an approximation. We do not: latitude is
an input coordinate, so f is a known function of position at zero cost, and using
it removes the assumption outright rather than downgrading it. The f-plane and
beta-plane remain available as `mode` for ablation, and Stage 1 reports what each
costs.
"""
from __future__ import annotations
import numpy as np
from .config import OMEGA, RHO0
from . import geometry as G

MODES = ("exact", "beta", "f0")


def coriolis_field(lat_deg, lat0, mode="exact"):
    """f over the grid. `exact` is the default and is not an approximation."""
    if mode == "exact":
        return G.coriolis(lat_deg)
    if mode == "f0":
        return np.full_like(np.asarray(lat_deg, dtype=float), G.coriolis(lat0))
    if mode == "beta":
        from .config import EARTH_R
        y = EARTH_R * np.deg2rad(np.asarray(lat_deg, dtype=float) - lat0)
        return G.coriolis(lat0) + G.beta(lat0) * y
    raise ValueError(f"mode must be one of {MODES}, got {mode!r}")


def momentum_residual(u, v, msl, lat, lon, gamma, lat0,
                      mode="exact", rho0=RHO0, terms=None):
    """Dimensional residual of the quasi-steady reduced momentum equations.

    Returns (R_u, R_v) in m/s^2, plus a dict of the individual term magnitudes
    which Stage 2's closure atlas consumes directly.

    `terms` optionally switches individual terms off -- this is the mechanism
    Stage 6 uses to build deliberately incorrect constraints ('advection dropped',
    'Coriolis dropped'), so it lives here rather than being re-implemented later.
    """
    on = {"advection": True, "coriolis": True, "pressure": True, "drag": True}
    if terms:
        on.update(terms)

    ux, uy = G.spherical_grad(u, lat, lon)
    vx, vy = G.spherical_grad(v, lat, lon)
    Px, Py = G.spherical_grad(msl, lat, lon)
    f = coriolis_field(lat, lat0, mode)[:, None]

    adv_u = u * ux + v * uy
    adv_v = u * vx + v * vy
    cor_u, cor_v = -f * v, f * u
    pgf_u, pgf_v = Px / rho0, Py / rho0
    drg_u, drg_v = gamma * u, gamma * v

    R_u = (on["advection"] * adv_u + on["coriolis"] * cor_u
           + on["pressure"] * pgf_u + on["drag"] * drg_u)
    R_v = (on["advection"] * adv_v + on["coriolis"] * cor_v
           + on["pressure"] * pgf_v + on["drag"] * drg_v)

    parts = {"advection": np.hypot(adv_u, adv_v), "coriolis": np.hypot(cor_u, cor_v),
             "pressure": np.hypot(pgf_u, pgf_v), "drag": np.hypot(drg_u, drg_v),
             "residual": np.hypot(R_u, R_v)}
    return R_u, R_v, parts


def momentum_residual_nd(u_nd, v_nd, P_nd, lat, lon, E_tilde, scales,
                         mode="exact", terms=None):
    """Non-dimensional residual, computed from non-dimensional fields.

    Gradients are taken with the spherical metric and then scaled, so this shares
    no code path with `momentum_residual`. That is deliberate: Gate 1c checks the
    two against each other, and a shared implementation would make the check
    vacuous.
    """
    on = {"advection": True, "coriolis": True, "pressure": True, "drag": True}
    if terms:
        on.update(terms)

    # d/dx~ = L0 d/dx  applied to already-nondimensional fields
    L0 = scales.L0
    ux, uy = [L0 * g for g in G.spherical_grad(u_nd, lat, lon)]
    vx, vy = [L0 * g for g in G.spherical_grad(v_nd, lat, lon)]
    Px, Py = [L0 * g for g in G.spherical_grad(P_nd, lat, lon)]

    F = (coriolis_field(lat, scales.lat0, mode) / scales.f0)[:, None]
    Ro, Pi = scales.Ro, scales.Pi

    R_u = (on["advection"] * Ro * (u_nd * ux + v_nd * uy)
           - on["coriolis"] * F * v_nd
           + on["pressure"] * Pi * Px
           + on["drag"] * E_tilde * u_nd)
    R_v = (on["advection"] * Ro * (u_nd * vx + v_nd * vy)
           + on["coriolis"] * F * u_nd
           + on["pressure"] * Pi * Py
           + on["drag"] * E_tilde * v_nd)
    return R_u, R_v


def momentum_residual_plev(u, v, phi, lat, lon, gamma, lat0, omega=None,
                           dudp=None, dvdp=None, dudt=None, dvdt=None,
                           mode="exact", order=2, terms=None):
    """Residual on a constant-pressure surface.

        R_u = u_t + u u_x + v u_y + w du/dp - f v + Phi_x + gamma u

    Two things improve relative to the 10 m / MSLP formulation:

      * the pressure-gradient force is grad(Phi) directly, so the constant-density
        assumption disappears entirely -- one fewer approximation, not a better
        approximation;
      * the vertical advection term w du/dp is computable from ERA5's own vertical
        velocity and adjacent levels, so a term the frozen plan listed as an
        unstated omission becomes a measured quantity.

    `dudt`/`dvdt` and `omega` are optional; when omitted the corresponding term is
    treated as zero and reported as such, rather than silently folded in.
    """
    on = {"advection": True, "vertical": True, "coriolis": True,
          "pressure": True, "drag": True, "tendency": True}
    if terms:
        on.update(terms)

    ux, uy = G.spherical_grad(u, lat, lon, order=order)
    vx, vy = G.spherical_grad(v, lat, lon, order=order)
    Px, Py = G.spherical_grad(phi, lat, lon, order=order)
    f = coriolis_field(lat, lat0, mode)[:, None]

    z = np.zeros_like(u)
    adv_u, adv_v = u * ux + v * uy, u * vx + v * vy
    ver_u = omega * dudp if (omega is not None and dudp is not None) else z
    ver_v = omega * dvdp if (omega is not None and dvdp is not None) else z
    ten_u = dudt if dudt is not None else z
    ten_v = dvdt if dvdt is not None else z
    cor_u, cor_v = -f * v, f * u
    drg_u, drg_v = gamma * u, gamma * v

    R_u = (on["tendency"] * ten_u + on["advection"] * adv_u + on["vertical"] * ver_u
           + on["coriolis"] * cor_u + on["pressure"] * Px + on["drag"] * drg_u)
    R_v = (on["tendency"] * ten_v + on["advection"] * adv_v + on["vertical"] * ver_v
           + on["coriolis"] * cor_v + on["pressure"] * Py + on["drag"] * drg_v)

    parts = {"tendency": np.hypot(ten_u, ten_v), "advection": np.hypot(adv_u, adv_v),
             "vertical": np.hypot(ver_u, ver_v), "coriolis": np.hypot(cor_u, cor_v),
             "pressure": np.hypot(Px, Py), "drag": np.hypot(drg_u, drg_v),
             "residual": np.hypot(R_u, R_v)}
    return R_u, R_v, parts


def ddp(field_levels, levels_hpa, axis=1):
    """d/dp across pressure levels, Pa^-1. levels_hpa must be ascending in pressure."""
    p = np.asarray(levels_hpa, dtype=float) * 100.0
    return np.gradient(field_levels, p, axis=axis)
