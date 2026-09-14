"""Coordinates, Coriolis, and horizontal gradients.

Design decision, and it matters for everything downstream:

Horizontal gradients are computed with the **spherical metric applied directly**
on the native lat/lon grid, not by projecting to a plane and then differencing.
Projecting first injects map-scale error into the pressure gradient, which is the
one quantity the entire momentum balance is built on. Doing it this way the
gradient is exact on the sphere to the accuracy of the finite difference.

The tangent-plane (x, y) coordinates below are used only as *network inputs* --
a smooth reparametrisation for the MLP to consume. They are never used to compute
a physical derivative. Their map-scale distortion is reported by
`max_map_scale_error` as a Stage 0 diagnostic.
"""
from __future__ import annotations
import numpy as np
from .config import OMEGA, EARTH_R, RHO0


def coriolis(lat_deg):
    """Coriolis parameter f = 2 Omega sin(phi), s^-1."""
    return 2.0 * OMEGA * np.sin(np.deg2rad(lat_deg))


def beta(lat_deg):
    """Meridional gradient of f, s^-1 m^-1."""
    return 2.0 * OMEGA * np.cos(np.deg2rad(lat_deg)) / EARTH_R


def f_fractional_variation(lat_min, lat_max):
    """(f_max - f_min) / f_mid across the domain. f-plane validity check."""
    f_lo, f_hi = coriolis(lat_min), coriolis(lat_max)
    f_mid = coriolis(0.5 * (lat_min + lat_max))
    return float((f_hi - f_lo) / f_mid)


def tangent_plane_xy(lat_deg, lon_deg, lat0, lon0):
    """Local tangent-plane coordinates in metres. Network inputs only."""
    x = EARTH_R * np.cos(np.deg2rad(lat0)) * np.deg2rad(np.asarray(lon_deg) - lon0)
    y = EARTH_R * np.deg2rad(np.asarray(lat_deg) - lat0)
    return x, y


def max_map_scale_error(lat_min, lat_max, lat0):
    """Worst-case relative error of the tangent-plane x scale over the domain."""
    c0 = np.cos(np.deg2rad(lat0))
    return float(max(abs(np.cos(np.deg2rad(lat_min)) / c0 - 1.0),
                     abs(np.cos(np.deg2rad(lat_max)) / c0 - 1.0)))


def _diff4(F, h, axis):
    """Fourth-order centred difference on a uniform grid; second order at the edges.

    Used only to test whether the closure residual is an artefact of the
    differencing scheme (Gate 2a). The domain is computed on a halo and trimmed,
    so the lower-order edges never reach the analysis region.
    """
    F = np.moveaxis(F, axis, 0)
    out = np.empty_like(F)
    out[2:-2] = (F[:-4] - 8 * F[1:-3] + 8 * F[3:-1] - F[4:]) / (12 * h)
    out[:2] = np.gradient(F[:4], h, axis=0)[:2]
    out[-2:] = np.gradient(F[-4:], h, axis=0)[-2:]
    return np.moveaxis(out, 0, axis)


def spherical_grad(field, lat_deg, lon_deg, order=2):
    """Horizontal gradient on the sphere. Returns (dF/dx, dF/dy) in units of F per metre.

    field    : array with shape (..., nlat, nlon)
    lat_deg  : 1-D, **ascending**
    lon_deg  : 1-D, **ascending**

        dF/dx = (1 / (a cos phi)) dF/dlambda
        dF/dy = (1 / a)           dF/dphi
    """
    lat = np.asarray(lat_deg, dtype=np.float64)
    lon = np.asarray(lon_deg, dtype=np.float64)
    if lat[1] < lat[0] or lon[1] < lon[0]:
        raise ValueError("spherical_grad requires ascending lat and lon; "
                         "flip the arrays at load time rather than here")

    lat_rad = np.deg2rad(lat)
    lon_rad = np.deg2rad(lon)
    coslat = np.cos(lat_rad)[:, None]

    if order == 2:
        dF_dlon = np.gradient(field, lon_rad, axis=-1)
        dF_dlat = np.gradient(field, lat_rad, axis=-2)
    elif order == 4:
        dF_dlon = _diff4(field, lon_rad[1] - lon_rad[0], -1)
        dF_dlat = _diff4(field, lat_rad[1] - lat_rad[0], -2)
    else:
        raise ValueError("order must be 2 or 4")

    dF_dx = dF_dlon / (EARTH_R * coslat)
    dF_dy = dF_dlat / EARTH_R
    return dF_dx, dF_dy


def geostrophic_wind(pressure, lat_deg, lon_deg, rho=RHO0):
    """Geostrophic wind from a pressure field.

        u_g = -(1 / (rho f)) dP/dy      v_g = +(1 / (rho f)) dP/dx
    """
    dP_dx, dP_dy = spherical_grad(pressure, lat_deg, lon_deg)
    f = coriolis(lat_deg)[:, None]
    u_g = -dP_dy / (rho * f)
    v_g = dP_dx / (rho * f)
    return u_g, v_g


def cross_isobaric_angle_deg(u, v, u_g, v_g):
    """Signed angle from the geostrophic wind to the actual wind, degrees.

    Positive = counter-clockwise = backed toward low pressure, which is what
    surface friction does in the northern hemisphere.
    """
    cross = u_g * v - v_g * u
    dot = u_g * u + v_g * v
    return np.rad2deg(np.arctan2(cross, dot))


def speed(u, v):
    return np.hypot(u, v)


def map_factor_x(lat_deg, lat0):
    """Zonal map factor for the tangent-plane coordinate.

    x_tangent = a cos(phi0) (lambda - lambda0), so a true zonal arc length element
    is ds_x = (cos phi / cos phi0) dx_tangent. A derivative taken with respect to
    the tangent-plane x therefore needs multiplying by cos(phi0)/cos(phi) to become
    a physical derivative. The meridional factor is exactly 1.

    This removes the 2.35% map-scale error the frozen plan merely documented, at
    the cost of one multiplication.
    """
    return np.cos(np.deg2rad(lat0)) / np.cos(np.deg2rad(lat_deg))


def smooth121(field, passes=1):
    """Separable 1-2-1 binomial filter over the last two axes, edges held.

    Gate 2b: if a mild smoothing changes the normalised closure residual much, the
    residual is dominated by grid-scale noise in the differencing rather than by a
    physical model error.
    """
    F = np.asarray(field, dtype=float)
    for _ in range(passes):
        for ax in (-2, -1):
            G_ = np.moveaxis(F, ax, 0)
            H = G_.copy()
            H[1:-1] = 0.25 * G_[:-2] + 0.5 * G_[1:-1] + 0.25 * G_[2:]
            F = np.moveaxis(H, 0, ax)
    return F
