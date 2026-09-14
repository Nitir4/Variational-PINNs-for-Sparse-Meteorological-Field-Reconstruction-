"""Station sampling, convex-hull classification, and grid-to-point interpolation.

The observation network is the real GHCNh station geometry inside the domain, so
the clustering and gaps are those of an actual network rather than a random draw.
Only the LOCATIONS are real: values come from ERA5. Using GHCNh observations while
scoring against ERA5 would be circular, because ERA5 assimilated those stations.
"""
from __future__ import annotations
import numpy as np
import pandas as pd
from scipy.spatial import Delaunay
from .config import DATA_INTERIM


def load_stations():
    df = pd.read_csv(DATA_INTERIM / "stations_domain.csv")
    return df["LATITUDE"].to_numpy(float), df["LONGITUDE"].to_numpy(float)


def draw(n_total, n_keep, seed):
    """One sampling realisation: which stations are observed."""
    return np.sort(np.random.default_rng(seed).choice(n_total, n_keep, replace=False))


def bilinear(field, lat, lon, plat, plon):
    """Bilinear interpolation of a (..., nlat, nlon) field to scattered points.

    lat/lon must be ascending and uniformly spaced (the ERA5 grid is).
    """
    dlat, dlon = lat[1] - lat[0], lon[1] - lon[0]
    fi = np.clip((plat - lat[0]) / dlat, 0, len(lat) - 1.000001)
    fj = np.clip((plon - lon[0]) / dlon, 0, len(lon) - 1.000001)
    i0, j0 = np.floor(fi).astype(int), np.floor(fj).astype(int)
    wi, wj = fi - i0, fj - j0
    f = np.asarray(field)
    return (f[..., i0, j0] * (1 - wi) * (1 - wj) + f[..., i0 + 1, j0] * wi * (1 - wj)
            + f[..., i0, j0 + 1] * (1 - wi) * wj + f[..., i0 + 1, j0 + 1] * wi * wj)


def inside_hull(px, py, qx, qy):
    """Boolean mask: which query points lie inside the convex hull of the sample.

    Interior and exterior are fundamentally different problems -- outside the hull
    kriging reverts to its mean while a physical constraint can still propagate
    structure -- so every metric is reported split on this.
    """
    pts = np.column_stack([px, py])
    if len(pts) < 3:
        return np.zeros(np.size(qx), bool)
    try:
        return Delaunay(pts).find_simplex(
            np.column_stack([np.ravel(qx), np.ravel(qy)])) >= 0
    except Exception:
        return np.zeros(np.size(qx), bool)
