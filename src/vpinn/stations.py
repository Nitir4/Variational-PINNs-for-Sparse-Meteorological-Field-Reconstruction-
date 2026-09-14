"""GHCNh station inventory.

Only station *locations* are used. No GHCNh observations enter this project:
the reference field is ERA5, and ERA5 has already assimilated these stations, so
scoring reanalysis against the observations that produced it would be circular.
Locations carry the realistic clustering and gaps of a real network without
importing that circularity.
"""
from __future__ import annotations
import io
from pathlib import Path
import numpy as np
import pandas as pd
from .config import GHCNH_STATION_LIST, DATA_RAW, DOMAIN

_CACHE = DATA_RAW / "ghcnh-station-list.csv"


def fetch_inventory(force: bool = False) -> pd.DataFrame:
    if force or not _CACHE.exists():
        import urllib.request
        with urllib.request.urlopen(GHCNH_STATION_LIST, timeout=120) as r:
            _CACHE.write_bytes(r.read())
    return pd.read_csv(_CACHE, low_memory=False)


def stations_in_domain(domain=DOMAIN, us_only: bool = True) -> pd.DataFrame:
    """Stations inside the analysis domain (no halo -- observations live in the
    domain the reconstruction is scored on)."""
    df = fetch_inventory()
    m = (
        df["LATITUDE"].between(domain.lat_min, domain.lat_max)
        & df["LONGITUDE"].between(domain.lon_min, domain.lon_max)
        & df["LATITUDE"].notna() & df["LONGITUDE"].notna()
    )
    if us_only:
        m &= df["GHCN_ID"].astype(str).str.startswith("US")
    out = df.loc[m, ["GHCN_ID", "LATITUDE", "LONGITUDE", "ELEVATION", "STATE", "NAME", "ICAO"]]
    return out.reset_index(drop=True)


def elevation_summary(df: pd.DataFrame) -> dict:
    z = pd.to_numeric(df["ELEVATION"], errors="coerce").to_numpy(dtype=float)
    z = z[np.isfinite(z) & (z > -500)]
    return {
        "n_with_elevation": int(z.size),
        "min_m": float(np.min(z)), "max_m": float(np.max(z)),
        "spread_m": float(np.ptp(z)),
        "p05_m": float(np.percentile(z, 5)), "p95_m": float(np.percentile(z, 95)),
        "iqr_spread_m": float(np.percentile(z, 75) - np.percentile(z, 25)),
    }
