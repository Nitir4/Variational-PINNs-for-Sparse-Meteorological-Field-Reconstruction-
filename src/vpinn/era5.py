"""ARCO-ERA5 access.

Public GCS zarr, no credentials and no request queue. Cached to .npz so the
network round-trip happens once.

Convention enforced here and relied on everywhere downstream: latitude and
longitude are returned **ascending**, and longitude is in [-180, 180). The store
serves descending latitude on a 0-360 longitude grid, and getting that flip wrong
is a silent sign error in every gradient, so it is fixed once, at load.
"""
from __future__ import annotations
import warnings
from pathlib import Path
import numpy as np
from .config import ERA5_STORE, ERA5_SURFACE_VARS, DATA_RAW, DOMAIN


def open_store():
    import xarray as xr
    warnings.filterwarnings("ignore")
    return xr.open_zarr(ERA5_STORE, chunks=None, storage_options={"token": "anon"})


def _to_360(lon):
    return lon % 360.0


def fetch_surface(times, domain=DOMAIN, cache_name="era5_surface.npz", force=False):
    """Fetch 10 m wind and MSLP over the halo'd domain for the given times.

    Returns a dict with keys: lat, lon, time, u10, v10, msl, z_surface.
    Fields have shape (n_time, n_lat, n_lon), lat/lon ascending.
    """
    cache = DATA_RAW / cache_name
    if cache.exists() and not force:
        d = np.load(cache, allow_pickle=False)
        return {k: d[k] for k in d.files}

    import xarray as xr
    lat_lo, lat_hi, lon_lo, lon_hi = domain.with_halo()
    ds = open_store()

    # store latitude descends 90 -> -90, so the slice runs high to low
    sub = ds.sel(
        latitude=slice(lat_hi, lat_lo),
        longitude=slice(_to_360(lon_lo), _to_360(lon_hi)),
    )

    tsel = sub.sel(time=np.array(times, dtype="datetime64[ns]"))
    out = {}
    for name, key in zip(ERA5_SURFACE_VARS, ("u10", "v10", "msl")):
        print(f"  fetching {name} ...", flush=True)
        out[key] = np.asarray(tsel[name].values, dtype=np.float64)

    print("  fetching geopotential_at_surface ...", flush=True)
    zs = sub["geopotential_at_surface"]
    if "time" in zs.dims:
        zs = zs.isel(time=0)
    out["z_surface"] = np.asarray(zs.values, dtype=np.float64)

    lat = np.asarray(sub.latitude.values, dtype=np.float64)
    lon = np.asarray(sub.longitude.values, dtype=np.float64)
    lon = np.where(lon > 180.0, lon - 360.0, lon)

    # flip to ascending latitude, once, here
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        for k in ("u10", "v10", "msl"):
            out[k] = out[k][:, ::-1, :]
        out["z_surface"] = out["z_surface"][::-1, :]

    order = np.argsort(lon)
    if not np.all(order == np.arange(lon.size)):
        lon = lon[order]
        for k in ("u10", "v10", "msl"):
            out[k] = out[k][:, :, order]
        out["z_surface"] = out["z_surface"][:, order]

    out["lat"] = lat
    out["lon"] = lon
    out["time"] = np.array(times, dtype="datetime64[ns]").astype("int64")

    np.savez_compressed(cache, **out)
    print(f"  cached -> {cache}  ({cache.stat().st_size/1e6:.1f} MB)")
    return out


def trim_halo(fields, domain=DOMAIN):
    """Drop the halo, leaving the analysis domain. Call AFTER computing gradients."""
    lat, lon = fields["lat"], fields["lon"]
    mi = (lat >= domain.lat_min) & (lat <= domain.lat_max)
    mj = (lon >= domain.lon_min) & (lon <= domain.lon_max)
    out = {"lat": lat[mi], "lon": lon[mj]}
    if "time" in fields:
        out["time"] = fields["time"]
    for k, v in fields.items():
        if k in ("lat", "lon", "time"):
            continue
        out[k] = v[..., mi, :][..., :, mj]
    return out


def fetch_vars(times, varnames, domain=DOMAIN, cache_name=None, force=False):
    """Fetch arbitrary surface variables over the halo'd domain. Same conventions
    as fetch_surface: ascending lat/lon, shape (n_time, n_lat, n_lon)."""
    cache = DATA_RAW / (cache_name or f"era5_{'_'.join(v[:8] for v in varnames)}.npz")
    if cache.exists() and not force:
        d = np.load(cache, allow_pickle=False)
        return {k: d[k] for k in d.files}

    lat_lo, lat_hi, lon_lo, lon_hi = domain.with_halo()
    ds = open_store()
    sub = ds.sel(latitude=slice(lat_hi, lat_lo),
                 longitude=slice(_to_360(lon_lo), _to_360(lon_hi)))
    tsel = sub.sel(time=np.array(times, dtype="datetime64[ns]"))

    out = {}
    for v in varnames:
        print(f"  fetching {v} ...", flush=True)
        out[v] = np.asarray(tsel[v].values, dtype=np.float64)

    lat = np.asarray(sub.latitude.values, dtype=np.float64)
    lon = np.asarray(sub.longitude.values, dtype=np.float64)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        for v in varnames:
            out[v] = out[v][:, ::-1, :]
    order = np.argsort(lon)
    if not np.all(order == np.arange(lon.size)):
        lon = lon[order]
        for v in varnames:
            out[v] = out[v][:, :, order]
    out["lat"], out["lon"] = lat, lon
    np.savez_compressed(cache, **out)
    return out


def fetch_plev(times, varnames, levels, domain=DOMAIN, cache_name=None, force=False):
    """Fetch pressure-level variables. Same conventions as fetch_surface.

    NOTE ON COST: the store is chunked (1, 37, 721, 1440), so every read pulls all
    37 levels of a global field -- 154 MB -- no matter how few levels are wanted.
    Level subsetting saves disk, never bandwidth. Fetch every level you might want
    in one pass; going back for another level costs the same as the first.
    """
    cache = DATA_RAW / (cache_name or "era5_plev.npz")
    if cache.exists() and not force:
        d = np.load(cache, allow_pickle=False)
        return {k: d[k] for k in d.files}

    lat_lo, lat_hi, lon_lo, lon_hi = domain.with_halo()
    ds = open_store()
    sub = ds.sel(latitude=slice(lat_hi, lat_lo),
                 longitude=slice(_to_360(lon_lo), _to_360(lon_hi)))
    tsel = sub.sel(time=np.array(times, dtype="datetime64[ns]"))

    all_lev = np.asarray(sub.level.values)
    keep = np.array([int(np.where(all_lev == L)[0][0]) for L in levels])

    out = {}
    for v in varnames:
        print(f"  fetching {v} ({len(times)} times, all 37 levels per read) ...", flush=True)
        out[v] = np.asarray(tsel[v].values, dtype=np.float64)[:, keep]

    lat = np.asarray(sub.latitude.values, dtype=np.float64)
    lon = np.asarray(sub.longitude.values, dtype=np.float64)
    lon = np.where(lon > 180.0, lon - 360.0, lon)
    if lat[0] > lat[-1]:
        lat = lat[::-1]
        for v in varnames:
            out[v] = out[v][:, :, ::-1, :]
    order = np.argsort(lon)
    if not np.all(order == np.arange(lon.size)):
        lon = lon[order]
        for v in varnames:
            out[v] = out[v][:, :, :, order]

    out["lat"], out["lon"] = lat, lon
    out["level"] = np.asarray(levels, dtype=np.float64)
    out["time"] = np.array(times, dtype="datetime64[ns]").astype("int64")
    np.savez_compressed(cache, **out)
    print(f"  cached -> {cache} ({cache.stat().st_size/1e6:.1f} MB)")
    return out


def load_cached(cache_name):
    """Load a previously fetched .npz box. Raises if it was never fetched."""
    cache = DATA_RAW / cache_name
    if not cache.exists():
        raise FileNotFoundError(f"{cache} not fetched yet")
    d = np.load(cache, allow_pickle=False)
    return {k: d[k] for k in d.files}
