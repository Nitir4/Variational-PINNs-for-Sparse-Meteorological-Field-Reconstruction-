"""Stage 0 -- derive the expected wind reduction from first principles.

Gate 0c compared the measured speed ratio against a remembered textbook band of
0.55-0.85. That band is a marine / smooth-surface figure. Rather than move the
threshold to fit the data -- which is the exact failure this gate exists to
prevent -- derive the expectation independently from ERA5's own surface fields.

Two relations, both standard:

  surface layer     U(10) = (u* / k) ln(10 / z0)
  geostrophic drag  G     = (u* / k) sqrt[ (ln(u* / (f z0)) - A)^2 + B^2 ]
                    sin a = B u* / (k G)                    A = 1.8, B = 4.5

giving a predicted reduction factor c = U(10)/G and turning angle a that depend
only on z0, u* and f. If the measured Ekman fit matches that prediction, the
pipeline is correct and the original threshold was simply wrong for this surface.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, geometry as G

KAPPA, A_DL, B_DL = 0.4, 1.8, 4.5
HOURS = [12, 18, 21]
VARS = ("forecast_surface_roughness", "friction_velocity", "boundary_layer_height")


def ekman_fit(u, v, ug, vg):
    """Least squares V = c R(alpha) Vg. Returns (c, alpha_deg, R2)."""
    M = np.concatenate([np.stack([ug.ravel(), -vg.ravel()], 1),
                        np.stack([vg.ravel(), ug.ravel()], 1)])
    b = np.concatenate([u.ravel(), v.ravel()])
    (p, q), *_ = np.linalg.lstsq(M, b, rcond=None)
    r2 = 1 - ((b - M @ [p, q]) ** 2).sum() / ((b - b.mean()) ** 2).sum()
    return float(np.hypot(p, q)), float(np.degrees(np.arctan2(q, p))), float(r2)


def drag_law(u_star, z0, f):
    """Predicted (c, alpha_deg) from the geostrophic drag law."""
    z0 = np.clip(z0, 1e-4, 5.0)
    G_pred = (u_star / KAPPA) * np.sqrt((np.log(u_star / (f * z0)) - A_DL) ** 2 + B_DL ** 2)
    U10 = (u_star / KAPPA) * np.log(10.0 / z0)
    c = U10 / G_pred
    sin_a = np.clip(B_DL * u_star / (KAPPA * G_pred), -1, 1)
    return c, np.degrees(np.arcsin(sin_a))


def main() -> int:
    dates = pd.to_datetime(json.loads(
        (C.DATA_INTERIM / "snapshots.json").read_text())["times"]).normalize()
    f0 = G.coriolis(C.LAT0)
    rows = []

    for h in HOURS:
        times = [(d + pd.Timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%S") for d in dates]
        surf = era5.fetch_surface(times, cache_name=f"era5_surface_{h:02d}z.npz")
        aux = era5.fetch_vars(times, VARS, cache_name=f"era5_aux_{h:02d}z.npz")

        ug, vg = G.geostrophic_wind(surf["msl"], surf["lat"], surf["lon"])
        full = dict(surf); full["u_g"] = ug; full["v_g"] = vg
        for v in VARS:
            full[v] = aux[v]
        d = era5.trim_halo(full)

        c_fit, a_fit, r2 = ekman_fit(d["u10"], d["v10"], d["u_g"], d["v_g"])
        z0 = d["forecast_surface_roughness"]
        us = d["friction_velocity"]
        blh = d["boundary_layer_height"]
        c_pred, a_pred = drag_law(us, z0, f0)

        # independent check that ERA5's own surface layer is log-law consistent
        U10_log = (us / KAPPA) * np.log(10.0 / np.clip(z0, 1e-4, 5.0))
        U10_era = G.speed(d["u10"], d["v10"])
        loglaw_r = float(np.corrcoef(U10_log.ravel(), U10_era.ravel())[0, 1])
        loglaw_bias = float(np.median(U10_log / np.maximum(U10_era, .1)))

        rows.append(dict(utc=h, local=(h - 6) % 24,
                         c_measured=c_fit, alpha_measured=a_fit, r2=r2,
                         c_predicted=float(np.median(c_pred)),
                         alpha_predicted=float(np.median(a_pred)),
                         z0_median_m=float(np.median(z0)),
                         ustar_median=float(np.median(us)),
                         blh_median_m=float(np.median(blh)),
                         loglaw_corr=loglaw_r, loglaw_ratio=loglaw_bias))
        r = rows[-1]
        print(f"\n{h:02d} UTC ({r['local']:02d}:00 local)")
        print(f"  measured    c = {c_fit:.3f}   alpha = {a_fit:+.1f} deg   R2 = {r2:.3f}")
        print(f"  drag law    c = {r['c_predicted']:.3f}   alpha = {r['alpha_predicted']:+.1f} deg"
              f"   (from ERA5 z0 = {r['z0_median_m']:.3f} m, u* = {r['ustar_median']:.3f} m/s)")
        print(f"  agreement   c  {c_fit/r['c_predicted']:.2f}x predicted,"
              f"   alpha {a_fit - r['alpha_predicted']:+.1f} deg offset")
        print(f"  log-law     corr(U10_loglaw, U10_ERA5) = {loglaw_r:.3f}, "
              f"median ratio {loglaw_bias:.2f}")
        print(f"  BL height   median {r['blh_median_m']:.0f} m")

    df = pd.DataFrame(rows)
    df.to_csv(C.OUT_TAB / "stage0_draglaw.csv", index=False)
    best = df.loc[df.blh_median_m.idxmax()]
    print(f"\n  deepest boundary layer: {int(best.utc):02d} UTC "
          f"({int(best.local):02d}:00 local, {best.blh_median_m:.0f} m) "
          f"-- most well-mixed, most defensible for a single constant drag")
    print(f"  table -> {C.OUT_TAB/'stage0_draglaw.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
