"""Gate 0 -- verify the coordinate, gradient and sign pipeline against physics.

Four checks, in increasing order of what they can catch:

  0a  gradient operator vs an analytic field on the sphere       (numerics)
  0b  geostrophic sign convention vs an idealised NH low         (sign/hemisphere)
  0c  ERA5 10 m wind vs geostrophic wind from ERA5 MSLP          (the physical gate)
  0d  0c's scale factor vs an independent geostrophic drag law   (absolute check)

0a and 0b exist so that a 0c failure is diagnosable: without them a bad number
tells you something is wrong but not what. 0d exists because the first version of
this gate compared the measured wind reduction against a remembered textbook band
instead of against a prediction, and the band was wrong for this surface.

0c fits the rotation-aware model  V = c . R(alpha) . Vg  by least squares. That is
the correct form of the test: component-wise corr(u, u_g) is confounded by the
rotation, because u mixes u_g and v_g whenever the turning angle is non-zero.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, geometry as G

KAPPA, A_DL, B_DL = 0.4, 1.8, 4.5
AUX_VARS = ("forecast_surface_roughness", "friction_velocity", "boundary_layer_height")
RESULTS = {}


def ekman_fit(u, v, ug, vg):
    """Least squares V = c R(alpha) Vg. Linear in (p, q) with c = |p+iq|."""
    M = np.concatenate([np.stack([ug.ravel(), -vg.ravel()], 1),
                        np.stack([vg.ravel(), ug.ravel()], 1)])
    b = np.concatenate([u.ravel(), v.ravel()])
    (p, q), *_ = np.linalg.lstsq(M, b, rcond=None)
    r2 = 1 - ((b - M @ [p, q]) ** 2).sum() / ((b - b.mean()) ** 2).sum()
    return float(np.hypot(p, q)), float(np.degrees(np.arctan2(q, p))), float(r2)


def drag_law(u_star, z0, f):
    z0 = np.clip(z0, 1e-4, 5.0)
    Gp = (u_star / KAPPA) * np.sqrt((np.log(u_star / (f * z0)) - A_DL) ** 2 + B_DL ** 2)
    c = (u_star / KAPPA) * np.log(10.0 / z0) / Gp
    a = np.degrees(np.arcsin(np.clip(B_DL * u_star / (KAPPA * Gp), -1, 1)))
    return c, a


def check_0a() -> bool:
    lat = np.arange(38.0, 46.01, 0.25); lon = np.arange(-99.0, -87.99, 0.25)
    phi, lam = np.deg2rad(lat)[:, None], np.deg2rad(lon)[None, :]
    F = np.sin(phi) + np.sin(lam)
    ex_x = np.cos(lam) / (C.EARTH_R * np.cos(phi))
    ex_y = np.cos(phi) / C.EARTH_R * np.ones_like(lam)
    dx, dy = G.spherical_grad(F, lat, lon)
    s = (slice(2, -2), slice(2, -2))
    ex = float(np.max(np.abs(dx[s] - ex_x[s])) / np.abs(ex_x[s]).max())
    ey = float(np.max(np.abs(dy[s] - ex_y[s])) / np.abs(ex_y[s]).max())
    ok = ex < 1e-5 and ey < 1e-5
    RESULTS["gate0a_gradient_operator"] = {"rel_err_dx": ex, "rel_err_dy": ey,
                                           "tol": 1e-5, "pass": bool(ok)}
    print(f"  0a  gradient operator    dx {ex:.2e}  dy {ey:.2e}  (tol 1e-5)"
          f"       {'PASS' if ok else 'FAIL'}")
    return ok


def check_0b() -> bool:
    lat = np.arange(39.0, 44.01, 0.25); lon = np.arange(-96.5, -89.99, 0.25)
    x, y = G.tangent_plane_xy(lat[:, None], lon[None, :], C.LAT0, C.LON0)
    msl = 101325.0 - 1500.0 * np.exp(-(x**2 + y**2) / (300e3)**2)
    ug, vg = G.geostrophic_wind(msl, lat, lon)
    r = np.hypot(x, y); m = (r > 50e3) & (r < 400e3)
    frac = float(np.mean((x * vg - y * ug)[m] > 0))
    ok = frac > 0.99
    RESULTS["gate0b_cyclonic_sign"] = {"fraction_ccw": frac, "pass": bool(ok)}
    print(f"  0b  cyclonic sign        {frac*100:.1f}% counter-clockwise around a low"
          f"   {'PASS' if ok else 'FAIL'}")
    return ok


def check_0cd(times):
    surf = era5.fetch_surface(times, cache_name="era5_surface_21z.npz")
    aux = era5.fetch_vars(times, AUX_VARS, cache_name="era5_aux_21z.npz")
    ug, vg = G.geostrophic_wind(surf["msl"], surf["lat"], surf["lon"])
    full = dict(surf); full["u_g"] = ug; full["v_g"] = vg
    for v in AUX_VARS:
        full[v] = aux[v]
    d = era5.trim_halo(full)

    c, a, r2 = ekman_fit(d["u10"], d["v10"], d["u_g"], d["v_g"])
    c_pred, a_pred = drag_law(d["friction_velocity"], d["forecast_surface_roughness"],
                              G.coriolis(C.LAT0))
    cp, ap = float(np.median(c_pred)), float(np.median(a_pred))
    ratio = c / cp

    lo_a, hi_a = C.GATE0_TURNING_DEG
    lo_r, hi_r = C.GATE0_DRAGLAW_RATIO
    ok_c = bool(lo_a <= a <= hi_a and r2 >= C.GATE0_MIN_R2)
    ok_d = bool(lo_r <= ratio <= hi_r)

    e_tilde = float(np.tan(np.radians(a)))
    RESULTS["gate0c_ekman_fit"] = {
        "c_measured": c, "alpha_deg": a, "r2": r2,
        "alpha_expected": list(C.GATE0_TURNING_DEG), "r2_min": C.GATE0_MIN_R2,
        "implied_E_tilde_gamma_over_f": e_tilde, "pass": ok_c}
    RESULTS["gate0d_drag_law"] = {
        "c_predicted": cp, "alpha_predicted_deg": ap,
        "z0_median_m": float(np.median(d["forecast_surface_roughness"])),
        "ustar_median_ms": float(np.median(d["friction_velocity"])),
        "blh_median_m": float(np.median(d["boundary_layer_height"])),
        "c_ratio_measured_over_predicted": ratio,
        "expected_ratio": list(C.GATE0_DRAGLAW_RATIO), "pass": ok_d}

    print(f"  0c  Ekman fit            c = {c:.3f}   alpha = {a:+.1f} deg   R2 = {r2:.3f}")
    print(f"      turning expected     {lo_a:.0f} to {hi_a:.0f} deg,   R2 >= {C.GATE0_MIN_R2}"
          f"          {'PASS' if ok_c else 'FAIL'}")
    print(f"  0d  drag-law prediction  c = {cp:.3f}   alpha = {ap:+.1f} deg  "
          f"(ERA5 z0 = {np.median(d['forecast_surface_roughness']):.3f} m)")
    print(f"      measured / predicted {ratio:.2f}   expected {lo_r}-{hi_r}"
          f"                    {'PASS' if ok_d else 'FAIL'}")
    print(f"      implied drag         E~ = gamma/f0 = tan(alpha) = {e_tilde:.2f}"
          f"   -> gamma = {e_tilde*G.coriolis(C.LAT0):.2e} 1/s")
    return ok_c and ok_d, d


def diagnostics(d):
    lat, lon = d["lat"], d["lon"]
    x, y = G.tangent_plane_xy(lat[:, None], lon[None, :], C.LAT0, C.LON0)
    Lx, Ly = float(np.ptp(x)), float(np.ptp(y))
    L0 = 0.5 * max(Lx, Ly)
    f0 = float(G.coriolis(C.LAT0))
    U0 = float(np.median(G.speed(d["u10"], d["v10"])))
    p_anom = d["msl"] - d["msl"].mean(axis=(1, 2), keepdims=True)
    P0e = float(p_anom.std()); P0s = C.RHO0 * f0 * U0 * L0
    diag = {
        "domain_km": {"x": Lx / 1e3, "y": Ly / 1e3}, "L0_m": L0,
        "grid": {"n_lat": int(lat.size), "n_lon": int(lon.size),
                 "n_points": int(lat.size * lon.size)},
        "f0_per_s": f0, "f_fractional_variation": G.f_fractional_variation(C.LAT_MIN, C.LAT_MAX),
        "max_map_scale_error": G.max_map_scale_error(C.LAT_MIN, C.LAT_MAX, C.LAT0),
        "U0_median_speed_ms": U0, "rossby_number": U0 / (f0 * L0),
        "P0_empirical_pa": P0e, "P0_scale_rho_f_U_L_pa": P0s, "P0_ratio": P0e / P0s,
    }
    RESULTS["stage0_diagnostics"] = diag
    print("\nStage 0 diagnostics")
    print(f"  domain               {Lx/1e3:.0f} x {Ly/1e3:.0f} km, grid "
          f"{lat.size} x {lon.size} = {lat.size*lon.size} points")
    print(f"  f0                   {f0:.4e} 1/s      df/f {diag['f_fractional_variation']*100:.1f}%"
          f"   <-- above 'a few percent'")
    print(f"  map-scale error      {diag['max_map_scale_error']*100:.2f}%  "
          f"(network coords only; gradients use the spherical metric)")
    print(f"  U0 median |V|        {U0:.2f} m/s")
    print(f"  Rossby number        {diag['rossby_number']:.3f}   "
          f"-- advection is {diag['rossby_number']*100:.0f}% of Coriolis, so keeping it is justified")
    print(f"  P0 empirical         {P0e:.1f} Pa   vs scale rho.f.U.L {P0s:.1f} Pa"
          f"   ratio {P0e/P0s:.2f}")
    return diag


def figure(d):
    import matplotlib; matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    u, v, ug, vg = d["u10"], d["v10"], d["u_g"], d["v_g"]
    c, a, r2 = ekman_fit(u, v, ug, vg)
    ca, sa = np.cos(np.radians(a)), np.sin(np.radians(a))
    up, vp = c * (ca * ug - sa * vg), c * (sa * ug + ca * vg)

    fig, ax = plt.subplots(2, 2, figsize=(11.5, 9))
    fig.suptitle("Gate 0 -- ERA5 10 m wind vs geostrophic wind from MSLP\n"
                 f"central Iowa, {len(d['time'])} cool-season snapshots at 21 UTC (15:00 local)",
                 fontsize=12)
    A = ax[0, 0]
    A.hexbin(np.concatenate([up.ravel(), vp.ravel()]),
             np.concatenate([u.ravel(), v.ravel()]), gridsize=45, cmap="Blues", mincnt=1)
    lim = [-14, 14]; A.plot(lim, lim, "k--", lw=1)
    A.set_xlim(lim); A.set_ylim(lim)
    A.set_xlabel("c·R(α)·V_g  component (m/s)"); A.set_ylabel("ERA5 10 m component (m/s)")
    A.set_title(f"Ekman fit:  c = {c:.3f},  α = {a:+.1f}°,  R² = {r2:.3f}")

    A = ax[0, 1]
    spg = G.speed(ug, vg); m = spg > 3.0
    ang = G.cross_isobaric_angle_deg(u, v, ug, vg)[m]
    A.hist(ang, bins=60, color="#1D5FA8", alpha=.85)
    A.axvline(np.median(ang), color="r", lw=1.5, label=f"median {np.median(ang):+.1f}°")
    A.axvspan(*C.GATE0_TURNING_DEG, color="k", alpha=.07, label="expected")
    A.set_xlabel("turning from geostrophic (deg, + = toward low)")
    A.set_ylabel("count"); A.set_title("cross-isobaric turning"); A.legend(fontsize=8)

    A = ax[1, 0]
    k = int(np.argmax(np.std(d["msl"], axis=(1, 2))))
    LO, LA = np.meshgrid(d["lon"], d["lat"])
    cs = A.contour(LO, LA, d["msl"][k] / 100.0, levels=12, colors="k", linewidths=.7)
    A.clabel(cs, inline=True, fontsize=6, fmt="%.0f")
    s = 2
    A.quiver(LO[::s, ::s], LA[::s, ::s], ug[k][::s, ::s], vg[k][::s, ::s],
             color="#A6304A", scale=300, width=.004, label="geostrophic")
    A.quiver(LO[::s, ::s], LA[::s, ::s], u[k][::s, ::s], v[k][::s, ::s],
             color="#1D5FA8", scale=300, width=.004, label="ERA5 10 m")
    A.set_xlabel("lon"); A.set_ylabel("lat"); A.legend(fontsize=8, loc="upper right")
    A.set_title(f"snapshot {k}: MSLP (hPa) and winds")

    A = ax[1, 1]
    per = [ekman_fit(u[t], v[t], ug[t], vg[t]) for t in range(u.shape[0])]
    A.plot([p[0] for p in per], "o-", ms=3, color="#1D5FA8", label="c")
    A2 = A.twinx(); A2.plot([p[1] for p in per], "s-", ms=3, color="#9A6415")
    A2.axhspan(*C.GATE0_TURNING_DEG, color="#9A6415", alpha=.10)
    A.set_xlabel("snapshot"); A.set_ylabel("c", color="#1D5FA8")
    A2.set_ylabel("α (deg)", color="#9A6415"); A.set_title("per-snapshot Ekman fit")

    fig.tight_layout(rect=[0, 0, 1, 0.94])
    out = C.OUT_FIG / "gate0_geostrophic.png"
    fig.savefig(out, dpi=140); plt.close(fig)
    print(f"\n  figure  -> {out}")


def main() -> int:
    print("Gate 0 -- coordinate, gradient and sign verification\n")
    times = json.loads((C.DATA_INTERIM / "snapshots.json").read_text())["times"]
    ok = check_0a() & check_0b()
    ok_cd, d = check_0cd(times)
    ok = ok and ok_cd
    diagnostics(d)
    figure(d)
    RESULTS["overall_pass"] = bool(ok)
    out = C.OUT_TAB / "gate0_results.json"
    out.write_text(json.dumps(RESULTS, indent=2))
    print(f"  results -> {out}")
    print("\n" + ("GATE 0 PASSED" if ok else "GATE 0 FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
