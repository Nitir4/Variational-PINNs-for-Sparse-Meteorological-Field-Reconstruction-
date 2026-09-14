"""Stage 1 -- non-dimensionalisation, with Gate 1.

  1a  round-trip nondimensionalise -> dimensionalise            (exactness)
  1b  empirical P0 vs the geostrophic scale rho.f0.U0.L0        (balance sanity)
  1c  dimensional residual vs non-dimensional residual          (consistency)
  1d  tangent-plane map factor vs the spherical metric          (coordinate correctness)
  1e  float32 headroom, raw Pa vs non-dimensional               (why this stage exists)

1c is the one that protects everything downstream: Stage 2 computes closure in
dimensional units, Stage 4 computes it non-dimensionally inside the network, and
if those two disagree every later comparison is meaningless.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, geometry as G, physics
from vpinn.scaling import Scales

RESULTS = {}


def load():
    times = json.loads((C.DATA_INTERIM / "snapshots.json").read_text())["times"]
    f = era5.fetch_surface(times, cache_name="era5_surface_21z.npz")
    return f, era5.trim_halo(f)


def build_scales(d):
    s = Scales.from_fields(d["u10"], d["v10"], d["msl"], d["lat"], d["lon"])
    gamma = s.gamma_from_E(C.E_TILDE_PRIOR)
    print("Scales")
    print(f"  L0  {s.L0/1e3:8.1f} km      U0  {s.U0:6.3f} m/s      "
          f"P0  {s.P0:7.2f} Pa")
    print(f"  f0  {s.f0:.4e} 1/s   T0 = 1/f0 = {s.T0/3600:.2f} h")
    print("\nNon-dimensional groups")
    print(f"  Ro  = U0/(f0 L0)          {s.Ro:.4f}   advection / Coriolis")
    print(f"  Pi  = P0/(rho0 f0 U0 L0)  {s.Pi:.4f}   pressure gradient / Coriolis")
    print(f"  E~  = gamma/f0            {C.E_TILDE_PRIOR:.4f}   drag / Coriolis "
          f"(Stage 0 measurement)")
    print(f"  b~  = beta L0/f0          {s.beta_tilde:.4f}   meridional variation of f")
    RESULTS["scales"] = {"L0_m": s.L0, "U0_ms": s.U0, "P0_pa": s.P0, "f0": s.f0,
                         "Ro": s.Ro, "Pi": s.Pi, "E_tilde": C.E_TILDE_PRIOR,
                         "beta_tilde": s.beta_tilde, "gamma_per_s": gamma}
    return s, gamma


def gate_1a(s, d):
    u, v, P = d["u10"], d["v10"], d["msl"]
    un, vn, Pn = s.to_nd(u, v, P)
    Pm = P.mean(axis=(-2, -1), keepdims=True)
    ur, vr, Pr = s.from_nd(un, vn, Pn, P_mean=Pm)
    e = max(float(np.max(np.abs(ur - u))), float(np.max(np.abs(vr - v))),
            float(np.max(np.abs(Pr - P)) / s.P0))
    ok = e < 1e-12
    RESULTS["gate1a_roundtrip"] = {"max_abs_err": e, "tol": 1e-12, "pass": bool(ok)}
    print(f"\n  1a  round trip           max error {e:.2e}  (tol 1e-12)"
          f"            {'PASS' if ok else 'FAIL'}")
    print(f"      scaled field spread  std(u~) {un.std():.3f}  std(v~) {vn.std():.3f}  "
          f"std(P~) {Pn.std():.3f}")
    return ok


def gate_1b(s, gamma, f_halo):
    """AMENDED. The original test asked whether Pi lies within 2x of 1, on the
    reasoning that a larger value means the flow is far from balance. That band was
    calibrated for a near-geostrophic level. At 10 m over rough land the surface
    wind is reduced to ~0.3 of geostrophic by friction, so the pressure gradient
    NECESSARILY exceeds rho.f.|V_surface| and Pi is supposed to be well above 1.
    Testing a scaling module against that band tests the physics, not the scaling.

    What Stage 1 can legitimately check is whether the non-dimensional group Pi,
    built purely from scales, predicts the pressure/Coriolis term ratio actually
    measured in the field. If it does, the non-dimensionalisation is arithmetically
    sound. Whether Pi is near 1 is a Stage 2 question about the physical model, and
    it is answered there.
    """
    lat, lon = f_halo["lat"], f_halo["lon"]
    _, _, parts = physics.momentum_residual(f_halo["u10"], f_halo["v10"],
                                            f_halo["msl"], lat, lon, gamma, s.lat0)
    full = dict(f_halo)
    for k, vv in parts.items():
        full[k] = vv
    d = era5.trim_halo(full)
    measured = float(np.median(d["pressure"]) / np.median(d["coriolis"]))
    err = abs(s.Pi / measured - 1.0)
    ok = err < 0.25
    RESULTS["gate1b_pi_consistency"] = {
        "Pi_from_scales": s.Pi, "pressure_over_coriolis_measured": measured,
        "rel_disagreement": err, "tol": 0.25, "pass": bool(ok)}
    print(f"  1b  Pi consistency       Pi = {s.Pi:.3f} from scales, "
          f"{measured:.3f} measured in the field")
    print(f"      disagreement {err*100:.1f}%  (tol 25%)"
          f"                          {'PASS' if ok else 'FAIL'}")
    return ok


def gate_1c(s, gamma, f_halo):
    """Dimensional and non-dimensional residuals must agree after scaling."""
    lat, lon = f_halo["lat"], f_halo["lon"]
    u, v, P = f_halo["u10"], f_halo["v10"], f_halo["msl"]
    un, vn, Pn = s.to_nd(u, v, P)

    Ru, Rv, _ = physics.momentum_residual(u, v, P, lat, lon, gamma, s.lat0)
    Run, Rvn = physics.momentum_residual_nd(un, vn, Pn, lat, lon,
                                            s.E_tilde(gamma), s)
    # R~ should equal R / (f0 U0)
    sc = s.f0 * s.U0
    eu = np.abs(Run - Ru / sc); ev = np.abs(Rvn - Rv / sc)
    ref = np.abs(Ru / sc).max()
    e = float(max(eu.max(), ev.max()) / ref)
    ok = e < 1e-10
    RESULTS["gate1c_dimensional_consistency"] = {
        "max_rel_err": e, "tol": 1e-10, "scale_f0U0": sc, "pass": bool(ok)}
    print(f"  1c  dim <-> nondim       max relative error {e:.2e}  (tol 1e-10)"
          f"  {'PASS' if ok else 'FAIL'}")
    return ok


def gate_1d(s, f_halo):
    """The tangent-plane map factor must reproduce the spherical metric exactly."""
    lat, lon, P = f_halo["lat"], f_halo["lon"], f_halo["msl"][0]
    dPdx_sph, _ = G.spherical_grad(P, lat, lon)
    x, _ = G.tangent_plane_xy(lat[:, None], lon[None, :], s.lat0, s.lon0)
    dPdx_tan = np.gradient(P, x[0], axis=-1)
    dPdx_corr = dPdx_tan * G.map_factor_x(lat, s.lat0)[:, None]

    err_corrected = float(np.max(np.abs(dPdx_corr - dPdx_sph)) / np.abs(dPdx_sph).max())
    err_raw = float(np.max(np.abs(dPdx_tan - dPdx_sph)) / np.abs(dPdx_sph).max())
    ok = err_corrected < 1e-12
    RESULTS["gate1d_map_factor"] = {
        "rel_err_with_correction": err_corrected,
        "rel_err_without_correction": err_raw, "tol": 1e-12, "pass": bool(ok)}
    print(f"  1d  map factor           corrected {err_corrected:.2e}, "
          f"uncorrected {err_raw:.2e}   {'PASS' if ok else 'FAIL'}")
    print(f"      the correction removes a {err_raw*100:.2f}% error in dP/dx "
          f"for one multiplication")
    return ok


def gate_1e(s, d):
    """AMENDED. The original test compared float32 round-trip error on raw Pa
    against the non-dimensional field, and returned exactly zero error for raw Pa
    -- because ERA5 is *stored* as float32, so casting it back is lossless by
    construction. The test was vacuous.

    It was also aimed at the wrong problem. Grid-scale pressure differences are
    ~25 Pa against a float32 ulp of ~0.008 Pa at 101325, so precision was never the
    binding constraint. The real reason to non-dimensionalise is LOSS CONDITIONING:
    in raw units an unweighted data loss is dominated by pressure by ten orders of
    magnitude, so the wind fields contribute nothing to the gradient and the network
    must additionally learn a 101325 constant offset it is not initialised to
    represent.
    """
    u, v, P = d["u10"], d["v10"], d["msl"]
    un, vn, Pn = s.to_nd(u, v, P)
    raw = np.array([np.mean(u ** 2), np.mean(v ** 2), np.mean(P ** 2)])
    nd = np.array([np.mean(un ** 2), np.mean(vn ** 2), np.mean(Pn ** 2)])
    raw_share, nd_share = raw / raw.sum(), nd / nd.sum()
    ok = bool(nd_share.max() / nd_share.min() < 3.0)
    RESULTS["gate1e_loss_conditioning"] = {
        "raw_share_u_v_P": raw_share.tolist(), "nd_share_u_v_P": nd_share.tolist(),
        "raw_imbalance": float(raw_share.max() / raw_share.min()),
        "nd_imbalance": float(nd_share.max() / nd_share.min()),
        "tol": 3.0, "pass": ok}
    print(f"  1e  loss conditioning    raw units: P carries "
          f"{raw_share[2]*100:.6f}% of an unweighted data loss "
          f"(imbalance {raw_share.max()/raw_share.min():.1e}x)")
    print(f"      non-dimensional:     u {nd_share[0]*100:.1f}%  v {nd_share[1]*100:.1f}%"
          f"  P {nd_share[2]*100:.1f}%   (imbalance {nd_share.max()/nd_share.min():.2f}x)"
          f"   {'PASS' if ok else 'FAIL'}")
    return ok


def coriolis_modes(s, gamma, f_halo):
    """What the f-plane and beta-plane actually cost, now that we can measure it."""
    lat, lon = f_halo["lat"], f_halo["lon"]
    u, v, P = f_halo["u10"], f_halo["v10"], f_halo["msl"]
    out = {}
    base = None
    print("\nCoriolis treatment (residual RMS, m/s^2)")
    for mode in physics.MODES:
        Ru, Rv, parts = physics.momentum_residual(u, v, P, lat, lon, gamma,
                                                  s.lat0, mode=mode)
        r = float(np.sqrt(np.mean(Ru ** 2 + Rv ** 2)))
        cor = float(np.sqrt(np.mean(parts["coriolis"] ** 2)))
        if base is None:
            base = r
        out[mode] = {"residual_rms": r, "coriolis_rms": cor,
                     "rel_change_vs_exact": r / base - 1.0}
        print(f"  {mode:6s}  residual {r:.3e}   Coriolis term {cor:.3e}   "
              f"{(r/base-1)*100:+.3f}% vs exact")
    print("  exact f is used by default: it is not an approximation, costs nothing,")
    print("  and removes the f-plane/beta-plane choice rather than downgrading it.")
    RESULTS["coriolis_modes"] = out
    return out


def term_preview(s, gamma, f_halo):
    """A first look at the term budget. Stage 2 does this properly, per snapshot."""
    lat, lon = f_halo["lat"], f_halo["lon"]
    _, _, parts = physics.momentum_residual(f_halo["u10"], f_halo["v10"], f_halo["msl"],
                                            lat, lon, gamma, s.lat0)
    full = dict(f_halo)
    for k, vv in parts.items():
        full[k] = vv
    d = era5.trim_halo(full)
    lead = max(float(np.median(d[k])) for k in
               ("advection", "coriolis", "pressure", "drag"))
    print(f"\nTerm budget preview  (median magnitude, m/s^2; Stage 2 does this per snapshot)")
    rows = {}
    for k in ("advection", "coriolis", "pressure", "drag", "residual"):
        m = float(np.median(d[k]))
        rows[k] = {"median": m, "relative_to_coriolis": m / lead}
        print(f"  {k:10s}  {m:.3e}   {m/lead*100:6.1f}% of leading term")
    print(f"  the closure residual is {rows['residual']['relative_to_coriolis']*100:.0f}% "
          f"of the leading term -- this is the model-error floor Stage 2 quantifies")
    RESULTS["term_budget_preview"] = rows
    return rows


def drag_consistency(s, f_halo):
    """Is a single linear drag coefficient even self-consistent here?

    The linear balance predicts BOTH  tan(alpha) = E~  AND  c = 1/sqrt(1+E~^2).
    Stage 0 measured alpha and c independently, so the two predictions can be
    checked against each other. They disagree by 4x, which means one constant
    gamma cannot reproduce the observed turning and the observed speed reduction
    simultaneously. That is a property of the model, not an error.
    """
    g0 = json.loads((C.OUT_TAB / "gate0_results.json").read_text())
    c = g0["gate0c_ekman_fit"]["c_measured"]
    a = g0["gate0c_ekman_fit"]["alpha_deg"]
    E_a = float(np.tan(np.radians(a)))
    E_c = float(np.sqrt(1.0 / c ** 2 - 1.0))

    lat, lon = f_halo["lat"], f_halo["lon"]
    Es = np.linspace(0.0, 6.0, 121)
    res, lead = [], None
    for E in Es:
        Ru, Rv, parts = physics.momentum_residual(f_halo["u10"], f_halo["v10"],
                                                  f_halo["msl"], lat, lon,
                                                  s.gamma_from_E(E), s.lat0)
        full = dict(f_halo); full["R"] = np.hypot(Ru, Rv)
        full["pressure"] = parts["pressure"]
        t = era5.trim_halo(full)
        res.append(float(np.sqrt(np.mean(t["R"] ** 2))))
        if lead is None:
            lead = float(np.sqrt(np.mean(t["pressure"] ** 2)))
    res = np.array(res); k = int(np.argmin(res))
    E_star, floor = float(Es[k]), float(res[k] / lead)

    print("\nLinear-drag self-consistency")
    print(f"  from turning alpha = {a:+.1f} deg   E~ = tan(a)         = {E_a:.2f}"
          f"   -> predicts c = {1/np.sqrt(1+E_a**2):.3f}")
    print(f"  from reduction  c  =  {c:.3f}      E~ = sqrt(1/c^2 - 1) = {E_c:.2f}"
          f"   -> predicts alpha = {np.degrees(np.arctan(E_c)):.1f} deg")
    print(f"  the two disagree by {E_c/E_a:.1f}x -- one constant gamma cannot satisfy both")
    print(f"  closure-minimising  E~ = {E_star:.2f}  (geometric mean of the two is "
          f"{np.sqrt(E_a*E_c):.2f})")
    print(f"  MODEL-ERROR FLOOR at 10 m: {floor*100:.0f}% of the leading term")
    print("  Stage 2 must decide whether to move to 925/850 hPa on this number.")
    RESULTS["drag_consistency"] = {
        "E_from_alpha": E_a, "E_from_c": E_c, "ratio": E_c / E_a,
        "E_closure_minimising": E_star, "gamma_closure_minimising": s.gamma_from_E(E_star),
        "geometric_mean": float(np.sqrt(E_a * E_c)),
        "model_error_floor_fraction_of_leading_term": floor,
        "E_scan": Es.tolist(), "residual_scan": res.tolist()}
    return E_star


def main() -> int:
    print("Stage 1 -- non-dimensionalisation\n")
    f_halo, d = load()
    s, gamma = build_scales(d)

    print("\nGate 1")
    ok = all([gate_1a(s, d), gate_1b(s, gamma, f_halo), gate_1c(s, gamma, f_halo),
              gate_1d(s, f_halo), gate_1e(s, d)])

    coriolis_modes(s, gamma, f_halo)
    term_preview(s, gamma, f_halo)
    drag_consistency(s, f_halo)

    s.to_json(C.DATA_INTERIM / "scales.json")
    RESULTS["overall_pass"] = bool(ok)
    (C.OUT_TAB / "stage1_results.json").write_text(json.dumps(RESULTS, indent=2))
    print(f"\n  scales  -> {C.DATA_INTERIM/'scales.json'}")
    print(f"  results -> {C.OUT_TAB/'stage1_results.json'}")
    print("\n" + ("GATE 1 PASSED" if ok else "GATE 1 FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
