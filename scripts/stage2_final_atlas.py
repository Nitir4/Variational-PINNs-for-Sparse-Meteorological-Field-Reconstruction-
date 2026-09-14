"""Stage 2 final -- the atlas on all 40 snapshots, for the constraint the network
can actually impose.

Correction to the phase-1 numbers. Those included the vertical advection term
w du/dp, because it was measurable. But the network reconstructs (u, v, Phi) and
never omega, so that term CANNOT appear in the imposed constraint. The floor that
governs the money plot is the floor of the imposable model:

    u u_x + v u_y - f v + Phi_x + gamma u = 0

Everything the network cannot represent -- vertical advection, the tendency, the
whole of the turbulent stress divergence beyond a linear drag -- lives inside that
floor by definition. This script measures it, on the full snapshot set.

It also re-derives the Stage 1 scales at 925 hPa: L0 is unchanged but U0 and P0 are
level-dependent, so Ro and Pi are too.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, geometry as G, physics
from vpinn.scaling import Scales

E_SCAN = np.linspace(0.0, 3.0, 121)
IMPOSABLE = {"tendency": False, "vertical": False}   # network cannot represent these
TERMS = ("advection", "coriolis", "pressure", "drag")
RESULTS = {}


def level_fields(d, level_hpa):
    lv = [float(x) for x in d["level"]]
    k = lv.index(float(level_hpa))
    return {"lat": d["lat"], "lon": d["lon"],
            "u": d["u_component_of_wind"][:, k], "v": d["v_component_of_wind"][:, k],
            "phi": d["geopotential"][:, k]}


def norm_res(F, scales, E, terms=None, flip=False, order=2, smooth=0):
    t = dict(IMPOSABLE)
    if terms:
        t.update(terms)
    u, v, phi = F["u"], F["v"], F["phi"]
    if smooth:
        u, v, phi = (G.smooth121(a, smooth) for a in (u, v, phi))
    Ru, Rv, parts = physics.momentum_residual_plev(
        u, v, phi, F["lat"], F["lon"], scales.gamma_from_E(E), scales.lat0,
        order=order, terms=t)
    if flip:
        f = physics.coriolis_field(F["lat"], scales.lat0)[:, None]
        Ru, Rv = Ru + 2.0 * f * v, Rv - 2.0 * f * u
        parts = dict(parts); parts["residual"] = np.hypot(Ru, Rv)
    full = dict(F)
    for k, vv in parts.items():
        full[k] = vv
    return era5.trim_halo(full)


def scan(F, scales, **kw):
    res, lead = [], None
    for E in E_SCAN:
        t = norm_res(F, scales, E, **kw)
        res.append(float(np.median(t["residual"])))
        if lead is None:
            lead = max(float(np.median(t[k])) for k in TERMS)
    res = np.array(res); k = int(np.argmin(res))
    return float(E_SCAN[k]), float(res[k] / lead), lead, res


def main() -> int:
    d = era5.load_cached("era5_plev_all.npz")
    n = d["u_component_of_wind"].shape[0]
    print(f"final atlas on {n} snapshots, imposable constraint only "
          f"(no tendency, no vertical)\n")

    base = Scales.from_json(C.DATA_INTERIM / "scales.json")
    out = {}
    for L in (925, 850):
        F = level_fields(d, L)
        # Stage 1 scales are level-dependent: L0 holds, U0 and P0 do not
        U0 = float(np.sqrt(np.mean(F["u"] ** 2 + F["v"] ** 2) / 2.0))
        Pa = F["phi"] - F["phi"].mean(axis=(-2, -1), keepdims=True)
        P0 = float(Pa.std()) * C.RHO0        # Scales.Pi divides by rho0; phi is P/rho
        s = Scales(L0=base.L0, U0=U0, P0=P0, f0=base.f0, lat0=base.lat0, lon0=base.lon0)
        E_star, floor, lead, curve = scan(F, s)
        print(f"{L} hPa   U0 {U0:5.2f} m/s   Ro {s.Ro:.3f}   Pi {s.Pi:.3f}   "
              f"E~* {E_star:.3f}   floor {floor*100:.1f}%")
        out[f"{L} hPa"] = dict(U0=U0, P0=P0, Ro=s.Ro, Pi=s.Pi, E_star=E_star,
                               floor=floor, leading=lead, scales=s, curve=curve)

    L = 925
    F = level_fields(d, L); s = out["925 hPa"]["scales"]
    E_star, floor, lead = (out["925 hPa"][k] for k in ("E_star", "floor", "leading"))

    print(f"\nconstraint set at {L} hPa, {n} snapshots")
    cons = {
        "correct":        dict(E=E_star),
        "gamma = 0":      dict(E=0.0),
        "gamma = 0.5x":   dict(E=0.5 * E_star),
        "gamma = 2x":     dict(E=2.0 * E_star),
        "gamma = 3x":     dict(E=3.0 * E_star),
        "no advection":   dict(E=E_star, terms={"advection": False}),
        "no Coriolis":    dict(E=E_star, terms={"coriolis": False}),
        "f sign flipped": dict(E=E_star, flip=True),
    }
    tab, per_snap = {}, {}
    for name, kw in cons.items():
        t = norm_res(F, s, **kw)
        tab[name] = float(np.median(t["residual"]) / lead)
        per_snap[name] = (np.median(t["residual"], axis=(1, 2)) / lead).tolist()
        print(f"  {name:>16}  {tab[name]*100:6.1f}%")

    g_rng = max(tab[k] for k in ("gamma = 0", "gamma = 0.5x", "gamma = 2x",
                                 "gamma = 3x")) - tab["correct"]
    print(f"\n  floor {tab['correct']*100:.1f}%   worst {max(tab.values())*100:.1f}%   "
          f"gamma-axis range {g_rng*100:.1f} pts   dynamic range "
          f"{max(tab.values())/tab['correct']:.2f}x")

    print("\nGate 2 (recheck on the full set, imposable constraint)")
    _, f4, _, _ = scan(F, s, order=4)
    _, fs, _, _ = scan(F, s, smooth=1)
    d4, ds = abs(f4 / floor - 1), abs(fs / floor - 1)
    ok = d4 < 0.15 and ds < 0.25
    print(f"  4th-order {f4*100:5.1f}% ({d4*100:+.1f}%)   "
          f"smoothed {fs*100:5.1f}% ({ds*100:+.1f}%)   {'PASS' if ok else 'FAIL'}")

    s.to_json(C.DATA_INTERIM / "scales_925.json")
    pd.DataFrame(per_snap).to_csv(C.OUT_TAB / "stage2_per_snapshot_925.csv", index=False)
    RESULTS.update({
        "n_snapshots": n, "primary_level": "925 hPa",
        "levels": {k: {kk: vv for kk, vv in v.items()
                       if kk not in ("scales", "curve")} for k, v in out.items()},
        "constraint_table": tab, "gamma_axis_range": g_rng,
        "dynamic_range": max(tab.values()) / tab["correct"],
        "gate2": {"floor": floor, "order4": f4, "smoothed": fs, "pass": bool(ok)},
    })
    (C.OUT_TAB / "stage2_final.json").write_text(json.dumps(RESULTS, indent=2))
    print(f"\n  scales  -> {C.DATA_INTERIM/'scales_925.json'}")
    print(f"  results -> {C.OUT_TAB/'stage2_final.json'}")
    print("\n" + ("STAGE 2 COMPLETE" if ok else "GATE 2 FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
