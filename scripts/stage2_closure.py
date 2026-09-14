"""Stage 2 -- the closure atlas.

Promoted from gate to primary experiment. This answers RQ1 with no neural networks
in it, and it decides which atmospheric level the rest of the project runs on.

For every level, scan gamma, find the closure-minimising value, and report the
residual normalised by the leading term. That normalised residual is the physical
validity axis the money plot will eventually be drawn against, so it has to be
comparable across levels -- hence normalising, and hence Gate 2a/2b checking that
it is not an artefact of the differencing.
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

E_SCAN = np.linspace(0.0, 6.0, 121)
TERMS = ("tendency", "advection", "vertical", "coriolis", "pressure", "drag")
RESULTS = {}


# ---------------------------------------------------------------- assembly
def surface_fields(times, with_tendency=True):
    f = era5.fetch_surface(times, cache_name="era5_surface_21z.npz")
    out = {"lat": f["lat"], "lon": f["lon"], "u": f["u10"], "v": f["v10"],
           "phi": f["msl"] / C.RHO0}          # (1/rho)grad P == grad(P/rho)
    if with_tendency:
        wv = ("10m_u_component_of_wind", "10m_v_component_of_wind")
        tm = pd.to_datetime(times)
        pre = era5.fetch_vars([(t - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S")
                               for t in tm], wv, cache_name="era5_sfc_tm1.npz")
        post = era5.fetch_vars([(t + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S")
                                for t in tm], wv, cache_name="era5_sfc_tp1.npz")
        out["dudt"] = (post[wv[0]] - pre[wv[0]]) / 7200.0
        out["dvdt"] = (post[wv[1]] - pre[wv[1]]) / 7200.0
    return out


def plev_fields(d, level_hpa):
    lv = [float(x) for x in d["level"]]
    k = lv.index(float(level_hpa))
    u, v = d["u_component_of_wind"], d["v_component_of_wind"]
    return {"lat": d["lat"], "lon": d["lon"], "u": u[:, k], "v": v[:, k],
            "phi": d["geopotential"][:, k],
            "omega": d["vertical_velocity"][:, k],
            "dudp": physics.ddp(u, lv)[:, k], "dvdp": physics.ddp(v, lv)[:, k]}


# ---------------------------------------------------------------- analysis
def residual(F, E, scales, order=2, terms=None, smooth=0):
    u, v, phi = F["u"], F["v"], F["phi"]
    if smooth:
        u, v, phi = (G.smooth121(a, smooth) for a in (u, v, phi))
    return physics.momentum_residual_plev(
        u, v, phi, F["lat"], F["lon"], scales.gamma_from_E(E), scales.lat0,
        omega=F.get("omega"), dudp=F.get("dudp"), dvdp=F.get("dvdp"),
        dudt=F.get("dudt"), dvdt=F.get("dvdt"), order=order, terms=terms)


def scan(F, scales, order=2, smooth=0):
    """gamma scan. Returns (E*, floor, per-snapshot normalised residual, budget)."""
    res, lead = [], None
    for E in E_SCAN:
        _, _, parts = residual(F, E, scales, order=order, smooth=smooth)
        full = dict(F)
        for k, vv in parts.items():
            full[k] = vv
        t = era5.trim_halo(full)
        res.append(float(np.median(t["residual"])))
        if lead is None:
            lead = max(float(np.median(t[k])) for k in TERMS if k in t)
    res = np.array(res)
    k = int(np.argmin(res))
    E_star = float(E_SCAN[k])

    _, _, parts = residual(F, E_star, scales, order=order, smooth=smooth)
    full = dict(F)
    for kk, vv in parts.items():
        full[kk] = vv
    t = era5.trim_halo(full)
    budget = {kk: float(np.median(t[kk])) for kk in TERMS if kk in t}
    lead_name = max(budget, key=budget.get)
    per_snap = (np.median(t["residual"], axis=(1, 2))
                / np.median(t[lead_name], axis=(1, 2)))
    return dict(E_star=E_star, gamma=scales.gamma_from_E(E_star),
                floor=float(res[k] / lead), leading_term=lead_name,
                leading_value=lead, budget=budget,
                per_snapshot=per_snap.tolist(), scan=res.tolist())


def main() -> int:
    times = json.loads((C.DATA_INTERIM / "snapshots.json").read_text())["times"]
    scales = Scales.from_json(C.DATA_INTERIM / "scales.json")

    plev = era5.load_cached("era5_plev_phase1.npz")
    n1 = plev["u_component_of_wind"].shape[0]
    common = times[:: max(1, len(times) // n1)][:n1]
    idx = [times.index(t) for t in common]
    print(f"level comparison on {n1} common snapshots; 10 m atlas on all {len(times)}\n")

    sfc_all = surface_fields(times)
    sfc = {k: (v[idx] if getattr(v, "ndim", 0) == 3 else v) for k, v in sfc_all.items()}

    levels = {"10 m": sfc, "925 hPa": plev_fields(plev, 925), "850 hPa": plev_fields(plev, 850)}

    print(f"{'level':>8}  {'E*':>5}  {'gamma':>10}  {'floor':>7}  {'leading':>9}   term budget"
          f" (% of leading)")
    rows = {}
    for name, F in levels.items():
        r = scan(F, scales)
        rows[name] = r
        b = r["budget"]; L = b[r["leading_term"]]
        pct = "  ".join(f"{k[:4]} {b[k]/L*100:5.1f}" for k in TERMS if k in b)
        print(f"{name:>8}  {r['E_star']:5.2f}  {r['gamma']:.3e}  "
              f"{r['floor']*100:6.1f}%  {r['leading_term']:>9}   {pct}")
    RESULTS["levels"] = {k: {kk: vv for kk, vv in v.items() if kk != "scan"}
                         for k, v in rows.items()}

    print("\nGate 2 -- is the residual a physical model error or a numerical artefact?")
    g = {}
    for name, F in levels.items():
        base = rows[name]["floor"]
        f4 = scan(F, scales, order=4)["floor"]
        fs = scan(F, scales, smooth=1)["floor"]
        d4, ds = abs(f4 / base - 1), abs(fs / base - 1)
        ok = d4 < 0.15 and ds < 0.25
        g[name] = {"floor": base, "floor_order4": f4, "floor_smoothed": fs,
                   "rel_change_order4": d4, "rel_change_smoothed": ds, "pass": bool(ok)}
        print(f"  {name:>8}  floor {base*100:5.1f}%   4th-order {f4*100:5.1f}% "
              f"({d4*100:+.1f}%)   smoothed {fs*100:5.1f}% ({ds*100:+.1f}%)   "
              f"{'PASS' if ok else 'FAIL'}")
    RESULTS["gate2_numerical_robustness"] = g
    ok_all = all(v["pass"] for v in g.values())

    print("\nquasi-steadiness and the dropped vertical term")
    b10 = rows["10 m"]["budget"]; L10 = b10[rows["10 m"]["leading_term"]]
    print(f"  10 m tendency |du/dt|      {b10['tendency']/L10*100:5.1f}% of leading term")
    for nm in ("925 hPa", "850 hPa"):
        b = rows[nm]["budget"]; L = b[rows[nm]["leading_term"]]
        print(f"  {nm} vertical |w du/dp|  {b['vertical']/L*100:5.1f}% of leading term"
              f"   advection {b['advection']/L*100:5.1f}%")

    best = min(rows, key=lambda k: rows[k]["floor"])
    print(f"\n  lowest model-error floor: {best} at {rows[best]['floor']*100:.0f}%")
    RESULTS["recommended_level"] = best
    RESULTS["overall_pass"] = bool(ok_all)

    pd.DataFrame({k: v["per_snapshot"] for k, v in rows.items()}).to_csv(
        C.OUT_TAB / "stage2_per_snapshot_validity.csv", index=False)
    (C.OUT_TAB / "stage2_closure.json").write_text(json.dumps(RESULTS, indent=2))
    np.savez(C.DATA_INTERIM / "stage2_scans.npz", E=E_SCAN,
             **{k.replace(" ", "_"): np.array(v["scan"]) for k, v in rows.items()})
    print(f"\n  results -> {C.OUT_TAB/'stage2_closure.json'}")
    print("\n" + ("GATE 2 PASSED" if ok_all else "GATE 2 FAILED"))
    return 0 if ok_all else 1


if __name__ == "__main__":
    raise SystemExit(main())
