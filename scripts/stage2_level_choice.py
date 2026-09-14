"""Stage 2 -- choose the primary level on the criterion that actually matters.

The closure atlas says 850 hPa has the lowest model-error floor. That is the wrong
thing to optimise on its own. The project's central experiment perturbs the imposed
constraint and measures reconstruction skill against the resulting validity
distance, so the level must also leave the perturbed TERMS ACTIVE. A level where
the drag term contributes 10% of the balance gives a degenerate gamma axis no
matter how well it closes.

So: evaluate the whole planned perturbation set at each level, and pick the level
that combines a low floor with a wide spread across perturbations.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, physics
from vpinn.scaling import Scales
from stage2_closure import surface_fields, plev_fields, residual, TERMS


def constraint_set(E_star):
    return {
        "correct":          dict(E=E_star, terms=None, mode="exact"),
        "gamma = 0":        dict(E=0.0, terms=None, mode="exact"),
        "gamma = 0.5x":     dict(E=0.5 * E_star, terms=None, mode="exact"),
        "gamma = 2x":       dict(E=2.0 * E_star, terms=None, mode="exact"),
        "gamma = 3x":       dict(E=3.0 * E_star, terms=None, mode="exact"),
        "no advection":     dict(E=E_star, terms={"advection": False}, mode="exact"),
        "no Coriolis":      dict(E=E_star, terms={"coriolis": False}, mode="exact"),
        "f sign flipped":   dict(E=E_star, terms=None, mode="flip"),
    }


def norm_residual(F, scales, E, terms, mode, lead):
    if mode == "flip":
        Ru, Rv, parts = residual(F, E, scales, terms=terms)
        # flipping f is equivalent to subtracting twice the Coriolis contribution
        _, _, p0 = physics.momentum_residual_plev(
            F["u"], F["v"], F["phi"], F["lat"], F["lon"], 0.0, scales.lat0,
            terms={"advection": False, "vertical": False, "pressure": False,
                   "drag": False, "tendency": False})
        f = physics.coriolis_field(F["lat"], scales.lat0)[:, None]
        Ru = Ru + 2.0 * f * F["v"]
        Rv = Rv - 2.0 * f * F["u"]
        parts = dict(parts); parts["residual"] = np.hypot(Ru, Rv)
    else:
        _, _, parts = residual(F, E, scales, terms=terms)
    full = dict(F)
    for k, v in parts.items():
        full[k] = v
    t = era5.trim_halo(full)
    return float(np.median(t["residual"]) / lead)


def main() -> int:
    scales = Scales.from_json(C.DATA_INTERIM / "scales.json")
    atlas = json.loads((C.OUT_TAB / "stage2_closure.json").read_text())["levels"]
    times = json.loads((C.DATA_INTERIM / "snapshots.json").read_text())["times"]
    plev = era5.load_cached("era5_plev_phase1.npz")
    n1 = plev["u_component_of_wind"].shape[0]
    idx = [times.index(t) for t in times[:: max(1, len(times) // n1)][:n1]]

    sfc_all = surface_fields(times)
    sfc = {k: (v[idx] if getattr(v, "ndim", 0) == 3 else v) for k, v in sfc_all.items()}
    levels = {"10 m": sfc, "925 hPa": plev_fields(plev, 925),
              "850 hPa": plev_fields(plev, 850)}

    print("Normalised closure residual for every planned constraint\n")
    hdr = f"{'constraint':>16}" + "".join(f"{L:>11}" for L in levels)
    print(hdr); print("-" * len(hdr))
    table, out = {}, {}
    for name, F in levels.items():
        E_star = atlas[name]["E_star"]
        lead = atlas[name]["leading_value"]
        table[name] = {c: norm_residual(F, scales, **kw, lead=lead)
                       for c, kw in constraint_set(E_star).items()}
    for c in constraint_set(1.0):
        print(f"{c:>16}" + "".join(f"{table[L][c]*100:10.1f}%" for L in levels))
    print("-" * len(hdr))

    print(f"\n{'':>16}" + "".join(f"{L:>11}" for L in levels))
    for label, fn in (("floor (correct)", lambda v: v["correct"]),
                      ("worst", lambda v: max(v.values())),
                      ("spread (worst-best)", lambda v: max(v.values()) - v["correct"]),
                      ("gamma-axis range", lambda v: max(v[k] for k in
                          ("gamma = 0", "gamma = 0.5x", "gamma = 2x", "gamma = 3x"))
                          - v["correct"]),
                      ("dynamic range", lambda v: max(v.values()) / v["correct"])):
        print(f"{label:>16}" + "".join(
            (f"{fn(table[L])*100:10.1f}%" if label != "dynamic range"
             else f"{fn(table[L]):10.2f}x") for L in levels))

    score = {L: (max(v.values()) - v["correct"]) / v["correct"] for L, v in table.items()}
    best = max(score, key=score.get)
    print(f"\n  widest usable validity axis: {best}")
    for L in levels:
        print(f"    {L:>8}  floor {table[L]['correct']*100:5.1f}%   "
              f"spread {(max(table[L].values())-table[L]['correct'])*100:5.1f}%   "
              f"ratio {score[L]:.2f}")
    out = {"table": table, "score_spread_over_floor": score, "recommended": best}
    (C.OUT_TAB / "stage2_level_choice.json").write_text(json.dumps(out, indent=2))
    print(f"\n  results -> {C.OUT_TAB/'stage2_level_choice.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
