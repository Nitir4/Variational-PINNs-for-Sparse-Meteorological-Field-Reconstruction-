"""Stage 7 -- quantify the interior/exterior confound, so the disclosure is checkable.

Two individually-correct design choices collide:

  * the weak/strong constraint is imposed only on INTERIOR elements -- the outer ring
    is masked, because element-boundary effects and the domain edge are not where a
    momentum balance should be trusted;
  * skill is reported split on the convex hull of the SAMPLED stations, because
    outside the hull kriging reverts to its mean while a constraint can propagate.

If the hull exterior lies inside the masked ring, "exterior" is by construction the
region the constraint was excluded from, and cannot answer where physics helps. This
script measures that overlap. Writes stage7_confound.json.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import quadrature as Q, sampling
from vpinn.scaling import Scales
from stage3_baselines import load

DENSITIES = [108, 27, 7]
N_REAL = 3                      # matches the Stage 6 hull rerun


def main() -> int:
    s = Scales.from_json(C.DATA_INTERIM / "scales_925.json")
    _, _, grid = load()
    slat, slon = sampling.load_stations()
    sx, sy = s.xy_nd(slat, slon)
    GLA, GLO = np.meshgrid(grid["lat"], grid["lon"], indexing="ij")
    gx, gy = s.xy_nd(GLA, GLO)
    gx, gy = gx.ravel(), gy.ravel()

    q = Q.build((gx.min(), gx.max()), (gy.min(), gy.max()), nx=6, ny=6, n_quad=3)
    nx, ny = q["shape"]
    imposed = np.zeros(gx.size, bool)
    for (x0, x1), (y0, y1) in q["elems"]:
        imposed |= (gx >= x0) & (gx <= x1) & (gy >= y0) & (gy <= y1)

    out = {"grid_points": int(gx.size), "elements": f"{nx}x{ny}",
           "elements_kept": q["n_elem"], "strip_masked": 1,
           "physics_imposed_fraction": float(imposed.mean()),
           "densities": {}}
    print(f"grid {gx.size} points; {q['n_elem']}/{nx*ny} elements retained; "
          f"physics imposed on {imposed.mean()*100:.0f}% of the grid\n")
    print(f"  {'N':>4} {'interior %':>11} {'exterior %':>11} "
          f"{'exterior WITH physics %':>24}")
    for N in DENSITIES:
        fi, fe, fp = [], [], []
        for r in range(N_REAL):
            i = sampling.draw(len(slat), N, seed=1000 * N + r)
            ins = sampling.inside_hull(sx[i], sy[i], gx, gy)
            fi.append(ins.mean()); fe.append((~ins).mean())
            fp.append(imposed[~ins].mean() if (~ins).any() else np.nan)
        out["densities"][str(N)] = {
            "interior_fraction": float(np.mean(fi)),
            "exterior_fraction": float(np.mean(fe)),
            "exterior_with_physics_imposed": float(np.nanmean(fp))}
        print(f"  {N:>4} {np.mean(fi)*100:>10.0f} {np.mean(fe)*100:>10.0f} "
              f"{np.nanmean(fp)*100:>23.0f}")

    print("\nThe exterior is largely the region the constraint was excluded from, so "
          "channel\n'wind_exterior' is reported but NOT interpreted. Finer elements "
          "would fix it:\na one-element mask on a 14x14 grid leaves ~73% imposed "
          "against 44% on 6x6.")
    (C.OUT_TAB / "stage7_confound.json").write_text(json.dumps(out, indent=2))
    print(f"\n  -> {C.OUT_TAB/'stage7_confound.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
