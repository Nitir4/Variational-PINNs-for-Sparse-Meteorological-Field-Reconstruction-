"""Stage 5 -- lambda curves for the averaged and weak rungs.

The strong rung's curve is already in stage4_sweep.json at identical settings: same
trunk, same budget, same collocation points, same lambda grid. Only the projection
differs, which is the whole point of sharing the point set.

The headline comparison is the PLATEAU WIDTH, not the optimum. Stage 5's gate showed
the weak form is structurally blind to the element-mean residual, so if the 30%
model error is largely smooth the weak form should degrade more gently as lambda
rises. That is a falsifiable mechanism, not a hope.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import geometry as G, physics_torch as PT, quadrature as Q, testfuncs as T
from vpinn import sampling, metrics
from vpinn.nets import fit, device
from vpinn.scaling import Scales
from stage3_baselines import load, N_REAL, N_VAL, SPLIT_SEED

DENSITIES = [108, 27, 7]
LAMBDAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
N_REAL_SELECT = 8
P_ORDER, NX, NY, NQ = 2, 6, 6, 3


def main() -> int:
    s = Scales.from_json(C.DATA_INTERIM / "scales_925.json")
    _, full, grid = load()
    n_snap = full["u"].shape[0]
    slat, slon = sampling.load_stations()
    sx, sy = s.xy_nd(slat, slon); st_xy = np.column_stack([sx, sy])
    GLA, GLO = np.meshgrid(grid["lat"], grid["lon"], indexing="ij")
    gx, gy = s.xy_nd(GLA, GLO); g_xy = np.column_stack([gx.ravel(), gy.ravel()])
    M = g_xy.shape[0]
    truth = {f: grid[f].reshape(n_snap, M) for f in ("u", "v", "phi")}
    st_val = {f: sampling.bilinear(full[f], full["lat"], full["lon"], slat, slon)
              for f in ("u", "v", "phi")}
    rng = np.random.default_rng(SPLIT_SEED); perm = rng.permutation(n_snap)
    val_s = np.sort(perm[:N_VAL])

    dev = device()
    q = Q.build((gx.min(), gx.max()), (gy.min(), gy.max()), nx=NX, ny=NY, n_quad=NQ)
    el = q["elems"]
    hx = 0.5 * (el[:, 0, 1] - el[:, 0, 0]); hy = 0.5 * (el[:, 1, 1] - el[:, 1, 0])
    PHI, PXI, PETA = T.tensor_basis(P_ORDER, q["ref"])
    E, K, Qn = len(el), PHI.shape[0], PHI.shape[1]
    lat = s.lat0 + np.rad2deg(q["points"][..., 1] * s.L0 / C.EARTH_R)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=torch.float32, device=dev)
    kk = dict(PHI=t(np.broadcast_to(PHI, (E, K, Qn)).copy()),
              PHIX=t(PXI[None] / hx[:, None, None]),
              PHIY=t(PETA[None] / hy[:, None, None]),
              W=t(q["weights"]), area=t(4 * hx * hy),
              F=t(G.coriolis(lat) / s.f0), mx=t(G.map_factor_x(lat, s.lat0)))
    ph = dict(Ro=s.Ro, Pi=s.Pi, E=C.E_TILDE_PRIMARY, F=kk["F"], mx=kk["mx"])
    print(f"{E} interior elements x {K} test functions x {Qn} Gauss pts "
          f"= {len(q['flat'])} collocation (shared with Stage 4)\n")

    obs_idx = {(N, r): sampling.draw(len(slat), N, seed=1000 * N + r)
               for N in DENSITIES for r in range(N_REAL)}

    def run(N, snaps, lam, rung, n_real=N_REAL_SELECT, seed=0):
        B = n_real * len(snaps)
        xo = np.empty((B, N, 2)); yo = np.empty((B, N, 3)); xq = np.empty((B, M, 2))
        for a in range(n_real):
            i = obs_idx[(N, a)]
            for b, tt in enumerate(snaps):
                j = a * len(snaps) + b
                xo[j] = st_xy[i]
                yo[j] = np.column_stack([st_val[f][tt][i] for f in ("u", "v", "phi")])
                xq[j] = g_xy
        Xc = torch.as_tensor(np.repeat(q["flat"][None], B, 0),
                             dtype=torch.float32, device=dev)
        if rung == "averaged":
            ex = lambda net, st: lam * PT.averaged_loss(net, Xc, W=kk["W"],
                                                        area=kk["area"], **ph)
        else:
            ex = lambda net, st: lam * PT.weak_loss(
                net, Xc, PHI=kk["PHI"], PHIX=kk["PHIX"], PHIY=kk["PHIY"],
                W=kk["W"], area=kk["area"], **ph)
        pred, _ = fit(xo, yo, xq, steps=C.TRAIN_STEPS, lr=C.TRAIN_LR,
                      width=C.NET_WIDTH, depth=C.NET_DEPTH, seed=seed, extra_loss=ex)
        p = pred.reshape(n_real, len(snaps), M, 3)
        return float(np.mean([metrics.vector_rmse(p[r, :, :, 0] - truth["u"][snaps],
                                                  p[r, :, :, 1] - truth["v"][snaps])
                              for r in range(n_real)]))

    out, t0 = {}, time.time()
    for rung in ("averaged", "weak"):
        out[rung] = {}
        for N in DENSITIES:
            curve = {}
            for lam in LAMBDAS:
                curve[lam] = run(N, val_s, lam, rung)
                print(f"  {rung:9s} N={N:3d}  lambda={lam:.0e}  "
                      f"RMSE {curve[lam]:.4f}   ({time.time()-t0:.0f}s)")
            best = min(curve, key=curve.get)
            plateau = sum(1 for v in curve.values() if v < 1.05 * curve[best])
            out[rung][N] = {"curve": {f"{k:.0e}": v for k, v in curve.items()},
                            "best_lambda": best, "best": curve[best],
                            "plateau": plateau}
            print(f"  {rung:9s} N={N:3d}  best {best:.0e} -> {curve[best]:.4f}   "
                  f"plateau {plateau}/{len(LAMBDAS)}\n")
            (C.OUT_TAB / "stage5_sweep.json").write_text(json.dumps(out, indent=2))
    print(f"  results -> {C.OUT_TAB/'stage5_sweep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
