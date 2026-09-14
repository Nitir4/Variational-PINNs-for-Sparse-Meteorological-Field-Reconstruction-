"""Stage 4 -- lambda sweep for the strong-form PINN.

Reports the FULL lambda curve, not just its optimum. A method with a broad plateau
is practically better than one with a knife-edge optimum, and that is a result in
its own right -- it is also the form H3-robust takes if mean performance ties.

lambda is selected on held-out SNAPSHOTS, never held-out stations: at N=7 a
station-based validation split leaves four points to train on.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import geometry as G, physics_torch as PT, quadrature as Q, sampling, metrics
from vpinn.nets import fit, device
from vpinn.scaling import Scales
from stage3_baselines import load, N_REAL, N_VAL, SPLIT_SEED

DENSITIES = [108, 27, 7]
LAMBDAS = [1e-6, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1]
SEEDS = [0, 1]
N_REAL_SELECT = 8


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
    val_s, test_s = np.sort(perm[:N_VAL]), np.sort(perm[N_VAL:])

    q = Q.build((gx.min(), gx.max()), (gy.min(), gy.max()), nx=6, ny=6, n_quad=3)
    cx = q["flat"]
    clat = s.lat0 + np.rad2deg(cx[:, 1] * s.L0 / C.EARTH_R)
    dev = device()
    cf = dict(Ro=s.Ro, Pi=s.Pi, E=C.E_TILDE_PRIMARY,
              F=torch.tensor(G.coriolis(clat) / s.f0, dtype=torch.float32, device=dev),
              mx=torch.tensor(G.map_factor_x(clat, s.lat0), dtype=torch.float32, device=dev))
    print(f"collocation: {q['n_elem']} interior elements x {q['n_quad']**2} pts "
          f"= {len(cx)} (outer ring masked, shared with Stage 5)\n")

    obs_idx = {(N, r): sampling.draw(len(slat), N, seed=1000 * N + r)
               for N in DENSITIES for r in range(N_REAL)}
    hull = {k: sampling.inside_hull(sx[i], sy[i], gx, gy) for k, i in obs_idx.items()}

    def run(N, snaps, seed, lam, n_real):
        B = n_real * len(snaps)
        xo = np.empty((B, N, 2)); yo = np.empty((B, N, 3)); xq = np.empty((B, M, 2))
        for a in range(n_real):
            i = obs_idx[(N, a)]
            for b, t in enumerate(snaps):
                k = a * len(snaps) + b
                xo[k] = st_xy[i]
                yo[k] = np.column_stack([st_val[f][t][i] for f in ("u", "v", "phi")])
                xq[k] = g_xy
        Xc = torch.as_tensor(np.repeat(cx[None], B, 0), dtype=torch.float32, device=dev)
        ex = None if lam == 0 else (lambda net, st: lam * PT.strong_loss(net, Xc, **cf))
        pred, _ = fit(xo, yo, xq, steps=C.TRAIN_STEPS, lr=C.TRAIN_LR,
                      width=C.NET_WIDTH, depth=C.NET_DEPTH, seed=seed, extra_loss=ex)
        return pred.reshape(n_real, len(snaps), M, 3)

    def werr(p, snaps, n_real):
        return float(np.mean([metrics.vector_rmse(p[r, :, :, 0] - truth["u"][snaps],
                                                  p[r, :, :, 1] - truth["v"][snaps])
                              for r in range(n_real)]))

    out, t0 = {}, time.time()
    for N in DENSITIES:
        curve = {}
        for lam in LAMBDAS:
            curve[lam] = werr(run(N, val_s, 0, lam, N_REAL_SELECT), val_s, N_REAL_SELECT)
            print(f"  N={N:3d}  lambda={lam:.0e}  validation wind RMSE "
                  f"{curve[lam]:.4f}   ({time.time()-t0:.0f}s)")
        best = min(curve, key=curve.get)
        rows = []
        for seed in SEEDS:
            p = run(N, test_s, seed, best, N_REAL)
            for r in range(N_REAL):
                m = metrics.evaluate(
                    {f: p[r, :, :, c] for c, f in enumerate(("u", "v", "phi"))},
                    {f: truth[f][test_s] for f in truth}, hull[(N, r)])
                rows.append(dict(density=N, seed=seed, realisation=r, lam=best, **m))
        out[N] = {"curve": {f"{k:.0e}": v for k, v in curve.items()},
                  "lambda_selected": best,
                  "plateau_width": sum(1 for v in curve.values()
                                       if v < 1.05 * curve[best]),
                  "test": rows}
        e = np.mean([r["wind_all"] for r in rows])
        print(f"  N={N:3d}  selected lambda {best:.0e}  test wind RMSE {e:.4f}  "
              f"(plateau {out[N]['plateau_width']}/{len(LAMBDAS)} within 5%)\n")

    (C.OUT_TAB / "stage4_sweep.json").write_text(json.dumps(out, indent=2))
    print(f"  results -> {C.OUT_TAB/'stage4_sweep.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
