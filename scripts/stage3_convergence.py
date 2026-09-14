"""Stage 3 -- is the joint MLP converged?

The MLP defines the y-axis of every later plot: skill gain is measured relative to
it. v5.1's confounder list flags exactly this -- "a method that appears worse may
simply be under-trained" -- and kriging currently beats the MLP at four of five
densities. Before that is reported as a property of the methods, it has to be shown
not to be a property of the optimiser budget.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, sampling, metrics
from vpinn.nets import fit
from vpinn.scaling import Scales
from stage3_baselines import load, DENSITIES, N_REAL

STEP_GRID = [1000, 2000, 5000, 10000, 20000]
WIDTHS = [(64, 3), (128, 3), (64, 5)]
N_TEST_REAL = 8


def main() -> int:
    s, full, grid = load()
    n_snap = full["u"].shape[0]
    slat, slon = sampling.load_stations()
    sx, sy = s.xy_nd(slat, slon); st_xy = np.column_stack([sx, sy])
    GLA, GLO = np.meshgrid(grid["lat"], grid["lon"], indexing="ij")
    gx, gy = s.xy_nd(GLA, GLO); g_xy = np.column_stack([gx.ravel(), gy.ravel()])
    M = g_xy.shape[0]
    truth = {f: grid[f].reshape(n_snap, M) for f in ("u", "v", "phi")}
    st_val = {f: sampling.bilinear(full[f], full["lat"], full["lon"], slat, slon)
              for f in ("u", "v", "phi")}
    snaps = np.arange(12)          # validation snapshots only

    def build(N):
        B = N_TEST_REAL * len(snaps)
        xo = np.empty((B, N, 2)); yo = np.empty((B, N, 3)); xq = np.empty((B, M, 2))
        for a in range(N_TEST_REAL):
            i = sampling.draw(len(slat), N, seed=1000 * N + a)
            for b, t in enumerate(snaps):
                k = a * len(snaps) + b
                xo[k] = st_xy[i]
                yo[k] = np.column_stack([st_val[f][t][i] for f in ("u", "v", "phi")])
                xq[k] = g_xy
        return xo, yo, xq

    def err(pred, N):
        p = pred.reshape(N_TEST_REAL, len(snaps), M, 3)
        return float(np.mean([metrics.vector_rmse(p[r, :, :, 0] - truth["u"][snaps],
                                                  p[r, :, :, 1] - truth["v"][snaps])
                              for r in range(N_TEST_REAL)]))

    out = {}
    for N in (108, 27, 7):
        xo, yo, xq = build(N)
        print(f"\nN = {N}")
        print(f"  {'steps':>7}  {'wind RMSE':>10}  {'train MSE':>10}  {'sec':>6}")
        row = {}
        for st in STEP_GRID:
            t0 = time.time()
            pred, mse = fit(xo, yo, xq, steps=st, weight_decay=0.0, seed=0)
            e = err(pred, N)
            row[st] = e
            print(f"  {st:7d}  {e:10.4f}  {mse:10.2e}  {time.time()-t0:6.1f}")
        out[f"N={N}"] = row
        best = min(row, key=row.get)
        gain = 1 - row[best] / row[2000]
        print(f"  best {best} steps; {gain*100:+.1f}% vs the 2000 used in Stage 3")

    print("\narchitecture at N = 27, 10000 steps")
    xo, yo, xq = build(27)
    arch = {}
    for w, d in WIDTHS:
        pred, mse = fit(xo, yo, xq, steps=10000, width=w, depth=d, seed=0)
        arch[f"{w}x{d}"] = err(pred, 27)
        print(f"  width {w:3d} depth {d}  wind RMSE {arch[f'{w}x{d}']:.4f}  "
              f"train MSE {mse:.2e}")

    (C.OUT_TAB / "stage3_convergence.json").write_text(
        json.dumps({"steps": out, "architecture": arch}, indent=2))
    print(f"\n  results -> {C.OUT_TAB/'stage3_convergence.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
