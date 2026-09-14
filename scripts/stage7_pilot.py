"""Stage 7 -- the power pilot.

v5.1 requires this before committing to the main matrix: measure the
realisation-level spread of the PAIRED difference, and compute what effect size the
design is actually positioned to detect. Without it, outcome F ("no method
consistently wins") is an uninterpretable shrug rather than a bounded statement.

It also decides how to spend the remaining compute. The Stage 6 y-axis sweep is
5-10 GPU-hours at 20 realisations; if the paired SD says 10 suffice, that halves.

Three things are measured:
  * the variance decomposition -- realisation vs snapshot vs seed
  * how much the paired comparison buys over the unpaired one
  * the minimum detectable effect at 80% power, and the n required for a target
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import geometry as G, physics_torch as PT, quadrature as Q
from vpinn import sampling, metrics
from vpinn.nets import fit, device
from vpinn.scaling import Scales
from stage3_baselines import load, N_REAL, N_VAL, SPLIT_SEED

DENSITY = 27
SEEDS = [0, 1]
LAM_PINN = 1e-6          # selected at N=27 in Stage 4
BOOT = 4000


def main() -> int:
    s = Scales.from_json(C.DATA_INTERIM / "scales_925.json")
    _, full, grid = load()
    n_snap = full["u"].shape[0]
    slat, slon = sampling.load_stations()
    sx, sy = s.xy_nd(slat, slon); st_xy = np.column_stack([sx, sy])
    GLA, GLO = np.meshgrid(grid["lat"], grid["lon"], indexing="ij")
    gx, gy = s.xy_nd(GLA, GLO); g_xy = np.column_stack([gx.ravel(), gy.ravel()])
    M = g_xy.shape[0]
    rng = np.random.default_rng(SPLIT_SEED); perm = rng.permutation(n_snap)
    test_s = np.sort(perm[N_VAL:]); T = len(test_s)
    truth = {f: grid[f].reshape(n_snap, M)[test_s] for f in ("u", "v", "phi")}
    st_val = {f: sampling.bilinear(full[f], full["lat"], full["lon"], slat, slon)
              for f in ("u", "v", "phi")}

    dev = device()
    q = Q.build((gx.min(), gx.max()), (gy.min(), gy.max()), nx=6, ny=6, n_quad=3)
    clat = s.lat0 + np.rad2deg(q["flat"][:, 1] * s.L0 / C.EARTH_R)
    cf = dict(Ro=s.Ro, Pi=s.Pi, E=C.E_TILDE_PRIMARY,
              F=torch.tensor(G.coriolis(clat) / s.f0, dtype=torch.float32, device=dev),
              mx=torch.tensor(G.map_factor_x(clat, s.lat0), dtype=torch.float32, device=dev))

    obs = {r: sampling.draw(len(slat), DENSITY, seed=1000 * DENSITY + r)
           for r in range(N_REAL)}
    B = N_REAL * T
    xo = np.empty((B, DENSITY, 2)); yo = np.empty((B, DENSITY, 3))
    xq = np.repeat(g_xy[None], B, 0)
    for a in range(N_REAL):
        i = obs[a]
        for b, t in enumerate(test_s):
            k = a * T + b
            xo[k] = st_xy[i]
            yo[k] = np.column_stack([st_val[f][t][i] for f in ("u", "v", "phi")])
    Xc = torch.as_tensor(np.repeat(q["flat"][None], B, 0),
                         dtype=torch.float32, device=dev)

    print(f"power pilot: N={DENSITY}, {N_REAL} realisations x {T} snapshots "
          f"x {len(SEEDS)} seeds\n")
    err = {}
    t0 = time.time()
    for name, lam in (("MLP", 0.0), ("PINN", LAM_PINN)):
        for seed in SEEDS:
            ex = None if lam == 0 else (
                lambda net, st: lam * PT.strong_loss(net, Xc, **cf))
            p, _ = fit(xo, yo, xq, steps=C.TRAIN_STEPS, lr=C.TRAIN_LR,
                       width=C.NET_WIDTH, depth=C.NET_DEPTH, seed=seed, extra_loss=ex)
            p = p.reshape(N_REAL, T, M, 3)
            # per (realisation, snapshot) vector wind RMSE
            e = np.sqrt(((p[..., 0] - truth["u"][None]) ** 2
                         + (p[..., 1] - truth["v"][None]) ** 2).mean(-1))
            err[(name, seed)] = e
            print(f"  {name:5s} seed {seed}: mean {e.mean():.4f}   ({time.time()-t0:.0f}s)")

    E_mlp = np.mean([err[("MLP", s_)] for s_ in SEEDS], 0)      # (R, T)
    E_pin = np.mean([err[("PINN", s_)] for s_ in SEEDS], 0)
    D = E_pin - E_mlp                                            # paired difference

    print("\nvariance decomposition of the wind RMSE (MLP)")
    tot = E_mlp.var()
    v_real = E_mlp.mean(1).var(); v_snap = E_mlp.mean(0).var()
    v_seed = np.var([err[("MLP", s_)].mean() for s_ in SEEDS])
    print(f"  across realisations  {v_real:.3e}   ({v_real/tot*100:5.1f}% of total)")
    print(f"  across snapshots     {v_snap:.3e}   ({v_snap/tot*100:5.1f}% of total)")
    print(f"  across seeds         {v_seed:.3e}   ({v_seed/tot*100:5.1f}% of total)")
    print("  -> the dominant axis is the one to replicate; seeds are not it")

    print("\npaired vs unpaired comparison (PINN - MLP)")
    d_real = D.mean(1)                       # one number per realisation
    sd_unpaired = np.sqrt(E_pin.mean(1).var(ddof=1) + E_mlp.mean(1).var(ddof=1))
    sd_paired = d_real.std(ddof=1)
    print(f"  mean difference        {d_real.mean():+.5f}")
    print(f"  SD across realisations, unpaired {sd_unpaired:.5f}")
    print(f"                           paired {sd_paired:.5f}   "
          f"({sd_unpaired/sd_paired:.1f}x tighter)")

    # cluster bootstrap over snapshots (the coarser independent unit)
    rs = np.random.default_rng(0)
    bs = np.array([D[:, rs.integers(0, T, T)].mean() for _ in range(BOOT)])
    lo, hi = np.percentile(bs, [2.5, 97.5])
    # and over realisations, for comparison
    br = np.array([d_real[rs.integers(0, N_REAL, N_REAL)].mean() for _ in range(BOOT)])
    lo_r, hi_r = np.percentile(br, [2.5, 97.5])
    print(f"\n95% CI on the mean paired difference")
    print(f"  cluster-bootstrap over snapshots     [{lo:+.5f}, {hi:+.5f}]")
    print(f"  bootstrap over realisations          [{lo_r:+.5f}, {hi_r:+.5f}]")
    print(f"  -> report the wider one; here that is "
          f"{'snapshots' if (hi-lo) > (hi_r-lo_r) else 'realisations'}")

    print("\npower (paired, two-sided, alpha = 0.05, 80%)")
    k = (1.96 + 0.8416) ** 2
    base = E_mlp.mean()
    for n in (5, 10, 20, 40):
        mde = np.sqrt(k / n) * sd_paired
        print(f"  n = {n:2d} realisations  -> minimum detectable effect "
              f"{mde:.5f}  ({mde/base*100:.2f}% of baseline)")
    for pct in (1.0, 2.0, 5.0):
        need = k * (sd_paired / (pct / 100 * base)) ** 2
        print(f"  to detect a {pct:.0f}% effect  -> n = {np.ceil(need):.0f} realisations")

    out = dict(density=DENSITY, n_real=N_REAL, n_snap=T, seeds=SEEDS,
               mean_diff=float(d_real.mean()), sd_paired=float(sd_paired),
               sd_unpaired=float(sd_unpaired),
               ci_snapshot=[float(lo), float(hi)], ci_realisation=[float(lo_r), float(hi_r)],
               var_realisation=float(v_real), var_snapshot=float(v_snap),
               var_seed=float(v_seed), baseline=float(base),
               mde={str(n): float(np.sqrt(k / n) * sd_paired) for n in (5, 10, 20, 40)})
    (C.OUT_TAB / "stage7_pilot.json").write_text(json.dumps(out, indent=2))
    np.savez(C.DATA_INTERIM / "stage7_pilot_errors.npz", mlp=E_mlp, pinn=E_pin)
    print(f"\n  results -> {C.OUT_TAB/'stage7_pilot.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
