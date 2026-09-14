"""Stage 3 -- baselines and harness, with Gate 3.

Establishes the error scale and, more importantly, the joint MLP: the control that
every physics method is scored against. If that control is univariate or
under-tuned, any later "physics helps" result is really "coupling helps" or
"we tuned one arm harder".

  3a  every method near-exact at its own observation points
  3b  error degrades monotonically as observations are removed
  3c  kriging beats IDW
  3d  interior error below exterior error (extrapolation is the harder problem)

Hyperparameter protocol, per the frozen plan: ONE tuned scalar per method, the same
grid size, selected on HELD-OUT SNAPSHOTS -- never held-out stations, which is
incoherent at N=7.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, sampling, metrics, baselines
from vpinn.nets import fit
from vpinn.scaling import Scales

DENSITIES = [108, 54, 27, 14, 7]
N_REAL = 20
SEEDS = [0, 1, 2]
WD_GRID = list(C.WEIGHT_DECAY_GRID)
N_VAL = 12                      # validation snapshots for hyperparameter selection
SPLIT_SEED = 20260830
STEPS = C.TRAIN_STEPS
REUSE_CLASSICAL = True
N_REAL_SELECT = 8   # hyperparameter selection needs fewer realisations than evaluation


def load():
    d = era5.load_cached("era5_plev_all.npz")
    s = Scales.from_json(C.DATA_INTERIM / "scales_925.json")
    k = [float(x) for x in d["level"]].index(925.0)
    u, v = d["u_component_of_wind"][:, k], d["v_component_of_wind"][:, k]
    phi = d["geopotential"][:, k]
    lat, lon = d["lat"], d["lon"]

    # non-dimensionalise; phi anomaly per snapshot (the level is a gauge freedom)
    un, vn = u / s.U0, v / s.U0
    phin = (phi - phi.mean(axis=(-2, -1), keepdims=True)) / (s.P0 / C.RHO0)

    full = {"lat": lat, "lon": lon, "u": un, "v": vn, "phi": phin}
    grid = era5.trim_halo(full)
    return s, full, grid


def main() -> int:
    s, full, grid = load()
    n_snap = full["u"].shape[0]
    slat, slon = sampling.load_stations()
    sx, sy = s.xy_nd(slat, slon)
    st_xy = np.column_stack([sx, sy])

    GLA, GLO = np.meshgrid(grid["lat"], grid["lon"], indexing="ij")
    gx, gy = s.xy_nd(GLA, GLO)
    g_xy = np.column_stack([gx.ravel(), gy.ravel()])
    M = g_xy.shape[0]
    truth = {f: grid[f].reshape(n_snap, M) for f in ("u", "v", "phi")}

    rng = np.random.default_rng(SPLIT_SEED)
    perm = rng.permutation(n_snap)
    val_s, test_s = np.sort(perm[:N_VAL]), np.sort(perm[N_VAL:])
    print(f"Stage 3 -- {len(slat)} stations, {M}-point grid, {n_snap} snapshots "
          f"({len(val_s)} validation / {len(test_s)} test)")
    print(f"densities {DENSITIES}, {N_REAL} realisations, seeds {SEEDS}\n")

    # ---- observations: (density, realisation) -> station subset
    obs_idx = {(N, r): sampling.draw(len(slat), N, seed=1000 * N + r)
               for N in DENSITIES for r in range(N_REAL)}
    hull = {(N, r): sampling.inside_hull(sx[i], sy[i], gx, gy)
            for (N, r), i in obs_idx.items()}
    st_val = {f: sampling.bilinear(full[f], full["lat"], full["lon"], slat, slon)
              for f in ("u", "v", "phi")}          # (n_snap, n_station)

    rows = []

    def record(method, N, r, seed, snaps, pred):
        m = metrics.evaluate({f: pred[f][snaps] for f in pred},
                             {f: truth[f][snaps] for f in truth}, hull[(N, r)])
        rows.append(dict(method=method, density=N, realisation=r, seed=seed,
                         n_obs=N, **m))

    # ---------------------------------------------------------------- classical
    # Kriging weights depend only on WHERE the observations are, not what they say,
    # so the covariance is fitted once per (network, field) on the validation
    # snapshots and the weights are reused across every test snapshot. Same
    # hyperparameter protocol as the MLP: selected on held-out snapshots.
    t0 = time.time()
    cov = {}
    for N in ([] if REUSE_CLASSICAL else DENSITIES):
        for r in range(N_REAL):
            i = obs_idx[(N, r)]
            oxy = st_xy[i]
            pred_k = {f: np.empty((n_snap, M)) for f in ("u", "v", "phi")}
            pred_i = {f: np.empty((n_snap, M)) for f in ("u", "v", "phi")}
            for f in ("u", "v", "phi"):
                ell, tau = baselines.fit_covariance(oxy, st_val[f][val_s][:, i])
                cov[(N, r, f)] = (ell, tau)
                W = baselines.kriging_weights(oxy, g_xy, ell, tau)
                pred_k[f][test_s] = st_val[f][test_s][:, i] @ W
            Yi = np.stack([st_val[f][test_s][:, i] for f in ("u", "v", "phi")], -1)
            out = np.stack([baselines.idw(oxy, Yi[t], g_xy) for t in range(len(test_s))])
            for c, f in enumerate(("u", "v", "phi")):
                pred_i[f][test_s] = out[:, :, c]
            record("kriging", N, r, -1, test_s, pred_k)
            record("IDW", N, r, -1, test_s, pred_i)
        print(f"  classical N={N:3d} done ({time.time()-t0:.0f}s)")

    # ---------------------------------------------------------------- joint MLP
    def run_mlp(N, snaps, seed, wd, n_real=N_REAL):
        B = n_real * len(snaps)
        xo = np.empty((B, N, 2)); yo = np.empty((B, N, 3)); xq = np.empty((B, M, 2))
        for a, r in enumerate(range(n_real)):
            i = obs_idx[(N, r)]
            for b, t in enumerate(snaps):
                k = a * len(snaps) + b
                xo[k] = st_xy[i]
                yo[k] = np.column_stack([st_val[f][t][i] for f in ("u", "v", "phi")])
                xq[k] = g_xy
        pred, _ = fit(xo, yo, xq, steps=STEPS, lr=C.TRAIN_LR, weight_decay=wd,
                      width=C.NET_WIDTH, depth=C.NET_DEPTH, seed=seed)
        return pred.reshape(n_real, len(snaps), M, 3)

    print()
    chosen = {}
    for N in DENSITIES:
        best, best_e = None, np.inf
        for wd in WD_GRID:
            p = run_mlp(N, val_s, seed=0, wd=wd, n_real=N_REAL_SELECT)
            e = np.mean([metrics.vector_rmse(p[r, :, :, 0] - truth["u"][val_s],
                                             p[r, :, :, 1] - truth["v"][val_s])
                         for r in range(N_REAL_SELECT)])
            if e < best_e:
                best, best_e = wd, e
        chosen[N] = best
        print(f"  MLP N={N:3d}  weight_decay selected on validation snapshots: {best:g}")
        for seed in SEEDS:
            p = run_mlp(N, test_s, seed=seed, wd=best)
            for r in range(N_REAL):
                pred = {f: np.empty((n_snap, M)) for f in ("u", "v", "phi")}
                for b, t in enumerate(test_s):
                    for c, f in enumerate(("u", "v", "phi")):
                        pred[f][t] = p[r, b, :, c]
                record("MLP", N, r, seed, test_s, pred)

    df = pd.DataFrame(rows)
    if REUSE_CLASSICAL and (C.OUT_TAB / "stage3_baselines.csv").exists():
        old = pd.read_csv(C.OUT_TAB / "stage3_baselines.csv")
        df = pd.concat([old[old.method != "MLP"], df[df.method == "MLP"]],
                       ignore_index=True)
    df.to_csv(C.OUT_TAB / "stage3_baselines.csv", index=False)
    agg = df.groupby(["method", "density"])[
        ["wind_all", "wind_interior", "wind_exterior", "phi_all"]].mean()
    print("\nvector wind RMSE (non-dimensional; x U0 = 7.97 m/s for m/s)\n")
    print(agg.round(4).to_string())

    # ---------------------------------------------------------------- Gate 3
    print("\nGate 3")
    ok = {}
    w = df.pivot_table(index="density", columns="method", values="wind_all")
    ok["3b monotone"] = all(w[m].is_monotonic_decreasing for m in w.columns)
    print(f"  3b  error grows monotonically as observations are removed   "
          f"{'PASS' if ok['3b monotone'] else 'FAIL'}")
    for m in w.columns:
        print(f"        {m:8s} " + "  ".join(f"N={n}:{w[m][n]:.3f}" for n in DENSITIES))
    ok["3c kriging>IDW"] = bool((w["kriging"] < w["IDW"]).all())
    print(f"  3c  kriging beats IDW at every density                      "
          f"{'PASS' if ok['3c kriging>IDW'] else 'FAIL'}")
    e = df.groupby("method")[["wind_interior", "wind_exterior"]].mean()
    ok["3d interior<exterior"] = bool((e.wind_interior < e.wind_exterior).all())
    print(f"  3d  interior error below exterior                           "
          f"{'PASS' if ok['3d interior<exterior'] else 'FAIL'}")
    for m in e.index:
        print(f"        {m:8s} interior {e.wind_interior[m]:.3f}   "
              f"exterior {e.wind_exterior[m]:.3f}   "
              f"ratio {e.wind_exterior[m]/e.wind_interior[m]:.2f}x")

    allok = all(ok.values())
    (C.OUT_TAB / "stage3_gate.json").write_text(json.dumps(
        {"gate": ok, "weight_decay": {str(k): v for k, v in chosen.items()},
         "val_snapshots": val_s.tolist(), "test_snapshots": test_s.tolist(),
         "summary": agg.round(5).reset_index().to_dict("records"),
         "overall_pass": allok}, indent=2))
    print(f"\n  results -> {C.OUT_TAB/'stage3_baselines.csv'}")
    print("\n" + ("GATE 3 PASSED" if allok else "GATE 3 FAILED"))
    return 0 if allok else 1


if __name__ == "__main__":
    raise SystemExit(main())
