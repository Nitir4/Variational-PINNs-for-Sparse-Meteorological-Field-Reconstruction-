"""Stage 6 (rerun) -- money-plot y-axis, WITH the convex-hull split.

Identical configuration to the first sweep; the only change is that
per-snapshot errors are now retained split into interior/exterior of the
sampled convex hull, plus the geopotential anomaly error. The first run
aggregated over all grid points and discarded both -- my omission.
Interior and exterior are different problems: outside the hull kriging
reverts to its mean while a physical constraint can still propagate
structure, so that is where any physics effect should be largest.


Reconstruction skill under each of the nine constraints, swept over lambda, at three
densities. The x-axis (each constraint's physics floor, in field units) is already
measured in stage6_floor.json.

Design follows the Stage 7 pilot rather than the frozen defaults:
  * 5 realisations, not 20 -- realisation variance is 2.1% of the total and the
    pilot shows 9 would resolve a 1% effect against it. Over-provisioned.
  * all 40 snapshots per run, split into validation and test AFTER the fact, so one
    pass yields both the selection curve and the reported result.
  * per-snapshot errors retained, because snapshots carry 88.5% of the variance and
    the cluster bootstrap has to run on them.
  * lambda selected by the noise-aware rule, not argmin.

Writes incrementally: a partial sweep is still usable.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import geometry as G, physics_torch as PT, quadrature as Q
from vpinn import sampling, metrics
from vpinn.constraints import SET, FAMILY
from vpinn.nets import fit, device
from vpinn.scaling import Scales
from stage3_baselines import load, N_VAL, SPLIT_SEED

DENSITIES = [108, 27, 7]
# TRIMMED from six values. Stages 4 and 5 already established that lambda >= 1e-2 is
# catastrophic at every density and every enforcement rung -- those points sit deep
# in the regime the project has characterised and add nothing to the money plot. The
# four retained values still bracket the transition, and still give Fix 1 both of its
# readings: a tuned lambda per constraint and a common fixed lambda across them.
LAMBDAS = [1e-6, 1e-5, 1e-4, 1e-3]
# 3, not 5. The Stage 7 pilot measured realisation variance at 2.1% of the total
# against 88.5% for snapshots, so realisations were heavily over-provisioned. All 40
# snapshots are retained, because that is the axis carrying the statistics.
N_REAL = 3
SEED = 0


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

    dev = device()
    q = Q.build((gx.min(), gx.max()), (gy.min(), gy.max()), nx=6, ny=6, n_quad=3)
    clat = s.lat0 + np.rad2deg(q["flat"][:, 1] * s.L0 / C.EARTH_R)
    Fc = torch.tensor(G.coriolis(clat) / s.f0, dtype=torch.float32, device=dev)
    mxc = torch.tensor(G.map_factor_x(clat, s.lat0), dtype=torch.float32, device=dev)

    # Stage 3 selected weight decay per density on held-out snapshots. Apply it to
    # EVERY method, so the MLP baseline is properly regularised and the physics arms
    # stay matched to it -- an under-tuned baseline inflates every skill gain, which
    # is the failure Stage 3 itself caught.
    WD = {int(k): v for k, v in
          json.load(open(C.OUT_TAB / "stage3_gate.json"))["weight_decay"].items()}

    obs = {(N, r): sampling.draw(len(slat), N, seed=1000 * N + r)
           for N in DENSITIES for r in range(N_REAL)}
    hull = {k: sampling.inside_hull(sx[i], sy[i], gx, gy) for k, i in obs.items()}
    snaps = np.arange(n_snap)

    def build(N):
        B = N_REAL * n_snap
        xo = np.empty((B, N, 2)); yo = np.empty((B, N, 3))
        for a in range(N_REAL):
            i = obs[(N, a)]
            for b, t in enumerate(snaps):
                k = a * n_snap + b
                xo[k] = st_xy[i]
                yo[k] = np.column_stack([st_val[f][t][i] for f in ("u", "v", "phi")])
        return xo, yo, np.repeat(g_xy[None], B, 0)

    def run(N, spec, lam, xo, yo, xq, Xc):
        # weight decay from Stage 3, matched across all methods at this density
        if lam == 0 or spec is None:
            ex = None
        elif spec["kind"] == "smooth":
            ex = lambda net, st: lam * PT.smoothness_loss(net, Xc, mxc)
        else:
            kw = dict(Ro=s.Ro, Pi=s.Pi, E=spec["E"], F=Fc, mx=mxc,
                      terms=spec.get("terms"), flip_f=spec.get("flip", False))
            ex = lambda net, st: lam * PT.strong_loss(net, Xc, **kw)
        p, _ = fit(xo, yo, xq, steps=C.TRAIN_STEPS, lr=C.TRAIN_LR,
                   weight_decay=WD[N], width=C.NET_WIDTH, depth=C.NET_DEPTH,
                   seed=SEED, extra_loss=ex)
        p = p.reshape(N_REAL, n_snap, M, 3)
        se = (p[..., 0] - truth["u"][None]) ** 2 + (p[..., 1] - truth["v"][None]) ** 2
        out = np.empty((N_REAL, n_snap, 4))
        for r in range(N_REAL):
            m = hull[(N, r)]                       # hull depends on the realisation
            out[r, :, 0] = np.sqrt(se[r].mean(-1))
            out[r, :, 1] = np.sqrt(se[r][:, m].mean(-1)) if m.sum() else np.nan
            out[r, :, 2] = np.sqrt(se[r][:, ~m].mean(-1)) if (~m).sum() else np.nan
            pa = p[r, :, :, 2] - p[r, :, :, 2].mean(-1, keepdims=True)
            ta = truth["phi"] - truth["phi"].mean(-1, keepdims=True)
            out[r, :, 3] = np.sqrt(((pa - ta) ** 2).mean(-1))
        return out                                  # (R, T, 4)

    out, t0 = {}, time.time()
    outf = C.OUT_TAB / "stage6_sweep_hull.json"
    store = C.DATA_INTERIM / "stage6_errors_hull.npz"
    err_store = {}
    total = len(DENSITIES) * (1 + len(SET) * len(LAMBDAS))
    done = 0
    for N in DENSITIES:
        xo, yo, xq = build(N)
        Xc = torch.as_tensor(np.repeat(q["flat"][None], xo.shape[0], 0),
                             dtype=torch.float32, device=dev)
        base = run(N, None, 0.0, xo, yo, xq, Xc); done += 1
        err_store[f"{N}|MLP"] = base
        print(f"[{done}/{total}] N={N:3d} MLP baseline  val {base[:, val_s, 0].mean():.4f}"
              f"  test {base[:, test_s, 0].mean():.4f}   ({time.time()-t0:.0f}s)", flush=True)
        out.setdefault(str(N), {})["MLP"] = {
            "val": float(base[:, val_s, 0].mean()), "test": float(base[:, test_s, 0].mean())}
        for name, spec in SET.items():
            curve, tests = {}, {}
            for lam in LAMBDAS:
                e = run(N, spec, lam, xo, yo, xq, Xc); done += 1
                err_store[f"{N}|{name}|{lam:.0e}"] = e
                curve[lam] = float(e[:, val_s, 0].mean())
                tests[lam] = float(e[:, test_s, 0].mean())
                print(f"[{done}/{total}] N={N:3d} {name:>15} lam={lam:.0e}  "
                      f"val {curve[lam]:.4f} test {tests[lam]:.4f}   "
                      f"({time.time()-t0:.0f}s)", flush=True)
            sel = metrics.select_lambda(curve, len(val_s))
            out[str(N)][name] = {
                "family": FAMILY[name],
                "curve_val": {f"{k:.0e}": v for k, v in curve.items()},
                "curve_test": {f"{k:.0e}": v for k, v in tests.items()},
                "selection": {k: (f"{v:.0e}" if isinstance(v, float) and v < 1 else v)
                              for k, v in sel.items()},
                "test_at_selected": tests[sel["selected"]],
                "test_at_argmin": tests[sel["argmin"]],
                "skill_gain": 1.0 - tests[sel["selected"]] / out[str(N)]["MLP"]["test"],
                "floor": None}
            outf.write_text(json.dumps(out, indent=2))
            np.savez_compressed(store, **err_store)
    print(f"\n  results -> {outf}\n  per-snapshot errors -> {store}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
