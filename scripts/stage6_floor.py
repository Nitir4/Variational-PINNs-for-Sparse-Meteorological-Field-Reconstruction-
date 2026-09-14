"""Stage 6 -- the physics floor: validity measured in FIELD units.

v5.1's Fix 2. Stage 2 measured each constraint's normalised closure residual, but
that is a scalar summary of a directional error: two constraints can violate the
reference field equally while displacing the solution in different directions, and
the damage depends on direction. Normalising by the leading term fixes scale, not
direction.

The physics floor fixes it properly. Fit the DENSE reference field with constraint c
imposed at high lambda, and measure how far the result is pulled from the truth. It
is in the same units as the y-axis of the money plot, so the plot becomes
error-against-error rather than error-against-a-proxy.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import geometry as G, physics_torch as PT, quadrature as Q, metrics
from vpinn.constraints import SET, FAMILY
from vpinn.nets import fit, device
from vpinn.scaling import Scales
from stage3_baselines import load, N_VAL, SPLIT_SEED

LAMBDAS = [1e-2, 1e-1, 1e0]


def main() -> int:
    s = Scales.from_json(C.DATA_INTERIM / "scales_925.json")
    _, full, grid = load()
    n_snap = full["u"].shape[0]
    GLA, GLO = np.meshgrid(grid["lat"], grid["lon"], indexing="ij")
    gx, gy = s.xy_nd(GLA, GLO); g_xy = np.column_stack([gx.ravel(), gy.ravel()])
    M = g_xy.shape[0]
    rng = np.random.default_rng(SPLIT_SEED); perm = rng.permutation(n_snap)
    test_s = np.sort(perm[N_VAL:])
    T = len(test_s)

    truth = {f: grid[f].reshape(n_snap, M)[test_s] for f in ("u", "v", "phi")}
    yo = np.stack([np.stack([grid[f][t].ravel() for f in ("u", "v", "phi")], -1)
                   for t in test_s])
    xo = np.repeat(g_xy[None], T, 0)

    dev = device()
    q = Q.build((gx.min(), gx.max()), (gy.min(), gy.max()), nx=6, ny=6, n_quad=3)
    clat = s.lat0 + np.rad2deg(q["flat"][:, 1] * s.L0 / C.EARTH_R)
    Fc = torch.tensor(G.coriolis(clat) / s.f0, dtype=torch.float32, device=dev)
    mxc = torch.tensor(G.map_factor_x(clat, s.lat0), dtype=torch.float32, device=dev)
    Xc = torch.as_tensor(np.repeat(q["flat"][None], T, 0),
                         dtype=torch.float32, device=dev)

    def loss_fn(spec, lam):
        if spec["kind"] == "smooth":
            return lambda net, st: lam * PT.smoothness_loss(net, Xc, mxc)
        kw = dict(Ro=s.Ro, Pi=s.Pi, E=spec["E"], F=Fc, mx=mxc,
                  terms=spec.get("terms"), flip_f=spec.get("flip", False))
        return lambda net, st: lam * PT.strong_loss(net, Xc, **kw)

    print(f"physics floor: dense fit of {T} snapshots ({M} observations each) "
          f"under each constraint\n")
    base, _ = fit(xo, yo, xo, steps=C.TRAIN_STEPS, lr=C.TRAIN_LR,
                  width=C.NET_WIDTH, depth=C.NET_DEPTH, seed=0)
    e0 = metrics.vector_rmse(base[..., 0] - truth["u"], base[..., 1] - truth["v"])
    print(f"  unconstrained dense fit (lambda = 0): wind RMSE {e0:.4f}\n")

    out, t0 = {}, time.time()
    hdr = f"{'constraint':>16} {'family':>15}" + "".join(f"{f'lam={l:.0e}':>12}" for l in LAMBDAS)
    print(hdr); print("-" * len(hdr))
    for name, spec in SET.items():
        row = {}
        for lam in LAMBDAS:
            p, _ = fit(xo, yo, xo, steps=C.TRAIN_STEPS, lr=C.TRAIN_LR,
                       width=C.NET_WIDTH, depth=C.NET_DEPTH, seed=0,
                       extra_loss=loss_fn(spec, lam))
            row[lam] = metrics.vector_rmse(p[..., 0] - truth["u"],
                                           p[..., 1] - truth["v"])
        out[name] = {"family": FAMILY[name],
                     "floor": {f"{k:.0e}": v for k, v in row.items()},
                     "closure": C.CONSTRAINT_VALIDITY.get(name)}
        print(f"{name:>16} {FAMILY[name]:>15}" + "".join(f"{row[l]:12.4f}" for l in LAMBDAS))
    print("-" * len(hdr))
    print(f"  ({time.time()-t0:.0f}s;  unconstrained baseline {e0:.4f})")

    LF = LAMBDAS[-1]
    fl = {k: v["floor"][f"{LF:.0e}"] for k, v in out.items()}
    ok = fl["f sign flipped"] > 1.5 * fl["correct"]
    print(f"\nGate 6")
    print(f"  flipped-f floor {fl['f sign flipped']:.4f} vs correct {fl['correct']:.4f}"
          f"  ({fl['f sign flipped']/fl['correct']:.2f}x)   "
          f"{'PASS' if ok else 'FAIL'}")

    phys = [k for k in SET if SET[k]["kind"] == "physics"]
    cl = np.array([C.CONSTRAINT_VALIDITY[k] for k in phys])
    fr = np.array([fl[k] for k in phys])
    from scipy.stats import spearmanr
    rho = float(spearmanr(cl, fr).statistic)
    print(f"  Spearman rank agreement, closure residual vs physics floor: {rho:.3f}")
    print(f"    (they need not agree exactly -- where they differ the floor governs,")
    print(f"     because it is in the units the y-axis is measured in)")

    out["_meta"] = {"unconstrained_floor": e0, "lambda_for_floor": LF,
                    "gate6_pass": bool(ok), "spearman_closure_vs_floor": rho}
    (C.OUT_TAB / "stage6_floor.json").write_text(json.dumps(out, indent=2))
    print(f"\n  results -> {C.OUT_TAB/'stage6_floor.json'}")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
