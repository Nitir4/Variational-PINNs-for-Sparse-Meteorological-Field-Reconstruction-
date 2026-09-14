"""Stage 4 -- strong-form PINN, with Gate 4.

  4a  lambda = 0 reproduces the joint MLP exactly
  4b  the autodiff residual agrees with the independent numpy residual
        i   on an ANALYTIC field, where both paths can be exact
        ii  on a densely-fitted network, the real code path

4b is the gate that protects everything downstream. Stage 2 computes closure in
dimensional units with spherical-metric finite differences; Stages 4-6 compute it
non-dimensionally inside the network by autodiff on tangent-plane coordinates. Those
are entirely separate implementations. If they disagree, one is wrong and no later
comparison means anything -- and the PINN alone cannot tell you which.
"""
from __future__ import annotations
import json, sys, time
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, geometry as G, physics, physics_torch as PT, quadrature as Q
from vpinn import sampling, metrics
from vpinn.nets import BatchedMLP, fit, device
from vpinn.scaling import Scales
from stage3_baselines import load

RESULTS = {}


def coeffs(s, lat_of_pts, E=None):
    """Non-dimensional coefficients at a set of points."""
    F = G.coriolis(lat_of_pts) / s.f0
    mx = G.map_factor_x(lat_of_pts, s.lat0)
    return dict(Ro=s.Ro, Pi=s.Pi, E=C.E_TILDE_PRIMARY if E is None else E,
                F=torch.as_tensor(F, dtype=torch.float32, device=device()),
                mx=torch.as_tensor(mx, dtype=torch.float32, device=device()))


def latlon_from_nd(s, x_nd, y_nd):
    lat = s.lat0 + np.rad2deg(y_nd * s.L0 / C.EARTH_R)
    lon = s.lon0 + np.rad2deg(x_nd * s.L0 / (C.EARTH_R * np.cos(np.deg2rad(s.lat0))))
    return lat, lon


# ---------------------------------------------------------------- Gate 4b(i)
def gate_4b_analytic(s):
    """Analytic field, both paths exact. Validates signs, coefficients, map factor."""
    lat = np.arange(39.0, 44.01, 0.25)
    lon = np.arange(-96.5, -89.99, 0.25)
    LA, LO = np.meshgrid(lat, lon, indexing="ij")

    def fields_np(la, lo):
        a = np.deg2rad((la - 41.5) * 40.0); b = np.deg2rad((lo + 93.25) * 30.0)
        u = 8.0 + 3.0 * np.sin(a) * np.cos(b)
        v = -2.0 + 2.5 * np.cos(a + 0.4 * b)
        phi = 7600.0 + 120.0 * np.sin(0.8 * a + b)
        return u, v, phi

    u, v, phi = fields_np(LA, LO)
    E = C.E_TILDE_PRIMARY
    Ru, Rv, _ = physics.momentum_residual_plev(
        u[None], v[None], phi[None], lat, lon, s.gamma_from_E(E), s.lat0,
        terms={"tendency": False, "vertical": False})
    sc = s.f0 * s.U0
    Ru_ref, Rv_ref = Ru[0] / sc, Rv[0] / sc

    dev = device()
    x_nd, y_nd = s.xy_nd(LA, LO)
    X = torch.tensor(np.stack([x_nd.ravel(), y_nd.ravel()], -1)[None],
                     dtype=torch.float64, device=dev)

    class Analytic(torch.nn.Module):
        def forward(self, X):
            xn, yn = X[..., 0], X[..., 1]
            la = s.lat0 + torch.rad2deg(yn * s.L0 / C.EARTH_R)
            lo = s.lon0 + torch.rad2deg(
                xn * s.L0 / (C.EARTH_R * np.cos(np.deg2rad(s.lat0))))
            a = torch.deg2rad((la - 41.5) * 40.0); b = torch.deg2rad((lo + 93.25) * 30.0)
            u = 8.0 + 3.0 * torch.sin(a) * torch.cos(b)
            v = -2.0 + 2.5 * torch.cos(a + 0.4 * b)
            phi = 7600.0 + 120.0 * torch.sin(0.8 * a + b)
            return torch.stack([u / s.U0, v / s.U0, phi / (s.P0 / C.RHO0)], -1)

    F = torch.tensor(G.coriolis(LA.ravel()) / s.f0, dtype=torch.float64, device=dev)
    mx = torch.tensor(G.map_factor_x(LA.ravel(), s.lat0), dtype=torch.float64, device=dev)
    ru, rv = PT.residual(Analytic(), X, Ro=s.Ro, Pi=s.Pi, E=E, F=F, mx=mx)
    ru = ru[0].detach().cpu().numpy().reshape(LA.shape)
    rv = rv[0].detach().cpu().numpy().reshape(LA.shape)

    sl = (slice(2, -2), slice(2, -2))
    scale = np.abs(np.hypot(Ru_ref, Rv_ref)[sl]).max()
    err = float(max(np.abs(ru - Ru_ref)[sl].max(), np.abs(rv - Rv_ref)[sl].max()) / scale)
    ok = err < 2e-3          # limited by the 2nd-order finite difference in numpy

    # what omitting the map factor would have cost
    ru2, _ = PT.residual(Analytic(), X, Ro=s.Ro, Pi=s.Pi, E=E, F=F,
                         mx=torch.ones_like(mx))
    err_nomx = float(np.abs(ru2[0].detach().cpu().numpy().reshape(LA.shape)
                            - Ru_ref)[sl].max() / scale)
    RESULTS["gate4b_i_analytic"] = {"rel_err": err, "tol": 2e-3,
                                    "rel_err_without_map_factor": err_nomx,
                                    "pass": bool(ok)}
    print(f"  4b-i  analytic field    autodiff vs numpy: {err:.2e}  (tol 2e-3)"
          f"   {'PASS' if ok else 'FAIL'}")
    print(f"        without map factor {err_nomx:.2e}  "
          f"({err_nomx/max(err,1e-12):.0f}x worse)")
    return ok


# ---------------------------------------------------------------- Gate 4a, 4b(ii)
def gates_network(s, full, grid):
    n_snap = full["u"].shape[0]
    GLA, GLO = np.meshgrid(grid["lat"], grid["lon"], indexing="ij")
    gx, gy = s.xy_nd(GLA, GLO)
    g_xy = np.column_stack([gx.ravel(), gy.ravel()])
    M = g_xy.shape[0]
    T = 8
    yo = np.stack([np.stack([grid[f][t].ravel() for f in ("u", "v", "phi")], -1)
                   for t in range(T)])
    xo = np.repeat(g_xy[None], T, 0)
    cf = coeffs(s, GLA.ravel())

    # 4a: lambda = 0 must reproduce the MLP bit for bit
    p0, _ = fit(xo, yo, xo, steps=400, lr=C.TRAIN_LR, seed=0)
    def zero_phys(net, step):
        return 0.0 * PT.strong_loss(net, torch.as_tensor(
            xo, dtype=torch.float32, device=device()), **cf)
    p1, _ = fit(xo, yo, xo, steps=400, lr=C.TRAIN_LR, seed=0, extra_loss=zero_phys)
    d = float(np.max(np.abs(p0 - p1)))
    ok_a = d < 1e-5
    RESULTS["gate4a_lambda_zero"] = {"max_abs_diff": d, "tol": 1e-5, "pass": bool(ok_a)}
    print(f"  4a    lambda = 0        reproduces the MLP: max diff {d:.2e}"
          f"      {'PASS' if ok_a else 'FAIL'}")

    # 4b-ii: dense fit, autodiff residual vs the numpy residual
    pred, mse = fit(xo, yo, xo, steps=C.TRAIN_STEPS, lr=C.TRAIN_LR, seed=0)
    dev = device()
    net = BatchedMLP(T, width=C.NET_WIDTH, depth=C.NET_DEPTH, seed=0, dev=dev)
    Xt = torch.as_tensor(xo, dtype=torch.float32, device=dev)
    Yt = torch.as_tensor(yo, dtype=torch.float32, device=dev)
    opt = torch.optim.Adam(net.parameters(), lr=C.TRAIN_LR)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=C.TRAIN_STEPS)
    for _ in range(C.TRAIN_STEPS):
        opt.zero_grad(set_to_none=True)
        ((net(Xt) - Yt) ** 2).mean().backward(); opt.step(); sch.step()
    ru, rv = PT.residual(net, Xt, **cf)
    ru = ru.detach().cpu().numpy(); rv = rv.detach().cpu().numpy()

    u = full["u"]; v = full["v"]; phi = full["phi"] * (s.P0 / C.RHO0)
    Ru, Rv, _ = physics.momentum_residual_plev(
        u[:T] * s.U0, v[:T] * s.U0, phi[:T], full["lat"], full["lon"],
        s.gamma_from_E(C.E_TILDE_PRIMARY), s.lat0,
        terms={"tendency": False, "vertical": False})
    ref = era5.trim_halo({"lat": full["lat"], "lon": full["lon"],
                          "ru": Ru / (s.f0 * s.U0), "rv": Rv / (s.f0 * s.U0)})
    RU, RV = ref["ru"].reshape(T, M), ref["rv"].reshape(T, M)

    r = np.corrcoef(np.concatenate([ru.ravel(), rv.ravel()]),
                    np.concatenate([RU.ravel(), RV.ravel()]))[0, 1]
    rel = float(np.sqrt(np.mean((ru - RU) ** 2 + (rv - RV) ** 2)
                        / np.mean(RU ** 2 + RV ** 2)))
    ok_b = bool(r > 0.9 and rel < 0.5)
    RESULTS["gate4b_ii_dense_fit"] = {"correlation": float(r), "rel_rms_diff": rel,
                                      "train_mse": mse, "pass": ok_b}
    print(f"  4b-ii dense fit         corr {r:.3f}, relative RMS diff {rel:.3f}"
          f"   (fit MSE {mse:.1e})   {'PASS' if ok_b else 'FAIL'}")
    return ok_a and ok_b


def main() -> int:
    print("Stage 4 -- strong-form PINN\n")
    s, full, grid = load()
    s = Scales.from_json(C.DATA_INTERIM / "scales_925.json")
    print(f"  Ro {s.Ro:.3f}   Pi {s.Pi:.3f}   E~ {C.E_TILDE_PRIMARY:.3f}\n")
    print("Gate 4")
    ok = gate_4b_analytic(s) & gates_network(s, full, grid)
    RESULTS["overall_pass"] = bool(ok)
    (C.OUT_TAB / "stage4_gate.json").write_text(json.dumps(RESULTS, indent=2))
    print("\n" + ("GATE 4 PASSED" if ok else "GATE 4 FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
