"""Stage 5 -- weak form and the mechanism ladder, with Gate 5.

  5a  test functions vanish at +-1; derivative identity; orthogonality
  5b  Gauss-Legendre exactness
  5c  IBP form == direct form                        <-- the decisive gate
  5d  convergence under quadrature refinement
  5e  weak-loss magnitude stable across element counts (area normalisation works)

5c is what validates the entire variational derivation at once: the integration by
parts, every sign, the map factor inside it, and the vanishing of the boundary terms.
The two forms are computed through deliberately separate code paths -- if they were
assembled from shared code the check would be vacuous.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import geometry as G, physics_torch as PT, quadrature as Q, testfuncs as T
from vpinn.nets import BatchedMLP, device
from vpinn.scaling import Scales

RESULTS = {}
DT = torch.float64


def weak_setup(s, x_range, y_range, nx, ny, n_quad, p, dev, dtype=DT):
    q = Q.build(x_range, y_range, nx=nx, ny=ny, n_quad=n_quad)
    el = q["elems"]
    hx = 0.5 * (el[:, 0, 1] - el[:, 0, 0]); hy = 0.5 * (el[:, 1, 1] - el[:, 1, 0])
    PHI, PXI, PETA = T.tensor_basis(p, q["ref"])
    E, K, Qn = len(el), PHI.shape[0], PHI.shape[1]
    lat = s.lat0 + np.rad2deg(q["points"][..., 1] * s.L0 / C.EARTH_R)
    t = lambda a: torch.as_tensor(np.asarray(a), dtype=dtype, device=dev)
    return dict(
        X=t(q["flat"])[None], PHI=t(np.broadcast_to(PHI, (E, K, Qn)).copy()),
        PHIX=t(PXI[None] / hx[:, None, None]), PHIY=t(PETA[None] / hy[:, None, None]),
        W=t(q["weights"]), area=t(4 * hx * hy),
        F=t(G.coriolis(lat) / s.f0), mx=t(G.map_factor_x(lat, s.lat0)),
        n_elem=E, n_test=K, n_quad=n_quad, q=q)


class Analytic(torch.nn.Module):
    """Smooth analytic field, so quadrature error is the only thing being measured."""
    def __init__(self, s):
        super().__init__(); self.s = s

    def forward(self, X):
        s = self.s
        xn, yn = X[..., 0], X[..., 1]
        la = s.lat0 + torch.rad2deg(yn * s.L0 / C.EARTH_R)
        lo = s.lon0 + torch.rad2deg(xn * s.L0 / (C.EARTH_R * np.cos(np.deg2rad(s.lat0))))
        a = torch.deg2rad((la - 41.5) * 40.0); b = torch.deg2rad((lo + 93.25) * 30.0)
        return torch.stack([(8.0 + 3.0 * torch.sin(a) * torch.cos(b)) / s.U0,
                            (-2.0 + 2.5 * torch.cos(a + 0.4 * b)) / s.U0,
                            (7600.0 + 120.0 * torch.sin(0.8 * a + b))
                            / (s.P0 / C.RHO0)], -1)


def phys(s, k):
    return dict(Ro=s.Ro, Pi=s.Pi, E=C.E_TILDE_PRIMARY, F=k["F"], mx=k["mx"])


def compare(net, k, s):
    """Max relative disagreement between the IBP and direct weak residuals."""
    a_u, a_v = PT.weak_residual(net, k["X"], k["PHI"], k["PHIX"], k["PHIY"],
                                k["W"], k["area"], **phys(s, k))
    b_u, b_v = PT.weak_residual_direct(net, k["X"], k["PHI"], k["W"], k["area"],
                                       **phys(s, k))
    scale = float(torch.sqrt((b_u ** 2 + b_v ** 2).mean()).detach())
    err = float(torch.max(torch.max((a_u - b_u).abs()), torch.max((a_v - b_v).abs()))
                .detach()) / scale
    return err, scale


def main() -> int:
    print("Stage 5 -- weak form and mechanism ladder\n")
    s = Scales.from_json(C.DATA_INTERIM / "scales_925.json")
    dev = device()
    xr, yr = (-1.0, 1.0), (-0.9, 0.9)
    P_ORDER = 2

    # ---- 5a
    xi = np.array([-1.0, 1.0]); f, _ = T.phi_1d(4, xi)
    x = np.linspace(-0.99, 0.99, 400); h = 1e-6
    f0, d0 = T.phi_1d(4, x)
    fp, _ = T.phi_1d(4, x + h); fm, _ = T.phi_1d(4, x - h)
    xg, wg = np.polynomial.legendre.leggauss(12)
    _, dg = T.phi_1d(4, xg)
    Gm = (dg * wg) @ dg.T
    off = float(np.abs(Gm - np.diag(np.diag(Gm))).max())
    e_end, e_der = float(np.abs(f).max()), float(np.abs(d0 - (fp - fm) / (2 * h)).max())
    ok_a = e_end < 1e-14 and e_der < 1e-8 and off < 1e-10
    RESULTS["gate5a"] = {"endpoint": e_end, "derivative_identity": e_der,
                         "orthogonality_offdiag": off, "pass": bool(ok_a)}
    print(f"  5a  phi(+-1)=0 {e_end:.1e}   d/dxi identity {e_der:.1e}   "
          f"orthogonality {off:.1e}   {'PASS' if ok_a else 'FAIL'}")

    # ---- 5b
    q = Q.build(xr, yr, nx=6, ny=6, n_quad=3)
    approx = float((q["weights"] * (q["points"][..., 0] ** 4
                                    * q["points"][..., 1] ** 4)).sum())
    exact = sum((x1 ** 5 - x0 ** 5) / 5 * (y1 ** 5 - y0 ** 5) / 5
                for (x0, x1), (y0, y1) in q["elems"])
    e_q = abs(approx - exact) / abs(exact)
    ok_b = e_q < 1e-12
    RESULTS["gate5b"] = {"rel_err_deg4": e_q, "pass": bool(ok_b)}
    print(f"  5b  Gauss exactness on x^4y^4  rel err {e_q:.1e}"
          f"                    {'PASS' if ok_b else 'FAIL'}")

    # ---- 5c / 5d
    net = Analytic(s)
    print(f"  5c  IBP form vs direct form (analytic field, p={P_ORDER})")
    conv = {}
    for nq in (3, 4, 5, 6, 8):
        k = weak_setup(s, xr, yr, 6, 6, nq, P_ORDER, dev)
        err, _ = compare(net, k, s)
        conv[nq] = err
        print(f"        n_quad={nq}  relative disagreement {err:.3e}")
    ok_c = conv[8] < 1e-6
    ok_d = conv[8] < conv[3]
    RESULTS["gate5c"] = {"by_n_quad": conv, "tol_at_nq8": 1e-6, "pass": bool(ok_c)}
    RESULTS["gate5d"] = {"converges": bool(ok_d), "pass": bool(ok_d)}
    print(f"        {'PASS' if ok_c else 'FAIL'} at n_quad=8 (tol 1e-6)")
    print(f"  5d  converges under quadrature refinement "
          f"({conv[3]:.1e} -> {conv[8]:.1e})        {'PASS' if ok_d else 'FAIL'}")

    # trained-network path too, at the production n_quad
    torch.manual_seed(0)
    mlp = BatchedMLP(1, width=C.NET_WIDTH, depth=C.NET_DEPTH, seed=0, dev=dev).to(DT)
    k3 = weak_setup(s, xr, yr, 6, 6, 3, P_ORDER, dev)
    err_net, _ = compare(mlp, k3, s)
    RESULTS["gate5c_network"] = {"rel_disagreement": err_net}
    print(f"        untrained network at production n_quad=3: {err_net:.3e}")

    # ---- 5e: does the area normalisation make the weak loss element-count invariant?
    print("  5e  weak-loss magnitude vs element count (area normalisation)")
    mags = {}
    for nx in (4, 6, 8, 10):
        k = weak_setup(s, xr, yr, nx, nx, 3, P_ORDER, dev)
        L = float(PT.weak_loss(net, k["X"], PHI=k["PHI"], PHIX=k["PHIX"],
                               PHIY=k["PHIY"], W=k["W"], area=k["area"],
                               **phys(s, k)).detach())
        mags[nx] = L
        print(f"        {nx}x{nx} elements ({k['n_elem']:2d} interior)  "
              f"weak loss {L:.4e}")
    spread = max(mags.values()) / min(mags.values())
    ok_e = spread < 3.0
    RESULTS["gate5e"] = {"by_nx": mags, "spread": spread, "tol": 3.0, "pass": bool(ok_e)}
    print(f"        spread {spread:.2f}x across element counts (tol 3x)"
          f"          {'PASS' if ok_e else 'FAIL'}")

    # ---- the ladder, on one field
    k = weak_setup(s, xr, yr, 6, 6, 3, P_ORDER, dev)
    ls = float(PT.strong_loss(net, k["X"], Ro=s.Ro, Pi=s.Pi, E=C.E_TILDE_PRIMARY,
                              F=k["F"].reshape(-1), mx=k["mx"].reshape(-1)).detach())
    la = float(PT.averaged_loss(net, k["X"], W=k["W"], area=k["area"],
                                **phys(s, k)).detach())
    lw = float(PT.weak_loss(net, k["X"], PHI=k["PHI"], PHIX=k["PHIX"], PHIY=k["PHIY"],
                            W=k["W"], area=k["area"], **phys(s, k)).detach())
    print(f"\n  mechanism ladder on the analytic field "
          f"({k['n_elem']} elements x {k['n_test']} test functions):")
    print(f"    strong (pointwise)        {ls:.4e}")
    print(f"    averaged (phi=1, no IBP)  {la:.4e}   {la/ls:.3f}x strong")
    print(f"    weak (Legendre phi, IBP)  {lw:.4e}   {lw/ls:.3f}x strong")
    RESULTS["ladder"] = {"strong": ls, "averaged": la, "weak": lw}

    ok = ok_a and ok_b and ok_c and ok_d and ok_e
    RESULTS["overall_pass"] = bool(ok)
    (C.OUT_TAB / "stage5_gate.json").write_text(json.dumps(RESULTS, indent=2))
    print("\n" + ("GATE 5 PASSED" if ok else "GATE 5 FAILED"))
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
