"""Stage 7 final -- analysis over both fields, with the hull split.

Channels stored per (realisation, snapshot): 0 wind all points, 1 wind interior to the
sampled convex hull, 2 wind exterior, 3 geopotential anomaly.

Reported on the 28 TEST snapshots only. The 12 validation snapshots selected lambda,
so including them makes the reported gain partly in-sample. An earlier draft of this
script averaged over all 40; the shift is small (< 1 point on every arm, and no
significance flips at N=27) but the split is pre-registered and there is no reason to
spend it. Both readings are written, `test` primary and `all40` alongside.

Channel 2 is REPORTED BUT NOT INTERPRETED. The boundary masking excludes the outer
ring of elements -- 56% of the domain -- and the hull exterior sits almost entirely
inside it (0% of the exterior has physics imposed at N=108, 7% at N=27). The exterior
is, by construction, the region the constraint was excluded from, so it cannot answer
where physics helps. Two individually-correct controls that collide.
"""
from __future__ import annotations
import csv, json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn.constraints import FAMILY
from stage3_baselines import N_VAL, SPLIT_SEED

CH = {"wind_all": 0, "wind_interior": 1, "wind_exterior": 2, "phi": 3}
BOOT = 10000
FIXED_LAM = "1e-03"      # common lambda across arms -- the v5.1 Fix 1 second reading


def main() -> int:
    sw = json.load(open(C.OUT_TAB / "stage6_sweep_hull.json"))
    fl = json.load(open(C.OUT_TAB / "stage6_floor.json")); fl.pop("_meta", None)
    E = np.load(C.DATA_INTERIM / "stage6_errors_hull.npz")
    n_snap = E["108|MLP"].shape[1]
    perm = np.random.default_rng(SPLIT_SEED).permutation(n_snap)
    test_s = np.sort(perm[N_VAL:])
    rng = np.random.default_rng(0)
    out = {"_meta": {"snapshots_reported": int(test_s.size), "split_seed": SPLIT_SEED,
                     "bootstrap": BOOT, "fixed_lambda": FIXED_LAM,
                     "note": "gains on held-out test snapshots; cluster = snapshot"}}

    def boot(D, base):
        T = D.shape[1]; idx = rng.integers(0, T, (BOOT, T))
        m = D[:, idx].mean(axis=(0, 2))
        lo, hi = np.percentile(m, [2.5, 97.5])
        return -hi / base * 100, -lo / base * 100

    for N in ("108", "27", "7"):
        mlp = E[f"{N}|MLP"][:, test_s]
        mlp_all = E[f"{N}|MLP"]
        out[N] = {"mlp": {k: float(mlp[..., c].mean()) for k, c in CH.items()},
                  "rows": []}
        print(f"\n{'='*100}\nN = {N}   MLP:  wind {mlp[...,0].mean():.4f} "
              f"(interior {mlp[...,1].mean():.4f}, exterior {mlp[...,2].mean():.4f})   "
              f"phi {mlp[...,3].mean():.4f}")
        print(f"  {'constraint':>16} {'family':>15} {'floor':>7} "
              f"{'WIND interior':>23} {'GEOPOTENTIAL':>23}")
        for name in sw[N]:
            if name == "MLP":
                continue
            lam = sw[N][name]["selection"]["selected"]
            e = E[f"{N}|{name}|{lam}"][:, test_s]
            e_all = E[f"{N}|{name}|{lam}"]
            e_fix = E[f"{N}|{name}|{FIXED_LAM}"][:, test_s]
            r = {"constraint": name, "family": FAMILY[name],
                 "floor": fl[name]["floor"]["1e+00"], "lam": lam}
            for k, c in CH.items():
                base = float(mlp[..., c].mean())
                lo, hi = boot(e[..., c] - mlp[..., c], base)
                flo, fhi = boot(e_fix[..., c] - mlp[..., c], base)
                r[k] = {
                    "gain": float((1 - e[..., c].mean() / base) * 100),
                    "ci": [float(lo), float(hi)],
                    "sig": bool(lo > 0 or hi < 0),
                    "gain_fixed": float((1 - e_fix[..., c].mean() / base) * 100),
                    "ci_fixed": [float(flo), float(fhi)],
                    "sig_fixed": bool(flo > 0 or fhi < 0),
                    "gain_all40": float(
                        (1 - e_all[..., c].mean() / mlp_all[..., c].mean()) * 100),
                }
            out[N]["rows"].append(r)
            wi, ph = r["wind_interior"], r["phi"]
            print(f"  {name:>16} {FAMILY[name]:>15} {r['floor']:7.4f} "
                  f"{wi['gain']:+7.2f}{'*' if wi['sig'] else ' '}"
                  f"[{wi['ci'][0]:+6.2f},{wi['ci'][1]:+6.2f}] "
                  f"{ph['gain']:+7.2f}{'*' if ph['sig'] else ' '}"
                  f"[{ph['ci'][0]:+6.2f},{ph['ci'][1]:+6.2f}]")

    print(f"\n{'='*100}\nwhich constraints clear zero, by field")
    print(f"  {'density':>8} {'wind interior':>40} {'geopotential':>40}")
    for N in ("108", "27", "7"):
        w = [r["constraint"] for r in out[N]["rows"] if r["wind_interior"]["sig"]]
        p = [r["constraint"] for r in out[N]["rows"] if r["phi"]["sig"]]
        print(f"  {N:>8} {len(w):>2}: {', '.join(w)[:34]:>34} "
              f"{len(p):>2}: {', '.join(p)[:34]:>34}")

    (C.OUT_TAB / "stage7_final.json").write_text(json.dumps(out, indent=2))

    csv_path = C.OUT_TAB / "stage7_final_summary.csv"
    with open(csv_path, "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["density", "constraint", "family", "physics_floor", "channel",
                    "mlp_baseline", "gain_pct", "ci_lo", "ci_hi", "significant",
                    "selected_lambda", "gain_pct_at_lambda_1e-3",
                    "ci_lo_at_1e-3", "ci_hi_at_1e-3", "significant_at_1e-3"])
        for N in ("108", "27", "7"):
            for r in out[N]["rows"]:
                for k in CH:
                    g = r[k]
                    w.writerow([N, r["constraint"], r["family"], f"{r['floor']:.4f}", k,
                                f"{out[N]['mlp'][k]:.5f}", f"{g['gain']:.3f}",
                                f"{g['ci'][0]:.3f}", f"{g['ci'][1]:.3f}",
                                int(g["sig"]), r["lam"], f"{g['gain_fixed']:.2f}",
                                f"{g['ci_fixed'][0]:.2f}", f"{g['ci_fixed'][1]:.2f}",
                                int(g["sig_fixed"])])
    print(f"\n  results -> {C.OUT_TAB/'stage7_final.json'}\n  table   -> {csv_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
