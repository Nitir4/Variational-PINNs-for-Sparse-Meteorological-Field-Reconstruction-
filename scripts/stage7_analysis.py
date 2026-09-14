"""Stage 7 -- the money plot and its statistics.

Significance is decided per comparison by a snapshot-clustered paired bootstrap, not
by a single global "minimum detectable effect". A global MDE is the wrong instrument
here: the variance of the paired difference depends on how much the constraint
actually moves the solution, so at lambda = 1e-6 it is near zero and at lambda = 1e-3
it is large. One number cannot serve both.

Snapshots are the cluster because the Stage 7 pilot measured them at 88.5% of total
variance against 2.1% for realisations.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn.constraints import FAMILY

BOOT = 10000
FIXED_LAM = "1e-03"      # common lambda for the Fix 1 fixed-lambda reading


def boot_ci(D, rng, n=BOOT):
    """Snapshot-clustered bootstrap of the mean paired difference. D is (R, T)."""
    T = D.shape[1]
    idx = rng.integers(0, T, (n, T))
    means = D[:, idx].mean(axis=(0, 2))
    return float(D.mean()), tuple(np.percentile(means, [2.5, 97.5]))


def main() -> int:
    sw = json.load(open(C.OUT_TAB / "stage6_sweep.json"))
    fl = json.load(open(C.OUT_TAB / "stage6_floor.json")); fl.pop("_meta", None)
    E = np.load(C.DATA_INTERIM / "stage6_errors.npz")
    rng = np.random.default_rng(0)
    out = {}

    for N in ("108", "27", "7"):
        mlp = E[f"{N}|MLP"]
        base = float(mlp.mean())
        print(f"\nN = {N}   MLP baseline {base:.4f}"
              f"   (skill gain > 0 means better than the MLP)")
        print(f"  {'constraint':>16} {'family':>15} {'floor':>7} {'sel':>7} "
              f"{'gain %':>8} {'95% CI':>20} {'sig':>4}   {'fixed 1e-3':>10}")
        out[N] = {"mlp": base, "rows": []}
        for name, v in sw[N].items():
            if name == "MLP":
                continue
            lam = v["selection"]["selected"]
            D_sel = E[f"{N}|{name}|{lam}"] - mlp
            m, (lo, hi) = boot_ci(D_sel, rng)
            gain, glo, ghi = (-m / base * 100, -hi / base * 100, -lo / base * 100)
            sig = "yes" if (glo > 0) or (ghi < 0) else "-"
            D_fix = E[f"{N}|{name}|{FIXED_LAM}"] - mlp
            gfix = -float(D_fix.mean()) / base * 100
            floor = fl[name]["floor"]["1e+00"]
            print(f"  {name:>16} {FAMILY[name]:>15} {floor:7.4f} {lam:>7} "
                  f"{gain:+8.2f} [{glo:+7.2f},{ghi:+7.2f}] {sig:>4}   {gfix:+9.1f}")
            out[N]["rows"].append(dict(constraint=name, family=FAMILY[name],
                                       floor=floor, lam=lam, gain=gain,
                                       ci=[glo, ghi], significant=sig == "yes",
                                       gain_fixed=gfix))

    # gamma, for free: which gamma maximises reconstruction skill?
    print("\ngamma from reconstruction skill (free from the sweep)")
    gmap = {"gamma = 0": 0.0, "gamma = 0.5x": 0.5, "correct": 1.0,
            "gamma = 2x": 2.0, "gamma = 3x": 3.0}
    for N in ("108", "27", "7"):
        rows = {r["constraint"]: r["gain"] for r in out[N]["rows"]}
        best = max(gmap, key=lambda k: rows.get(k, -1e9))
        print(f"  N={N:>3}  skill-maximising gamma = {gmap[best]*C.E_TILDE_PRIMARY:.3f} "
              f"({best})   vs closure-minimising {C.E_TILDE_PRIMARY:.3f}")

    (C.OUT_TAB / "stage7_analysis.json").write_text(json.dumps(out, indent=2))
    print(f"\n  results -> {C.OUT_TAB/'stage7_analysis.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
