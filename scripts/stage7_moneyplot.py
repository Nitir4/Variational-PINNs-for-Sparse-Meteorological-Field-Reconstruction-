"""Plot sparse-fit gains against a dense-fit wind RMSE diagnostic."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import spearmanr
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C

BLUE, RED, GOLD, GREY = "#1D5FA8", "#A6304A", "#9A6415", "#6B7A8C"
FAM_C = {"right coupling": BLUE, "wrong coupling": RED, "no coupling": GOLD}
COL = {"108": GREY, "27": BLUE, "7": RED}
F = json.load(open(C.OUT_TAB / "stage7_final.json"))
sw = json.load(open(C.OUT_TAB / "stage6_sweep_hull.json"))

print("Descriptive Spearman correlation across the nine penalty variants")
for N in ("108", "27", "7"):
    r = F[N]["rows"]
    fo = np.array([x["floor"] for x in r])
    for chan in ("wind_interior", "phi"):
        for lab, key in (("tuned lambda", "gain"), ("fixed 1e-3", "gain_fixed")):
            rho, p = spearmanr(fo, [x[chan][key] for x in r])
            print(f"  N={N:>3}  {chan:>13}  {lab:>13}  rho {rho:+.3f}  (p={p:.3f})")

fig, ax = plt.subplots(2, 2, figsize=(12.5, 9.6))
fig.suptitle("Sparse interpolation gains by penalty and sampled site count\n"
             "925 hPa ERA5, central Iowa, 28 evaluation snapshots\n"
             "Pointwise 95% intervals from a paired snapshot bootstrap", fontsize=12)

for j, (chan, title) in enumerate((
        ("wind_interior", "(a) Interior wind with wind-tuned weights"),
        ("phi", "(b) Geopotential anomaly with wind-tuned weights"))):
    A = ax[0, j]
    for N in ("108", "27", "7"):
        r = F[N]["rows"]
        A.plot([x["floor"] for x in r], [x[chan]["gain"] for x in r], "o", ms=8,
               color=COL[N], alpha=.85, label=f"N={N}")
        for x in r:
            g = x[chan]
            A.errorbar(x["floor"], g["gain"],
                       yerr=[[g["gain"] - g["ci"][0]], [g["ci"][1] - g["gain"]]],
                       color=COL[N], alpha=.35, capsize=2, lw=1)
    A.axhline(0, color="k", lw=.8)
    A.axvline(F["27"]["rows"][0]["floor"], color=BLUE, ls=":", lw=1)
    A.set_xlabel("Dense-fit wind RMSE at λ = 1")
    A.set_ylabel("skill gain over joint MLP  (%)")
    A.set_title(title, fontsize=10); A.legend(fontsize=8); A.grid(alpha=.15)

# (c) matched lambda = 1e-3 at the sparsest density -- the family separation
A = ax[1, 0]
r = F["7"]["rows"]
for x in r:
    for chan, mk, fill in (("wind_interior", "o", None), ("phi", "s", "white")):
        g = x[chan]
        A.errorbar(x["floor"], g["gain_fixed"],
                   yerr=[[g["gain_fixed"] - g["ci_fixed"][0]],
                         [g["ci_fixed"][1] - g["gain_fixed"]]],
                   fmt=mk, ms=8, color=FAM_C[x["family"]], mfc=fill,
                   mec=FAM_C[x["family"]], mew=1.6, capsize=2, lw=1, alpha=.9)
rho = spearmanr([x["floor"] for x in r], [x["phi"]["gain_fixed"] for x in r]).statistic
A.axhline(0, color="k", lw=.8)
A.set_xlabel("Dense-fit wind RMSE at λ = 1")
A.set_ylabel("Gain over joint MLP at λ = 1e-3 (%)")
A.set_title("(c) Seven sites and a fixed numerical weight\n"
            f"Geopotential rank correlation across penalties: ρ = {rho:+.2f}",
            fontsize=10)
A.grid(alpha=.15)
H = [Line2D([], [], ls="", marker="o", ms=8, color="#444", label="wind (interior)"),
     Line2D([], [], ls="", marker="s", ms=8, mfc="white", mec="#444",
            label="geopotential")]
H += [Line2D([], [], ls="", marker="o", ms=8, color=c, label=f)
      for f, c in FAM_C.items()]
A.legend(handles=H, fontsize=8, loc="lower left")

# (d) lambda curves at N=27, wind
A = ax[1, 1]
fam = {x["constraint"]: x["family"] for x in F["27"]["rows"]}
for name in ("correct", "no advection", "f sign flipped", "smoothness"):
    cur = sw["27"][name]["curve_test"]
    lams = sorted(cur, key=float)
    A.plot([float(l) for l in lams], [cur[l] for l in lams], marker="o", ms=5,
           color=FAM_C[fam[name]],
           ls="--" if name == "no advection" else "-", label=name)
A.axhline(F["27"]["mlp"]["wind_all"], color="k", ls="--", lw=1, label="joint MLP")
A.set_xscale("log"); A.set_yscale("log")
A.set_xlabel("λ"); A.set_ylabel("test wind RMSE (all points)")
A.set_title("(d) Wind error by penalty weight at 27 sites", fontsize=10)
A.legend(fontsize=8); A.grid(alpha=.15, which="both")

fig.tight_layout(rect=[0, 0, 1, 0.97])
out = C.OUT_FIG / "stage7_money_plot.png"
fig.savefig(out, dpi=140); plt.close(fig)
print(f"\nfigure -> {out}")
