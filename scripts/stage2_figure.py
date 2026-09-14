"""Stage 2 figure -- closure atlas, final (40 snapshots, imposable constraint)."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from vpinn import config as C
from vpinn import era5, physics
from vpinn.scaling import Scales
from stage2_final_atlas import level_fields, scan, norm_res, TERMS

BLUE, RED, GOLD = "#1D5FA8", "#A6304A", "#9A6415"
COL = {"925 hPa": BLUE, "850 hPa": RED}
fin = json.loads((C.OUT_TAB / "stage2_final.json").read_text())
d = era5.load_cached("era5_plev_all.npz")
base = Scales.from_json(C.DATA_INTERIM / "scales.json")

fig, ax = plt.subplots(2, 2, figsize=(12, 9))
fig.suptitle("Stage 2 — closure atlas (40 snapshots, imposable constraint)\n"
             "central Iowa, cool season, 21 UTC — how well does the reduced "
             "momentum model describe ERA5?", fontsize=12)

# (a) gamma scans
A = ax[0, 0]
for L in ("925 hPa", "850 hPa"):
    lv = int(L.split()[0]); F = level_fields(d, lv)
    m = fin["levels"][L]
    s = Scales(L0=base.L0, U0=m["U0"], P0=m["P0"], f0=base.f0,
               lat0=base.lat0, lon0=base.lon0)
    E, floor, lead, curve = scan(F, s)
    A.plot(np.linspace(0, 3, 121), curve / lead * 100, color=COL[L], lw=1.9, label=L)
    A.plot(E, floor * 100, "o", color=COL[L], ms=8, mec="w", mew=1.3)
    A.annotate(f"Ẽ*={E:.3f}\n{floor*100:.1f}%", (E, floor * 100),
               textcoords="offset points", xytext=(10, 8), fontsize=9, color=COL[L])
A.set_xlabel("Ẽ = γ / f₀   (drag / Coriolis)")
A.set_ylabel("closure residual  (% of leading term)")
A.set_title("(a) model-error floor vs imposed drag")
A.legend(fontsize=9); A.set_ylim(20, 120); A.grid(alpha=.15)

# (b) term budget at 925
A = ax[0, 1]
F = level_fields(d, 925); m = fin["levels"]["925 hPa"]
s925 = Scales(L0=base.L0, U0=m["U0"], P0=m["P0"], f0=base.f0,
              lat0=base.lat0, lon0=base.lon0)
t = norm_res(F, s925, m["E_star"])
lead = max(float(np.median(t[k])) for k in TERMS)
names = list(TERMS) + ["residual"]
vals = [float(np.median(t[k])) / lead * 100 for k in names]
cols = [BLUE] * len(TERMS) + [GOLD]
A.barh(np.arange(len(names)), vals, color=cols)
A.set_yticks(np.arange(len(names))); A.set_yticklabels(names)
A.invert_yaxis(); A.axvline(100, color="k", lw=.6, ls="--")
for i, v in enumerate(vals):
    A.text(v + 2, i, f"{v:.0f}%", va="center", fontsize=9)
A.set_xlabel("% of leading term"); A.set_xlim(0, 118)
A.set_title("(b) term budget at 925 hPa\ngold = what the model fails to explain")
A.grid(alpha=.15, axis="x")

# (c) validity axis
A = ax[1, 0]
tab = fin["constraint_table"]
order = sorted(tab, key=tab.get)
ys = np.arange(len(order))
cols = [GOLD if k == "correct" else BLUE for k in order]
A.barh(ys, [tab[k] * 100 for k in order], color=cols, height=.6)
A.axvline(tab["correct"] * 100, color=GOLD, ls=":", lw=1.4)
A.set_yticks(ys); A.set_yticklabels(order, fontsize=9); A.invert_yaxis()
for i, k in enumerate(order):
    A.text(tab[k] * 100 + 3, i, f"{tab[k]*100:.0f}%", va="center", fontsize=8)
A.set_xlabel("normalised closure residual  (% of leading term)")
A.set_title("(c) the measured validity axis — Stage 6's x-axis\n"
            "'no advection' sits LEFT of correct physics")
A.set_xlim(0, 205); A.grid(alpha=.15, axis="x")

# (d) per-snapshot spread
A = ax[1, 1]
ps = pd.read_csv(C.OUT_TAB / "stage2_per_snapshot_925.csv")
for k, c in (("correct", GOLD), ("gamma = 0", BLUE), ("no Coriolis", RED)):
    A.hist(ps[k] * 100, bins=16, alpha=.6, color=c, label=k)
A.set_xlabel("closure residual per snapshot  (% of leading term)")
A.set_ylabel("snapshots"); A.legend(fontsize=9)
A.set_title("(d) validity varies snapshot to snapshot\n— Stage 7 stratifies on this")
A.grid(alpha=.15, axis="y")

fig.tight_layout(rect=[0, 0, 1, 0.93])
out = C.OUT_FIG / "stage2_closure_atlas.png"
fig.savefig(out, dpi=140); plt.close(fig)
print(f"figure -> {out}")
