"""Plot the wind and geopotential comparisons at 27 sampled sites."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import to_rgba

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C

BLUE, RED, GOLD = "#1D5FA8", "#A6304A", "#9A6415"
FC = {"right coupling": BLUE, "wrong coupling": RED, "no coupling": GOLD}
F = json.load(open(C.OUT_TAB / "stage7_final.json"))

fig, ax = plt.subplots(1, 3, figsize=(15, 6.2),
                       gridspec_kw={"width_ratios": [1, 1, 1.05]})
fig.suptitle("Wind and geopotential interpolation at 27 sampled sites\n"
             "925 hPa ERA5, wind-based weight selection, gain over the matched MLP\n"
             "Pointwise 95% intervals from a paired snapshot bootstrap", fontsize=12)

rows = F["27"]["rows"]

for j, (chan, title) in enumerate((
        ("wind_interior", "(a) Wind inside the observation hull"),
        ("phi", "(b) Geopotential anomaly over the full grid"))):
    A = ax[j]
    r = sorted(rows, key=lambda x: x[chan]["gain"])
    ys = np.arange(len(r))
    A.barh(ys, [x[chan]["gain"] for x in r],
           xerr=[[x[chan]["gain"] - x[chan]["ci"][0] for x in r],
                 [x[chan]["ci"][1] - x[chan]["gain"] for x in r]],
           color=[to_rgba(FC[x["family"]], 1.0 if x[chan]["sig"] else .34) for x in r],
           height=.66, error_kw=dict(lw=1, capsize=3, ecolor="#55677A"))
    A.axvline(0, color="k", lw=.9)
    A.set_yticks(ys); A.set_yticklabels([x["constraint"] for x in r], fontsize=9)
    A.set_xlabel("skill gain over joint MLP  (%)")
    A.set_title(title, fontsize=10)
    A.grid(alpha=.15, axis="x")
    A.set_xlim(-6, 16)

# (c) the two fields against each other
A = ax[2]
for x in rows:
    A.errorbar(x["wind_interior"]["gain"], x["phi"]["gain"],
               xerr=[[x["wind_interior"]["gain"]-x["wind_interior"]["ci"][0]],
                     [x["wind_interior"]["ci"][1]-x["wind_interior"]["gain"]]],
               yerr=[[x["phi"]["gain"]-x["phi"]["ci"][0]],
                     [x["phi"]["ci"][1]-x["phi"]["gain"]]],
               fmt="o", ms=8, color=FC[x["family"]], alpha=.85, capsize=2, lw=1)
    if x["constraint"] in {"no advection", "smoothness", "f sign flipped"}:
        A.annotate(x["constraint"], (x["wind_interior"]["gain"], x["phi"]["gain"]),
                   textcoords="offset points", xytext=(7, 5), fontsize=7.5,
                   color=FC[x["family"]])
A.axhline(0, color="k", lw=.9); A.axvline(0, color="k", lw=.9)
A.plot([-3, 11], [-3, 11], "k--", lw=.8, alpha=.4)
A.set_xlabel("wind skill gain  (%)"); A.set_ylabel("geopotential skill gain  (%)")
A.set_title("(c) Gain by field\nDashed line indicates equal gains", fontsize=10)
A.grid(alpha=.15)
for f, c in FC.items():
    A.plot([], [], "o", color=c, label=f)
A.legend(fontsize=8, loc="lower right")

fig.tight_layout(rect=[0, 0, 1, 0.97])
out = C.OUT_FIG / "stage7_field_dependence.png"
fig.savefig(out, dpi=140); plt.close(fig)
print(f"figure -> {out}  ({out.stat().st_size/1024:.0f} KB)")
