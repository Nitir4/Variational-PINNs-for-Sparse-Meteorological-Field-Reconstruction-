"""Stage 2 -- bound the tendency term at pressure levels.

The atlas shows 'no advection' closing BETTER than the correct model at 925 and
850 hPa. The natural explanation is that for a propagating synoptic system the
tendency and the advection partly cancel (du/dt ~ -c.grad u), so dropping the
tendency alone -- which the quasi-steady assumption does -- leaves an unbalanced
advection term. Including advection without its partner then makes closure worse.

Testing that costs 12 chunk reads on 3 snapshots, against ~36 GB for the full set.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, geometry as G
from vpinn.scaling import Scales

LEVELS = [700, 850, 925, 1000]
WV = ("u_component_of_wind", "v_component_of_wind")
N = 3


def main() -> int:
    times = json.loads((C.DATA_INTERIM / "snapshots.json").read_text())["times"]
    plev = era5.load_cached("era5_plev_phase1.npz")
    n1 = plev["u_component_of_wind"].shape[0]
    sel = times[:: max(1, len(times) // n1)][:n1][:N]
    tm = pd.to_datetime(sel)
    print(f"tendency probe on {N} snapshots ({N*2*len(WV)} chunk reads, ~2 min)\n")

    pre = era5.fetch_plev([(t - pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S")
                           for t in tm], WV, LEVELS, cache_name="era5_plev_tm1.npz")
    post = era5.fetch_plev([(t + pd.Timedelta(hours=1)).strftime("%Y-%m-%dT%H:%M:%S")
                            for t in tm], WV, LEVELS, cache_name="era5_plev_tp1.npz")

    atlas = json.loads((C.OUT_TAB / "stage2_closure.json").read_text())["levels"]
    lat, lon = plev["lat"], plev["lon"]
    out = {}

    print(f"{'level':>8}  {'|du/dt|':>9}  {'|u.grad u|':>11}  {'|sum|':>9}  "
          f"{'cancel':>7}   (% of leading term)")
    for L in (925, 850):
        k = [float(x) for x in plev["level"]].index(float(L))
        u = plev[WV[0]][:N, k]; v = plev[WV[1]][:N, k]
        dudt = (post[WV[0]][:, k] - pre[WV[0]][:, k]) / 7200.0
        dvdt = (post[WV[1]][:, k] - pre[WV[1]][:, k]) / 7200.0
        ux, uy = G.spherical_grad(u, lat, lon)
        vx, vy = G.spherical_grad(v, lat, lon)
        au, av = u * ux + v * uy, u * vx + v * vy

        full = {"lat": lat, "lon": lon,
                "ten": np.hypot(dudt, dvdt), "adv": np.hypot(au, av),
                "sum": np.hypot(dudt + au, dvdt + av)}
        t = era5.trim_halo(full)
        lead = atlas[f"{L} hPa"]["leading_value"]
        ten, adv, tot = (float(np.median(t[q])) for q in ("ten", "adv", "sum"))
        cancel = 1.0 - tot / (ten + adv)
        out[f"{L} hPa"] = {"tendency": ten / lead, "advection": adv / lead,
                           "sum": tot / lead, "cancellation_fraction": cancel}
        print(f"{L:>6} hPa  {ten/lead*100:8.1f}%  {adv/lead*100:10.1f}%  "
              f"{tot/lead*100:8.1f}%  {cancel*100:6.1f}%")

    print("\n  'cancel' is how much of |du/dt| + |u.grad u| disappears when the two")
    print("  are added as vectors. A large value means the quasi-steady assumption")
    print("  and the advection term are not independently droppable.")
    (C.OUT_TAB / "stage2_tendency_plev.json").write_text(json.dumps(out, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
