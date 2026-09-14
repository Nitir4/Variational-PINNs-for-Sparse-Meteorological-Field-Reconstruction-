"""Stage 0 diagnostic -- select the synoptic hour on physical evidence.

Gate 0c failed at 12 UTC with a speed ratio of 0.30 against an expected 0.55-0.85.
12 UTC over central Iowa is 06:00 CST -- sunrise, the most stable and most
decoupled moment of the day. In a nocturnal stable boundary layer the 10 m wind
decouples from the flow aloft, so the speed ratio collapses and the cross-isobaric
angle grows. The classical 0.6-0.8 / 20-30 deg figures are well-mixed daytime
values.

The build plan fixes a synoptic hour precisely so that a single constant drag
coefficient is defensible. That reasoning is unchanged -- it just requires an hour
where the boundary layer is actually well mixed. This script measures the diurnal
cycle and lets the data choose, rather than guessing twice.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, geometry as G

HOURS = [0, 3, 6, 9, 12, 15, 18, 21]
N_DATES = 12
MIN_VG = 3.0


def main() -> int:
    dates = pd.to_datetime(json.loads(
        (C.DATA_INTERIM / "snapshots.json").read_text())["times"]).normalize()
    dates = dates[:: max(1, len(dates) // N_DATES)][:N_DATES]
    print(f"diurnal scan: {len(dates)} dates x {len(HOURS)} hours "
          f"(local time = UTC - 6 for central Iowa)\n")

    rows = []
    for h in HOURS:
        times = [(d + pd.Timedelta(hours=h)).strftime("%Y-%m-%dT%H:%M:%S") for d in dates]
        f = era5.fetch_surface(times, cache_name=f"era5_diurnal_{h:02d}z.npz")
        ug, vg = G.geostrophic_wind(f["msl"], f["lat"], f["lon"])
        full = dict(f); full["u_g"] = ug; full["v_g"] = vg
        d = era5.trim_halo(full)

        sp, spg = G.speed(d["u10"], d["v10"]), G.speed(d["u_g"], d["v_g"])
        m = spg > MIN_VG
        ratio = sp[m] / spg[m]
        ang = G.cross_isobaric_angle_deg(d["u10"], d["v10"], d["u_g"], d["v_g"])[m]
        rows.append({
            "utc": h, "local": (h - 6) % 24,
            "ratio_med": float(np.median(ratio)),
            "angle_med": float(np.median(ang)),
            "corr_u": float(np.corrcoef(d["u10"][m], d["u_g"][m])[0, 1]),
            "corr_v": float(np.corrcoef(d["v10"][m], d["v_g"][m])[0, 1]),
            "U_med": float(np.median(sp)),
        })
        r = rows[-1]
        flag = ("  <-- in range" if (C.GATE0_SPEED_RATIO[0] <= r["ratio_med"] <= C.GATE0_SPEED_RATIO[1]
                and C.GATE0_CROSS_ISOBARIC_DEG[0] <= r["angle_med"] <= C.GATE0_CROSS_ISOBARIC_DEG[1]
                and min(r["corr_u"], r["corr_v"]) >= C.GATE0_MIN_CORRELATION) else "")
        print(f"  {h:02d}Z ({r['local']:02d} local)  ratio {r['ratio_med']:.3f}   "
              f"angle {r['angle_med']:+5.1f}deg   corr u {r['corr_u']:.2f} v {r['corr_v']:.2f}   "
              f"|V| {r['U_med']:.2f} m/s{flag}")

    df = pd.DataFrame(rows)
    df.to_csv(C.OUT_TAB / "stage0_diurnal_scan.csv", index=False)

    ok = df[(df.ratio_med.between(*C.GATE0_SPEED_RATIO))
            & (df.angle_med.between(*C.GATE0_CROSS_ISOBARIC_DEG))
            & (df[["corr_u", "corr_v"]].min(axis=1) >= C.GATE0_MIN_CORRELATION)]
    print()
    if len(ok):
        best = ok.loc[(ok.ratio_med - 0.70).abs().idxmin()]
        print(f"  hours satisfying all Gate 0c criteria: {sorted(ok.utc.tolist())}")
        print(f"  recommended: {int(best.utc):02d} UTC "
              f"({int(best.local):02d}:00 local, well-mixed afternoon)")
    else:
        print("  NO hour satisfies all criteria -- the problem is not the hour")
    print(f"  table -> {C.OUT_TAB/'stage0_diurnal_scan.csv'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
