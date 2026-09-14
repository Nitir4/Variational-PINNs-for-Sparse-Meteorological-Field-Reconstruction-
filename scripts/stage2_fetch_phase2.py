"""Stage 2 phase 2 -- the remaining snapshots at pressure levels.

Fetches only u, v and geopotential. vertical_velocity is deliberately NOT fetched
for the extra snapshots: the network reconstructs (u, v, Phi) and never omega, so
w du/dp cannot appear in the imposed constraint. It is a diagnostic of what the
model omits, and 10 snapshots already bounded it at 4% of the leading term. That
choice saves 40 chunk reads.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5

LEVELS = [700, 850, 925, 1000]
VARS = ("u_component_of_wind", "v_component_of_wind", "geopotential")


def main() -> int:
    times = json.loads((C.DATA_INTERIM / "snapshots.json").read_text())["times"]
    have = era5.load_cached("era5_plev_phase1.npz")
    have_t = set(np.asarray(have["time"]).tolist())
    missing = [t for t in times
               if np.datetime64(t).astype("datetime64[ns]").astype("int64") not in have_t]
    print(f"phase 2: {len(missing)} of {len(times)} snapshots missing")
    print(f"  {len(missing)*len(VARS)} chunk reads at ~11 s "
          f"-> ~{len(missing)*len(VARS)*11/60:.0f} min\n")

    new = era5.fetch_plev(missing, VARS, LEVELS, cache_name="era5_plev_phase2.npz")

    # merge into one cache, ordered as the pre-registered snapshot list
    order = {t: i for i, t in enumerate(times)}
    def key(ts):
        return order[str(np.asarray(ts).astype("datetime64[ns]"))[:19]]

    merged = {"lat": have["lat"], "lon": have["lon"], "level": have["level"]}
    all_t = np.concatenate([have["time"], new["time"]])
    idx = np.argsort([key(t) for t in all_t])
    merged["time"] = all_t[idx]
    for v in VARS:
        merged[v] = np.concatenate([have[v], new[v]], axis=0)[idx]

    out = C.DATA_RAW / "era5_plev_all.npz"
    np.savez_compressed(out, **merged)
    print(f"\n  merged {merged['u_component_of_wind'].shape[0]} snapshots -> {out}")
    print(f"  shape {merged['u_component_of_wind'].shape} (time, level, lat, lon)")
    assert merged["u_component_of_wind"].shape[0] == len(times)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
