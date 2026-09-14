"""Stage 2 phase 1 -- pressure-level fields for the level decision.

Ten snapshots is enough to establish whether the reduced model closes better aloft.
The full 40-snapshot atlas at the chosen level is phase 2, and is only worth
22 minutes of bandwidth once phase 1 says which level to spend it on.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5

LEVELS = [700, 850, 925, 1000]      # 700 and 1000 are only for d/dp at 850 and 925
VARS = ("u_component_of_wind", "v_component_of_wind",
        "geopotential", "vertical_velocity")
N_PHASE1 = 10


def main() -> int:
    times = json.loads((C.DATA_INTERIM / "snapshots.json").read_text())["times"]
    sel = times[:: max(1, len(times) // N_PHASE1)][:N_PHASE1]
    print(f"phase 1: {len(sel)} snapshots, levels {LEVELS} hPa, {len(VARS)} variables")
    print(f"  {len(sel)*len(VARS)} chunk reads at ~11 s each "
          f"-> ~{len(sel)*len(VARS)*11/60:.0f} min")
    d = era5.fetch_plev(sel, VARS, LEVELS, cache_name="era5_plev_phase1.npz")
    print(f"  shapes: {d['u_component_of_wind'].shape}  (time, level, lat, lon)")
    for v in VARS:
        print(f"    {v:24s} min {np.nanmin(d[v]):12.2f}  max {np.nanmax(d[v]):12.2f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
