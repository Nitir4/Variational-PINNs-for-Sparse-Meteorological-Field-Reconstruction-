"""Stage 0 -- fetch the reference fields and the station inventory."""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C
from vpinn import era5, stations


def main() -> int:
    snap = json.loads((C.DATA_INTERIM / "snapshots.json").read_text())
    times = snap["times"]
    print(f"Stage 0 fetch -- {len(times)} snapshots, "
          f"domain {C.LAT_MIN}-{C.LAT_MAX}N {C.LON_MIN}-{C.LON_MAX}E (+{C.HALO_DEG} halo)")

    print("\nERA5 surface fields:")
    f = era5.fetch_surface(times)
    print(f"  grid {f['u10'].shape}  lat {f['lat'][0]:.2f}..{f['lat'][-1]:.2f} "
          f"lon {f['lon'][0]:.2f}..{f['lon'][-1]:.2f}")
    for k in ("u10", "v10", "msl"):
        v = f[k]
        print(f"  {k:4s} min {np.nanmin(v):10.2f}  max {np.nanmax(v):10.2f}  "
              f"nan {int(np.isnan(v).sum())}")

    print("\nGHCNh station inventory:")
    st = stations.stations_in_domain()
    st.to_csv(C.DATA_INTERIM / "stations_domain.csv", index=False)
    print(f"  {len(st)} US stations in domain -> data/interim/stations_domain.csv")
    es = stations.elevation_summary(st)
    print(f"  elevation: {es['min_m']:.0f}-{es['max_m']:.0f} m, "
          f"spread {es['spread_m']:.0f} m, IQR {es['iqr_spread_m']:.0f} m")
    (C.DATA_INTERIM / "station_elevation_summary.json").write_text(json.dumps(es, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
