"""Stage 0 -- pre-register the snapshot draw.

Run this ONCE, before any reference field is fetched. It writes the date list to
data/interim/snapshots.json. Everything downstream reads that file. Redrawing
after seeing results would invalidate the pre-registration.

Draw: 40 dates from the cool season at a fixed synoptic hour, with a guaranteed
minimum separation of 3 days so temporal correlation between snapshots is
negligible and the snapshot cluster-bootstrap is valid.
"""
from __future__ import annotations
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vpinn import config as C


def draw_snapshots() -> list[str]:
    """Uniform draw over configurations satisfying the minimum-gap constraint.

    Offsets are drawn from {0..S} and then shifted by i*g. Because the sorted
    offsets are non-decreasing, consecutive dates differ by at least g days by
    construction -- no rejection loop, no chance of a degenerate draw.
    """
    start = pd.Timestamp(C.SEASON_START)
    end = pd.Timestamp(C.SEASON_END)
    span = int((end - start).days)
    n, g = C.N_SNAPSHOTS, C.MIN_SEPARATION_DAYS
    slack = span - (n - 1) * g
    if slack < 0:
        raise ValueError(f"season too short: {span} days cannot hold {n} dates {g} apart")

    rng = np.random.default_rng(C.SNAPSHOT_SEED)
    offsets = np.sort(rng.integers(0, slack + 1, size=n))
    days = offsets + g * np.arange(n)
    stamps = [start + pd.Timedelta(days=int(d)) + pd.Timedelta(hours=C.SYNOPTIC_HOUR)
              for d in days]
    return [s.strftime("%Y-%m-%dT%H:%M:%S") for s in stamps]


def main() -> int:
    out = C.DATA_INTERIM / "snapshots.json"
    if out.exists():
        print(f"already pre-registered: {out}")
        print("refusing to redraw -- delete the file deliberately if you must")
        return 1

    times = draw_snapshots()
    gaps = np.diff(pd.to_datetime(times)).astype("timedelta64[D]").astype(int)
    payload = {
        "purpose": "pre-registered snapshot draw, Stage 0",
        "seed": C.SNAPSHOT_SEED,
        "season": [C.SEASON_START, C.SEASON_END],
        "synoptic_hour_utc": C.SYNOPTIC_HOUR,
        "n_snapshots": C.N_SNAPSHOTS,
        "min_separation_days": C.MIN_SEPARATION_DAYS,
        "realised_min_gap_days": int(gaps.min()),
        "realised_median_gap_days": float(np.median(gaps)),
        "times": times,
    }
    out.write_text(json.dumps(payload, indent=2))
    print(f"pre-registered {len(times)} snapshots -> {out}")
    print(f"  first {times[0]}   last {times[-1]}")
    print(f"  gap: min {gaps.min()} d, median {np.median(gaps):.1f} d, max {gaps.max()} d")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
