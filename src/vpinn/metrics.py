"""Evaluation metrics.

Headline is vector wind RMSE, not per-component: separate u and v errors hide
direction bias, which is exactly the error a physics constraint should affect.
Geopotential is scored as an anomaly with the domain mean removed, because the
momentum equations contain only grad(Phi) and cannot determine the level.
"""
from __future__ import annotations
import numpy as np


def vector_rmse(du, dv, mask=None):
    e = du ** 2 + dv ** 2
    if mask is not None:
        e = e[..., mask]
    return float(np.sqrt(np.mean(e)))


def anomaly_rmse(pred, true, mask=None):
    """RMSE after removing each field's own mean over the scored region."""
    p, t = np.asarray(pred), np.asarray(true)
    if mask is not None:
        p, t = p[..., mask], t[..., mask]
    p = p - p.mean(axis=-1, keepdims=True)
    t = t - t.mean(axis=-1, keepdims=True)
    return float(np.sqrt(np.mean((p - t) ** 2)))


def evaluate(pred, true, hull_mask):
    """pred/true are dicts of (n_snap, n_points) arrays for u, v, phi."""
    out = {}
    du, dv = pred["u"] - true["u"], pred["v"] - true["v"]
    for name, m in (("all", None), ("interior", hull_mask), ("exterior", ~hull_mask)):
        if m is not None and m.sum() == 0:
            out[f"wind_{name}"] = np.nan
            out[f"phi_{name}"] = np.nan
            continue
        out[f"wind_{name}"] = vector_rmse(du, dv, m)
        out[f"phi_{name}"] = anomaly_rmse(pred["phi"], true["phi"], m)
    return out


def skill(err, ref):
    """1 - err/ref. Positive means better than the reference."""
    return float(1.0 - err / ref) if ref > 0 else np.nan


# ---------------------------------------------------------------- selection
# Resolvable margin, from the Stage 7 power pilot: 28 snapshots resolve 2.55% at
# 80% power, and the margin scales as 1/sqrt(n).
MDE_28_SNAPSHOTS = 0.0255


def resolvable_margin(n_snapshots, mde28=MDE_28_SNAPSHOTS):
    return float(mde28 * np.sqrt(28.0 / max(n_snapshots, 1)))


def select_lambda(curve, n_val_snapshots, prefer="smallest"):
    """Choose lambda from a validation curve, respecting what the split can resolve.

    Stage 4 selected lambda = 1e-5 over 1e-6 at N=7 on a validation gap of 1.3%,
    when a 12-snapshot split resolves only ~3.9%. That selection was made on noise
    and cost 35% on test. Plain argmin over a curve is not a safe rule when the
    differences are inside the noise floor.

    Rule: among all lambda whose validation error is within the resolvable margin of
    the best, take the SMALLEST. When the data cannot distinguish, do not add the
    intervention -- and here the intervention is a constraint measured to carry a 30%
    model-error floor, so less of it is the conservative reading.

    This is a tie-break with a direction, not a neutral rule, so `argmin` is returned
    alongside and both are reported wherever they differ.
    """
    lams = sorted(curve)
    errs = [curve[l] for l in lams]
    best_i = int(np.argmin(errs))
    margin = resolvable_margin(n_val_snapshots)
    within = [l for l, e in zip(lams, errs) if e <= errs[best_i] * (1.0 + margin)]
    chosen = min(within) if prefer == "smallest" else max(within)
    return {"selected": chosen, "argmin": lams[best_i], "margin": margin,
            "n_within_margin": len(within), "differs": chosen != lams[best_i]}
