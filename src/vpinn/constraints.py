"""The constraint set for Stage 6.

Nine constraints spanning three families, so that any effect can be attributed:

  no coupling       generic smoothness      -- a prior with no physics in it
  wrong coupling    f flipped, no Coriolis  -- physics structure, wrong content
  right coupling    correct, gamma variants -- the model Stage 2 measured

Reading them as that ladder is what separates "physics helps" from "smoothing
helps". Comparing only correct-vs-smoothness would conflate the two, because the
momentum residual differs from a smoothness penalty in TWO ways at once: it contains
derivatives, and it couples u, v and P. The flipped-f arm supplies the missing rung.
"""
from __future__ import annotations
from . import config as C

E0 = C.E_TILDE_PRIMARY

SET = {
    "correct":        dict(kind="physics", E=E0),
    "gamma = 0":      dict(kind="physics", E=0.0),
    "gamma = 0.5x":   dict(kind="physics", E=0.5 * E0),
    "gamma = 2x":     dict(kind="physics", E=2.0 * E0),
    "gamma = 3x":     dict(kind="physics", E=3.0 * E0),
    "no advection":   dict(kind="physics", E=E0, terms={"advection": False}),
    "no Coriolis":    dict(kind="physics", E=E0, terms={"coriolis": False}),
    "f sign flipped": dict(kind="physics", E=E0, flip=True),
    "smoothness":     dict(kind="smooth"),
}

FAMILY = {
    "smoothness": "no coupling",
    "f sign flipped": "wrong coupling", "no Coriolis": "wrong coupling",
    "correct": "right coupling", "gamma = 0": "right coupling",
    "gamma = 0.5x": "right coupling", "gamma = 2x": "right coupling",
    "gamma = 3x": "right coupling", "no advection": "right coupling",
}
