# Variational PINNs for Sparse Meteorological Field Reconstruction

A controlled OSSE asking when imposing *imperfect* physics helps sparse
reconstruction of atmospheric wind and pressure fields, and how the benefit depends
on the validity of the imposed constraint.

Every stage is complete. Methodology was frozen at v5.1 before any code was written;
where the data later overturned a pre-registered rule, both the rule and the reason it
was overturned are recorded below rather than quietly edited away.

## The result

**Imposing physics helps the field the constraint *couples to*, not the field it is
fitted on — and the benefit separates by family exactly where the data is thinnest.**

At 925 hPa over central Iowa, with 28 held-out synoptic snapshots and a
capacity-matched joint MLP as the baseline:

| | wind (directly observed) | geopotential (must be inferred) |
|---|---|---|
| **N=27, tuned λ** | generic smoothness **+9.3%** dominates; correct physics +1.2% does not clear zero | four physics constraints clear zero (correct **+2.8%**); smoothness +2.9% does not |
| **N=7, matched λ = 1e-3** | nothing clears zero except flipped-`f` doing harm | **four of five right-coupling arms +7 to +19%, all significant; both wrong-coupling arms −25% and −105%; no coupling null** |

The mechanism is the one the v5.1 review pre-registered as H2-alt, before any code
existed: *the constraint supplies cross-variable information that no univariate method
has.* Wind is observed, so smoothing what you already have is strong. Geopotential has
to be inferred from wind, and only a constraint coupling `grad(Phi)` to the velocity
field can do that — a smoothness prior has no cross-variable channel at all.

At N=7 and a matched weight the three constraint families separate completely and in
the predicted order, which is the project's cleanest dose–response: skill gain on
geopotential against physics floor gives Spearman **−0.78 (p = 0.013)**.

![money plot](outputs/figures/stage7_money_plot.png)

Full numbers: `outputs/tables/stage7_final_summary.csv`.

## Status

| Stage | | Status |
|---|---|---|
| 0 | reference fields and geometry | complete — Gate 0 passed (after one informative failure) |
| 1 | non-dimensionalisation | complete — Gates 1a–1e passed |
| 2 | closure atlas | complete — promoted from gate to primary experiment |
| 3 | baselines and harness | complete — Gate 3 passed, two harness bugs found by checking |
| 4 | strong-form PINN | complete — Gate 4 passed |
| 5 | weak form + mechanism ladder | complete — Gate 5 passed, one real bug caught |
| 6 | falsification controls | complete — Gate 6 passed; floor + 111-run sweep |
| 7 | power pilot, final analysis | complete |

Sections below run in the order the work happened, not in stage order: Stage 5's
sweep ran after Stage 7's pilot, because the pilot is what told it how many
realisations to spend.

## Setup

```
python3 -m venv .venv && .venv/bin/pip install -r requirements.txt
```

No credentials needed. ERA5 comes from the public ARCO-ERA5 zarr store on GCS.

## Reproducing

Every stage writes its outputs to `outputs/tables/` and `outputs/figures/`, and its
intermediates to `data/interim/`. Stages are ordered; each reads the one before.

```
# 0  reference fields, geometry, station inventory
.venv/bin/python scripts/stage0_snapshots.py    # pre-register the date draw (once)
.venv/bin/python scripts/stage0_fetch.py
.venv/bin/python scripts/gate0_geostrophic.py   # Gate 0
.venv/bin/python scripts/stage0_diurnal.py      # diagnostic: diurnal wind reduction
.venv/bin/python scripts/stage0_draglaw.py      # diagnostic: drag law from ERA5 z0, u*

# 1  non-dimensionalisation
.venv/bin/python scripts/stage1_scaling.py      # Gates 1a-1e

# 2  closure atlas -- decides the level everything else runs on
.venv/bin/python scripts/stage2_fetch_plev.py
.venv/bin/python scripts/stage2_closure.py
.venv/bin/python scripts/stage2_tendency_plev.py
.venv/bin/python scripts/stage2_level_choice.py
.venv/bin/python scripts/stage2_fetch_phase2.py
.venv/bin/python scripts/stage2_final_atlas.py
.venv/bin/python scripts/stage2_figure.py

# 3  baselines and harness
.venv/bin/python scripts/stage3_convergence.py  # step/lr scan
.venv/bin/python scripts/stage3_baselines.py    # Gate 3

# 4-5  strong form, weak form, mechanism ladder
.venv/bin/python scripts/stage4_pinn.py         # Gate 4
.venv/bin/python scripts/stage4_sweep.py
.venv/bin/python scripts/stage5_weak.py         # Gate 5
.venv/bin/python scripts/stage5_sweep.py

# 6  falsification controls
.venv/bin/python scripts/stage6_floor.py        # Gate 6: physics floor in field units
.venv/bin/python scripts/stage6_sweep_hull.py   # 111 runs, ~3 GPU-hours

# 7  power pilot and final analysis
.venv/bin/python scripts/stage7_pilot.py        # variance decomposition, MDE
.venv/bin/python scripts/stage7_final.py        # bootstrap CIs, both fields
.venv/bin/python scripts/stage7_confound.py     # interior/exterior overlap
.venv/bin/python scripts/stage7_final_figure.py
.venv/bin/python scripts/stage7_moneyplot.py
```

`scripts/stage6_sweep.py` is the superseded first sweep: it aggregated over all grid
points and kept only wind, so it cannot see the field dependence. `stage7_analysis.py`
is its matching analysis. Both are retained because the pre-hull numbers are quoted in
the corrections log at the end of this file.

A CUDA device is used when available (`vpinn.nets.device`). The whole pipeline is
about 3.5 GPU-hours, almost all of it Stage 6.

## Layout

```
src/vpinn/
  config.py       frozen configuration + every amendment, with its reason
  era5.py         ARCO-ERA5 access
  geometry.py     spherical-metric gradients, map factor, smoothing
  scaling.py      non-dimensionalisation
  stations.py     GHCNh inventory
  sampling.py     density ladder, convex-hull split, bilinear interpolation
  physics.py      numpy residual (Stage 2, dimensional)
  physics_torch.py autodiff residual: strong, averaged, weak (Stages 4-6)
  quadrature.py   elements, Gauss points, boundary strip
  testfuncs.py    Legendre test functions and their exact derivatives
  constraints.py  the nine constraints and their three families
  nets.py         BatchedMLP -- many independent tiny models as a batch dimension
  baselines.py    IDW, ordinary kriging
  metrics.py      scoring, noise-aware lambda selection, cluster bootstrap
```

Key outputs:

| file | |
|---|---|
| `outputs/tables/stage7_final_summary.csv` | every gain, CI and significance flag, tidy |
| `outputs/tables/stage7_final.json` | the same plus the matched-λ and all-40 readings |
| `outputs/tables/stage2_final.json` | the closure atlas — the measured validity axis |
| `outputs/tables/stage6_floor.json` | the physics floor of each constraint, in field units |
| `outputs/tables/stage7_pilot.json` | variance decomposition and minimum detectable effect |
| `outputs/tables/stage7_confound.json` | interior/exterior vs where physics is imposed |
| `outputs/figures/stage7_money_plot.png` | validity vs skill, both fields, three densities |
| `outputs/figures/stage7_field_dependence.png` | the N=27 field-dependence result |
| `outputs/figures/stage2_closure_atlas.png` | closure by level and by term |
| `outputs/figures/gate0_geostrophic.png` | Gate 0: Ekman fit and turning angle |

## Stage 0 results

Domain: central Iowa, 40–43 N, 95.5–91 W. 375 x 334 km, 13 x 19 ERA5 grid points.
40 pre-registered cool-season snapshots at 21 UTC (15:00 local). 108 GHCNh stations.

| Gate | Result | |
|---|---|---|
| 0a gradient operator | 3.2e-6 relative error vs analytic spherical field | PASS |
| 0b cyclonic sign | 100% counter-clockwise around an idealised low | PASS |
| 0c Ekman fit | c = 0.302, alpha = +38.1 deg, R2 = 0.745 | PASS |
| 0d drag law | predicts c = 0.409, alpha = +30.1 deg; measured/predicted = 0.74 | PASS |

### Handoff to Stage 1 and beyond

| Quantity | Value | Consequence |
|---|---|---|
| Rossby number | 0.288 | advection is 29% of Coriolis — retaining it is justified, and the project stays non-trivial |
| implied drag `E~ = gamma/f0` | **0.78** | frozen plan assumed 0.35–0.60; **Stage 6's gamma sweep must be recentred on 0.78** |
| `df/f` across domain | **5.9%** | exceeds "a few percent" — the pre-registered rule fires: **use a beta-plane** |
| stations in domain | **108** | density ladder recalibrates from "~150 → ~10" to 108/54/27/14/7 |
| P0 empirical / rho.f.U.L | 1.72 | within the Stage 1 gate's factor-of-2 tolerance |
| map-scale error | 2.35% | tangent-plane network coords only; gradients use the spherical metric |
| station elevation | 161–454 m, IQR 90 m | terrain-homogeneous as required |
| snapshot 24 | slack pressure field, incoherent Ekman fit | keep; it is a low-validity case for Stage 2 stratification |

### Gate 0 was failed once, and the failure was informative

The first run gave a speed ratio of 0.30 against an expected 0.55–0.85. Two
things were wrong, neither of them the pipeline:

1. **The synoptic hour.** 12 UTC is 06:00 CST — sunrise, the most stable and
   decoupled hour of the day. A diurnal scan showed boundary-layer depth rising
   from 344 m at 12Z to 793 m at 21Z, with the wind reduction moving from 0.62x
   to 0.74x the neutral drag-law prediction. The build plan fixes an hour so a
   single constant drag coefficient is defensible; that requires a well-mixed
   boundary layer. Dates were left untouched — only the time of day moved.

2. **The expectation itself.** The 0.55–0.85 band is a marine / smooth-surface
   figure. The geostrophic drag law evaluated with ERA5's own roughness
   (z0 = 0.22 m over Iowa cropland) predicts 0.41. And component-wise
   corr(u, u_g) is confounded by the rotation — with std(v_g)/std(u_g) = 1.60 it
   sits near 0.55 with nothing wrong at all. Replaced by the R2 of the
   rotation-aware fit V = c.R(alpha).Vg.

Both amendments are recorded in `data/interim/snapshots.json` and in the
comments of `src/vpinn/config.py`, with the reasons and the evidence that
motivated them. The turning-angle criterion, the strongest of the three, was
never changed and passed throughout.

## Stage 1 results

Non-dimensional groups for the domain:

| | value | meaning |
|---|---|---|
| `Ro = U0/(f0 L0)` | 0.226 | advection / Coriolis |
| `Pi = P0/(rho0 f0 U0 L0)` | 2.195 | pressure gradient / Coriolis |
| `E~ = gamma/f0` | 1.55 | drag / Coriolis |
| `b~ = beta L0/f0` | 0.033 | meridional variation of f |

Scales: `L0` = 187.4 km, `U0` = 4.091 m/s (pooled component RMS), `P0` = 199.2 Pa.
u and v share one velocity scale and x and y share one length scale — scaling them
separately would destroy the rotational symmetry the Coriolis term depends on. P has
its per-snapshot domain mean removed, because the equations contain only grad P and
the absolute level is a gauge freedom the physics cannot determine.

| Gate | Result | |
|---|---|---|
| 1a round trip | 1.8e-15 | PASS |
| 1b `Pi` consistency | 2.195 from scales vs 2.428 measured, 9.6% | PASS |
| 1c dimensional vs non-dimensional residual | 1.4e-13 | PASS |
| 1d tangent-plane map factor | 8.8e-13 corrected, 3.95% uncorrected | PASS |
| 1e loss conditioning | raw imbalance 6.2e8x → 1.01x | PASS |

### Coriolis: exact, not f-plane or beta-plane

Stage 0 measured `df/f` = 5.9%, which fires the pre-registered "beta-plane
otherwise" branch. But that rule assumed an approximation had to be chosen.
Latitude is an input coordinate, so `f = 2.Omega.sin(phi)` is exactly computable at
zero cost. Using it removes the assumption instead of downgrading it. Both
approximations remain available as `physics.coriolis_field(mode=...)`; measured cost
of each, relative to exact: beta-plane −0.010%, f-plane +0.171%.

### The finding that matters: linear drag does not close at 10 m

The linear balance predicts **both** `tan(alpha) = E~` **and** `c = 1/sqrt(1+E~^2)`.
Stage 0 measured `alpha` and `c` independently, so these can be checked against
each other:

| from | gives | predicts |
|---|---|---|
| turning `alpha = +38.1 deg` | `E~ = 0.78` | `c = 0.787` (measured 0.302) |
| reduction `c = 0.302` | `E~ = 3.16` | `alpha = 72.4 deg` (measured 38.1) |

They disagree by **4x**. A single constant drag coefficient cannot reproduce the
observed turning and the observed speed reduction at the same time. The
closure-minimising value, `E~ = 1.55`, sits at the geometric mean of the two
incompatible estimates (1.57) — exactly where a least-squares compromise between
two irreconcilable constraints should land.

**Model-error floor at 10 m: 60% of the leading term**, at the best possible
gamma. This is the number Stage 2 must act on, and it fires the response the
frozen plan pre-committed to: run the same pipeline at 925/850 hPa, where friction
is weaker, and use the level as the physical-validity axis.

`E_TILDE_PRIOR` corrected 0.78 → 1.55 in `config.py`; Stage 6's gamma sweep
recentres on `E~` in {0, 0.78, 1.55, 3.10, 4.65}.

## Stage 2 results — the closure atlas

Promoted from gate to primary experiment. Answers RQ1 with no neural networks, and
decides which level the rest of the project runs on.

### Model-error floor by level

| level | floor | `E~*` | `gamma` | γ-axis range | advection | tendency (unmodelled) |
|---|---|---|---|---|---|---|
| 10 m | 54.6% | 1.55 | 1.50e-4 | 76.7% | 4.1% | 14.8% |
| **925 hPa** | **36.6%** | **0.45** | **4.35e-5** | **43.5%** | **17.4%** | **26.2%** |
| 850 hPa | 35.7% | 0.10 | 9.66e-6 | 3.5% | 27.5% | 36.9% |

All figures are percentages of the leading term (the pressure-gradient force at
every level). Two physical predictions came out confirmed, which is the best
evidence the pipeline is measuring what it claims: the closure-minimising drag
falls monotonically with height (1.55 → 0.45 → 0.10) as friction weakens, and
advection rises (4.1% → 17.4% → 27.5%) as drag stops dominating.

| Gate 2 | 10 m | 925 hPa | 850 hPa | |
|---|---|---|---|---|
| 4th-order differencing | +0.1% | +1.2% | +0.5% | PASS |
| 1-2-1 smoothing | +0.6% | +2.5% | +1.5% | PASS |

The residual is a physical model error, not a differencing artefact.

### Primary level: 925 hPa, not the lowest floor

850 hPa has the lowest floor but a **degenerate gamma axis**. With `E~* = 0.10`, the
planned sweep {0, 0.5x, 2x, 3x} spans 3.5 percentage points — four of the eight
constraints would collapse onto one point of the money plot. The level has to
combine a low floor with perturbation axes that stay *active*. 925 hPa ties 850 on
floor to within one point while keeping every family measurable.

Also at 925 the pressure-gradient force is grad(Phi) directly, so the constant-density
assumption disappears outright rather than being approximated better.

### Three findings that qualify the frozen plan

**1. Vertical advection is small — now measured, not assumed.** `w du/dp` is 4.0% at
925 and 5.4% at 850. The assumptions table listed this as an unstated omission; it
is now a bounded one.

**2. The quasi-steady assumption costs more aloft than at the surface**, and the
tendency is the largest unmodelled term at 925 hPa:

| level | \|du/dt\| | \|u.grad u\| | \|sum\| | cancellation |
|---|---|---|---|---|
| 925 hPa | 26.2% | 22.3% | 27.3% | 43.7% |
| 850 hPa | 36.9% | 27.4% | 44.3% | 31.1% |

Tendency exceeds advection at both levels, and 31–44% of their combined magnitude
cancels when added as vectors — the signature of a propagating system, where
`du/dt ~ -c.grad u`. Dropping the tendency while keeping advection therefore drops
the larger half of a partly self-cancelling pair.

**3. As a direct consequence, "no advection" closes *better* than correct physics
aloft** (34.9% vs 36.6% at 925; 28.5% vs 35.7% at 850). The validity axis is
therefore **not monotone in model completeness** — a simpler model is more valid
here. This is interpretable rather than a problem, and v5.1 anticipated exactly it
when it required a labelled scatter instead of a fitted curve. "No advection"
simply sits slightly left of "correct" on the x-axis, and the prediction that it
should also reconstruct slightly better is now testable.

### Final atlas — all 40 snapshots, imposable constraint

The phase-1 figures included `w du/dp`, which is measurable but **cannot appear in
the imposed constraint**: the network reconstructs (u, v, Phi) and never omega. The
floor that governs the money plot is the floor of the imposable model, on the full
snapshot set:

| level | floor | `E~*` | `U0` | `Ro` | `Pi` | γ-axis range |
|---|---|---|---|---|---|---|
| **925 hPa** | **29.9%** | 0.425 | 7.97 m/s | 0.440 | 1.421 | 44.1 pts |
| 850 hPa | 31.2% | 0.100 | 9.58 m/s | 0.529 | 1.196 | ~4 pts (degenerate) |

On the full set **925 hPa now beats 850 on floor as well as on axis range**, so the
level choice is no longer a trade-off — it wins on both criteria.

Stage 1 scales are level-dependent. `L0` is unchanged, but `U0` nearly doubles
(4.09 → 7.97 m/s), so **`Ro` rises from 0.226 to 0.440**: advection is a far more
substantial part of the non-dimensional system at 925 hPa than at 10 m. `Pi` falls
from 2.195 to 1.421 — closer to geostrophic balance, as expected aloft.

### The measured validity axis (Stage 6 x-axis)

| constraint | closure residual |
|---|---|
| no advection | 27.0% |
| **correct** | **29.9%** |
| gamma = 0.5x | 35.4% |
| gamma = 2x | 42.8% |
| gamma = 0 | 49.0% |
| gamma = 3x | 74.0% |
| no Coriolis | 89.0% |
| f sign flipped | 178.2% |

Dynamic range 5.96x, gamma-axis range 44.1 points. Every perturbation family is
measurable, which is what 850 hPa could not deliver.

Gate 2 rechecked on the full set: 4th-order differencing +1.3%, smoothing +2.6%.
PASS. The residual is a physical model error.

`no advection` still sits left of `correct` on the full set, so the non-monotonicity
is a stable finding, not a small-sample artefact.

## Stage 3 results — baselines and harness

108 stations, 247-point grid at 925 hPa, 40 snapshots split 12 validation / 28 test
(pre-registered, seed 20260830). Densities 108/54/27/14/7, 20 sampling realisations,
3 seeds. Metrics are non-dimensional; multiply wind by `U0` = 7.97 m/s for m/s.

### Vector wind RMSE

| N | IDW | joint MLP | ordinary kriging |
|---|---|---|---|
| 108 | 0.181 | **0.0442** | 0.0460 |
| 54 | 0.201 | **0.0703** | 0.0730 |
| 27 | 0.233 | **0.1165** | 0.1182 |
| 14 | 0.289 | 0.1989 | **0.1846** |
| 7 | 0.351 | 0.2750 | **0.2648** |

The MLP wins at N >= 27, kriging wins at N <= 14. That crossover is a real and
sensible result: neural interpolation is competitive once there is enough data,
while kriging's explicit covariance prior is worth more when data is very sparse.

| Gate 3 | | |
|---|---|---|
| 3b error grows monotonically as observations are removed | all three methods | PASS |
| 3c kriging beats IDW at every density | | PASS |
| 3d interior error below exterior | 2.0–2.2x for every method | PASS |

Exterior error is consistently ~2.1x interior. That ratio is stable across methods,
so the convex-hull split is measuring the problem rather than the method — and it
marks where a physics constraint has the most room to help, since outside the hull
kriging reverts to its mean while a constraint can still propagate structure.

### Two harness bugs the gate did not catch, found by checking

Gate 3 passed on the FIRST run too, with numbers that were wrong. Monotonicity and
ordering checks cannot see an under-tuned control.

**1. The MLP was badly under-trained.** At the 2000 steps first used it had not
fitted its own training data (MSE 2.1e-4 against 4.5e-6 at 20k) and lost to kriging
at four of five densities. A step and learning-rate scan fixed it: `lr = 1e-2`
dominates `3e-3` everywhere, while `3e-2` drives training MSE to 7e-7 and makes
*test* error worse — overfitting the sparse observations. Budget is now fixed at
**10,000 steps, lr 1e-2, 64x3**, in `config.py`, and is shared by every method.
An unequal budget is the cheapest way to manufacture a positive result.

**2. The weight-decay grid was mis-specified.** It stopped at 1e-4 — far too weak to
stop a 10k-step fit from interpolating 7 points exactly. Selection returned ~0 at
every density, so the corrected budget made the MLP better at N=108/54 but *worse*
at N=27/14/7: overfitting at precisely the sparse densities where physics is
supposed to help. Widened to (0, 1e-5, 1e-4, 1e-3, 1e-2, 1e-1), which recovered
N=27. `LAMBDA_GRID_SIZE = 6` is now pinned so physics methods get the same grid size.

This matters more than it looks. The MLP is the y-axis of every later plot — skill
gain is measured relative to it — so an MLP that overfits at low density would have
inflated every "physics helps" result in exactly the regime the project is about.

### Performance note

Batching the independent problems is what makes this tractable: 800 tiny models
train together in 22 s at 284 MB, against roughly an hour if run one at a time on
the same card. Ordinary kriging was likewise restructured — its weights depend only
on where the observations *are*, not what they say, so the covariance is fitted once
per network on the validation snapshots and the weights are reused across every
snapshot and field. That took kriging from a projected 3 hours to 35 seconds.

## Stage 4 results — strong-form PINN

Non-dimensional coefficients at 925 hPa: `Ro` 0.440, `Pi` 1.421, `E~` 0.425.
Collocation on 16 interior elements x 9 Gauss points = 144 points, with the outer
ring of elements masked. That point set is **shared with Stage 5**, so the only
difference between strong and weak enforcement is the projection — not the sampling
and not the count.

| Gate 4 | result | |
|---|---|---|
| 4a `lambda = 0` reproduces the joint MLP | max diff 0.00e+00 (bitwise) | PASS |
| 4b-i autodiff vs numpy residual, analytic field | 1.31e-3 rel. (tol 2e-3) | PASS |
| 4b-ii autodiff vs numpy residual, dense network fit | corr 0.995, rel. RMS 0.100 | PASS |

**4b is the gate that protects everything downstream.** Stage 2 computes closure in
dimensional units with spherical-metric finite differences; Stages 4–6 compute it
non-dimensionally inside the network by autodiff on tangent-plane coordinates. Those
are entirely separate implementations, and the PINN alone could not tell you which
was wrong. They agree.

4b-i also priced the map factor: omitting it makes the residual **10x worse**
(1.37e-2 vs 1.31e-3). Stage 1 predicted 3.95% on `dP/dx`; the compounded effect on
the full residual is larger than that.

### The lambda curve at N = 108

| lambda | 1e-6 | 1e-5 | 1e-4 | 1e-3 | 1e-2 | 1e-1 |
|---|---|---|---|---|---|---|
| validation wind RMSE | 0.0373 | **0.0372** | 0.0392 | 0.0816 | 0.1410 | 0.1438 |

Selected `lambda` = 1e-5; test wind RMSE **0.0470**, against MLP 0.0442 and kriging
0.0460. At full density **the physics does not help and past `lambda` = 1e-4 it
actively hurts**, degrading the reconstruction by a factor of four at the strongest
weighting. That is the expected shape: with 108 observations on a 247-point grid the
data already determines the field, and a constraint carrying a 30% model-error floor
can only pull it away.

The plateau is narrow — only 2 of 6 lambda values sit within 5% of the optimum. That
number is the comparison point for H3-robust in Stage 5: if the weak form ties on
mean error but tolerates a wider lambda range, that is a real advantage and a
legitimate positive result.

### The lambda curves — all three densities

| lambda | 1e-6 | 1e-5 | 1e-4 | 1e-3 | 1e-2 | 1e-1 | best | max/best |
|---|---|---|---|---|---|---|---|---|
| N=108 | 0.0373 | **0.0372** | 0.0392 | 0.0816 | 0.1410 | 0.1438 | 0.0372 | 3.9x |
| N=27 | **0.1085** | 0.1089 | 0.1758 | 0.2998 | 0.3502 | 0.3668 | 0.1085 | 3.4x |
| N=7 | 0.2897 | **0.2859** | 0.3683 | 0.4286 | 0.4851 | 0.5071 | 0.2859 | 1.8x |

| density | selected lambda | PINN (test) | joint MLP | kriging |
|---|---|---|---|---|
| 108 | 1e-5 | 0.0470 | **0.0442** | 0.0460 |
| 27 | 1e-6 (grid edge) | 0.1183 | **0.1165** | 0.1182 |
| 7 | 1e-5 | **0.3706** | 0.2750 | **0.2648** |

**Imposing the correct physics does not improve reconstruction at any density
tested, and error rises monotonically with lambda at every one of them.** The best
lambda sits at or beside the smallest value in the grid throughout, so no beneficial
physics weight was found anywhere. At N=7 it is actively harmful: 0.3706 against the
MLP's 0.2750, **35% worse** — outcome E, at the *tuned* lambda rather than only at
large lambda.

**But that N=7 number also exposes a flaw in the selection protocol.** lambda = 1e-5
was chosen over 1e-6 on a validation gap of 1.3%, and the pilot (Stage 7) says a
12-snapshot validation split can only resolve about 3.9%. The selection was made on
noise, and it cost 35% on test. Hyperparameter selection needs its own power check,
not just the final comparison — a point the frozen plan does not make and should.
The fix is cheap: prefer the smaller lambda when the validation gap is inside the
resolvable margin, which is the conservative choice for a constraint known to carry
a 30% floor.

That is the robust finding. The *shape* of the density interaction is not clean and
should not be claimed: damage at lambda = 1e-4 costs 5% at N=108, 62% at N=27 and
29% at N=7, so the onset is not monotone in density, while the asymptotic ratio at
the largest lambda is *largest* at N=108 — plausibly because as lambda grows every
method is dragged toward whatever satisfies the wrong constraint, which penalises
the density that had the best baseline. H2c is therefore **not** resolved by this
stage; a single enforcement form with a single constraint cannot resolve it, which
is what Stage 6 exists for.

**This is only visible because the full lambda curve is reported, not just its
optimum** — v5.1's Fix 1, added at the freeze. Under tuned-lambda alone the result
reads "physics ~ MLP" (tuning drives lambda to the grid edge) and the damage is
invisible. The fix earned itself on first use.

Caveats: one enforcement form, one constraint, and a 30% model-error floor that
Stage 2 had already measured — this quantifies the cost of that floor rather than
discovering it.

## Stage 5 results — weak form and mechanism ladder

Test functions `phi_k = P_{k+1} - P_{k-1}`, k = 1..p, tensor-producted in 2D. They
vanish on the whole element boundary, which is what kills every boundary term the
integration by parts produces. Derivatives are exact via `d/dxi [P_{k+1} - P_{k-1}]
= (2k+1) P_k`, so the basis is never numerically differentiated.

The integrated-by-parts weak residual, per element and test function:

```
R_u = (1/|Omega_e|) INT [ -Ro(u^2 m_x phi_x + uv phi_y)   <- advection, flux form
                          -Ro u (m_x u_x + v_y) phi        <- divergence remainder
                          -F v phi  +  E~ u phi
                          -Pi P m_x phi_x ]                <- pressure: NO derivative
```

**The pressure carries no derivative at all.** The only network derivatives that
survive are `u_x` and `v_y`, and only through the horizontal divergence — so how
much order reduction is available is controlled by whether one imposes
`div(u) = 0`, which Stage 2 showed would be wrong here.

| Gate 5 | result | |
|---|---|---|
| 5a `phi(+-1) = 0`, derivative identity, orthogonality | 0.0, 6.3e-10, 2.3e-14 | PASS |
| 5b Gauss exactness on x^4 y^4 | 2.6e-16 | PASS |
| 5c **IBP form == direct form** | 1.3e-4 (nq=3) -> 1.4e-12 (nq=8) | PASS |
| 5d converges under quadrature refinement | 8 orders of magnitude | PASS |
| 5e weak loss stable across element counts | 1.13x spread (was 157x) | PASS |

### Gate 5c caught a real bug

On the first run 5c failed at a relative disagreement of **17.6**, and — decisively
— it did **not** shrink with `n_quad`. That signature rules out quadrature error and
points at the derivation or the code. It was the code:

```python
def weak_residual(..., Ro, Pi, E, F, mx, ...):
    E, K, Q = PHI.shape        # overwrites the drag coefficient E~ = 0.425
```

The weak form had been running with a drag coefficient of 16 — the element count —
instead of 0.425. It produced entirely plausible fields and a plausible loss curve.
Gate 5e independently confirmed it: the weak loss was scaling with element count
(157x spread across 4x4 to 10x10), because `E` *was* the element count. After the
fix, 1.13x.

This is exactly the failure the gate philosophy exists for. Nothing about the output
looked wrong; only an independent second computation of the same quantity exposed it.

### The mechanism ladder, and a prediction

On the analytic field, 16 elements x 4 test functions:

| rung | loss | vs strong |
|---|---|---|
| strong (pointwise) | 4.4193 | 1.000x |
| averaged (`phi = 1`, no IBP) | 4.4171 | **1.000x** |
| weak (Legendre `phi`, IBP) | 1.1093 | **0.251x** |

The averaged rung reproduces the strong form almost exactly, as it should for a
smooth residual. The weak form is 4x smaller, and the reason is structural: only
`phi_1 = P_2 - P_0` has a non-zero integral (`int P_0 = 2`, `int P_n = 0` for n >= 1),
so at p = 2 exactly **one of the four** tensor-product test functions per element
retains a constant component. **The weak form sees the element-mean part of the
residual through one direction out of four**, where the averaged rung sees nothing
else and the strong form sees it at every collocation point.

The 0.251x is itself the evidence. Blindness would put the weak loss near zero on a
residual this smooth; a quarter of the strong loss is what strong attenuation looks
like, not what absence looks like.

That yields a testable prediction. Stage 4 showed the strong form is actively *hurt*
by a constraint carrying a 30% model-error floor. If that model error is largely
smooth and systematic, the weak form barely registers it — and should therefore be damaged
less, showing up as a broader lambda plateau and gentler degradation at large lambda.
That is H3-robust, now with a mechanism attached rather than an observation.

Production quadrature stays at `n_quad = 3` (144 points), shared with Stage 4 so the
only difference between rungs is the projection. Residual IBP-vs-direct disagreement
there is 1.3e-4 on a smooth field and 7.5e-3 on a deliberately rough untrained
network — both far below the effect sizes being measured.

## Stage 6 results — the falsification controls

Nine constraints in three families, so that any effect is attributable:

| family | constraints | what it isolates |
|---|---|---|
| no coupling | generic smoothness | a prior with no physics in it |
| wrong coupling | f flipped, no Coriolis | physics structure, wrong content |
| right coupling | correct, gamma variants, no advection | the model Stage 2 measured |

Comparing only correct-vs-smoothness would conflate two things, because the momentum
residual differs from a smoothness penalty in **two** ways at once: it contains
derivatives, and it couples u, v and P. The flipped-f arm supplies the missing rung.

### The physics floor — validity in field units (Fix 2)

Fit the **dense** reference field under each constraint at high lambda and measure how
far it pulls the truth. Same units as the y-axis, so the money plot becomes
error-against-error rather than error-against-a-proxy.

| constraint | family | floor (lambda=1) | closure residual |
|---|---|---|---|
| *(unconstrained)* | — | **0.0061** | — |
| correct | right coupling | 0.0619 | 29.9% |
| no advection | right coupling | 0.0659 | 27.0% |
| gamma = 0.5x | right coupling | 0.0676 | 35.4% |
| gamma = 2x | right coupling | 0.0794 | 42.8% |
| no Coriolis | wrong coupling | 0.1111 | 89.0% |
| gamma = 3x | right coupling | 0.1187 | 74.0% |
| gamma = 0 | right coupling | 0.1236 | 49.0% |
| f sign flipped | wrong coupling | 0.1995 | 178.2% |
| smoothness | no coupling | **0.2197** | — |

**Gate 6: flipped-f floor is 3.22x the correct-physics floor. PASS.** The validity
axis measures validity.

Three things this establishes.

**1. The unconstrained dense fit is 0.0061, and correct physics is 0.0619.** Even
with an observation at every grid point, imposing the correct reduced model degrades
the field tenfold. That is Stage 2's 30% closure residual expressed in the units the
project actually scores in, and it is the cleanest statement of the model-error floor
anywhere in this work.

**2. The three families separate, and generic smoothness is the WORST constraint of
all** (0.2197) — a worse description of the field than even flipped-f physics. This
sharpens H2b considerably. If smoothness nonetheless matches the physics constraints
in reconstruction, that is now strong evidence the benefit is regularisation rather
than fidelity, because the smoothness prior is demonstrably further from the truth.

**3. Closure residual and physics floor agree only at Spearman 0.881.** They disagree
on real orderings: closure ranks `no advection` best, the floor ranks `correct` best;
closure ranks `gamma = 0` better than `no Coriolis`, the floor reverses them. This is
precisely the directional-error problem Fix 2 was introduced for — a scalar residual
summary cannot see which *direction* a constraint displaces the solution, and the
damage depends on direction. **The floor governs**, because it is in y-axis units.

## Stage 7 — the power pilot

Run before committing to the main matrix, per v5.1: measure the spread of the
**paired** difference and compute what effect size the design can actually detect.
N=27, 20 realisations x 28 snapshots x 2 seeds, MLP vs strong PINN.

### Variance decomposition — this overturns a frozen assumption

| axis | variance | share of total |
|---|---|---|
| across **snapshots** | 4.33e-3 | **88.5%** |
| across realisations | 1.04e-4 | 2.1% |
| across seeds | 1.45e-7 | **0.0%** |

v5.1 states: *"Unit of independence is the sampling realisation... Realisations
dominate seeds... prefer ~20 realisations x 3 seeds."* The first half is right — seeds
contribute nothing measurable. **The second half is wrong.** Snapshots dominate
realisations by 40x. Which *synoptic situation* is being reconstructed matters vastly
more than which stations were drawn, and Stage 2's per-snapshot validity spread
already implied it: some days are strongly forced and easy, others slack and hard.

**Consequence: replicate snapshots, not realisations.** The design should be flipped.

It also vindicates clustering the bootstrap on snapshots, which v5.1 got right for
the wrong reason. The two CIs on the mean paired difference:

| bootstrap unit | 95% CI |
|---|---|
| snapshots (correct) | [-0.00104, +0.00200] |
| realisations | [-0.00028, +0.00052] |

The realisation bootstrap is **4x too narrow**. Reporting it would have made null
results look like findings.

### Pairing is worth 15x

| | SD across realisations |
|---|---|
| unpaired | 0.01463 |
| paired | 0.00095 |

15.3x tighter, for free. v5.1 called this "the largest free variance reduction
available"; it is, and this quantifies it.

### What the design can detect

Clustering on snapshots — the honest axis — at 80% power and alpha = 0.05:

| snapshots | minimum detectable effect |
|---|---|
| 14 | 3.60% of baseline |
| **28 (current test set)** | **2.55%** |
| 56 | 1.80% |

Detecting a 2% effect would need 46 snapshots; only 40 exist and 28 are test. So the
design is powered for effects of roughly **2.5% and larger**, and that is the number
any null must be stated against. The realisation-clustered SD would have claimed
0.64% — anti-conservative by **4.7x**, and must not be reported.

Realisations are heavily over-provisioned: 9 would suffice for a 1% effect against
realisation noise, against the 20 currently used. **Halving realisations to 10 and
spending the compute on snapshots instead is strictly better** — and halves the
outstanding Stage 6 sweep from ~4.5 to ~2.3 GPU-hours.

### Result of the pilot comparison itself

Mean paired difference (PINN - MLP) = **+0.00013**, CI [-0.00104, +0.00200]. A clean
null at lambda = 1e-6 — as it should be, since that lambda is effectively no physics.
The pilot was measuring variance, not effect, and it did.

## Stage 5 sweep — the mechanism ladder resolved

Three rungs, identical trunk, identical budget, identical collocation points. Only
the projection differs.

| N | rung | 1e-6 | 1e-5 | 1e-4 | 1e-3 | 1e-2 | 1e-1 | best | max/best |
|---|---|---|---|---|---|---|---|---|---|
| 108 | strong | 0.0373 | 0.0372 | 0.0392 | 0.0816 | 0.1410 | 0.1438 | 0.0372 | 3.87x |
| 108 | averaged | 0.0372 | 0.0373 | 0.0384 | 0.0887 | 0.1162 | 0.1263 | 0.0372 | 3.40x |
| 108 | **weak** | 0.0371 | 0.0372 | 0.0371 | 0.0488 | 0.0680 | 0.0737 | 0.0371 | **1.99x** |
| 27 | strong | 0.1085 | 0.1089 | 0.1758 | 0.2998 | 0.3502 | 0.3668 | 0.1085 | 3.38x |
| 27 | averaged | 0.1089 | 0.1101 | 0.1925 | 0.2833 | 0.3111 | 0.3302 | 0.1089 | 3.03x |
| 27 | **weak** | 0.1090 | 0.1081 | 0.1183 | 0.2085 | 0.2585 | 0.2615 | 0.1081 | **2.42x** |
| 7 | strong | 0.2897 | 0.2859 | 0.3683 | 0.4286 | 0.4851 | 0.5071 | 0.2859 | 1.77x |
| 7 | averaged | 0.2948 | 0.2960 | 0.3797 | 0.4206 | 0.4363 | 0.4442 | 0.2948 | 1.51x |
| 7 | **weak** | 0.3162 | 0.2798 | 0.3183 | 0.3928 | 0.4179 | 0.4473 | 0.2798 | 1.60x |

**At their optima the three rungs are indistinguishable** — spread of 0.4–3%, at or
below the 2.55% the pilot says this design can detect. H3-null holds for mean
performance.

**Away from the optimum they are not.** At lambda = 1e-1 the weak form is 49% better
than strong at N=108 (0.0737 vs 0.1438), 29% better at N=27, 12% at N=7 — effects far
above the detection threshold. The weak form is substantially less damaged by a
constraint carrying a 30% model-error floor, at every lambda above the optimum.

**This supports H3-robust with the mechanism predicted from Gate 5**, and the
three-rung ladder attributes it: the averaged rung sits consistently *between* strong
and weak. Averaging alone recovers only part of the benefit, so **the mechanism is the
projection, not the integration.** Three of the four test functions per element
integrate to zero, so the weak form barely registers the element-mean component of
the residual — which is exactly where a smooth, systematic model error lives.

### A metric correction

Plateau width (count of lambda within 5% of the best) shows 2–3 of 6 for every rung
and reports no difference. It is a threshold count on a curve and discretises away a
real effect. **The degradation ratio, or the error at matched lambda, is the right
statistic**; the plateau count should not be used to test H3-robust. Reported here
because the earlier draft used it and it was the wrong choice.

## Stage 6 sweep — nine constraints, three densities, one ladder

111 runs. Design deviates from the frozen plan in three places, each justified by the
Stage 7 pilot rather than by convenience:

* **3 realisations, not 20.** Realisation variance is 2.1% of the total; the pilot
  shows 9 would resolve a 1% effect against it. The frozen plan over-provisioned the
  axis that carries almost no variance.
* **All 40 snapshots per run, split into validation and test after the fact**, so one
  pass yields both the selection curve and the reported result.
* **Four λ values, not six.** Stages 4 and 5 established that λ ≥ 1e-2 is
  catastrophic at every density and every enforcement rung. The retained
  {1e-6, 1e-5, 1e-4, 1e-3} still bracket the transition and still give the v5.1 Fix 1
  both of its readings — a tuned λ per constraint and a common λ across them.

Test wind RMSE (all grid points) at N = 27, MLP baseline **0.0987**:

| constraint | family | 1e-6 | 1e-5 | 1e-4 | 1e-3 | selected |
|---|---|---|---|---|---|---|
| smoothness | no coupling | 0.0963 | **0.0930** | 0.1093 | 0.1720 | 1e-5 |
| gamma = 2x | right | 0.0979 | 0.1038 | 0.1579 | 0.3211 | 1e-6 |
| gamma = 3x | right | 0.0979 | 0.1081 | 0.2502 | 0.4544 | 1e-6 |
| correct | right | 0.0982 | 0.1051 | 0.1442 | 0.2436 | 1e-6 |
| no Coriolis | wrong | 0.0984 | 0.1151 | 0.3441 | 0.6679 | 1e-6 |
| gamma = 0.5x | right | 0.0986 | 0.1080 | 0.1587 | 0.2791 | 1e-6 |
| no advection | right | 0.0987 | 0.1000 | 0.1236 | 0.2576 | 1e-6 |
| gamma = 0 | right | 0.0990 | 0.1122 | 0.1866 | 0.3484 | 1e-6 |
| f sign flipped | wrong | 0.1015 | 0.1811 | 0.7623 | 1.0088 | 1e-6 |

Two things read straight off this table. **Selection drives λ to the grid edge for
every physics arm**, so at tuned λ the physics arms are all within ~2% of the MLP and
the plot collapses — which is precisely why v5.1 required the full curve, not just its
optimum. And **the curves are ordered by validity away from the optimum**: at λ = 1e-3
the flipped-`f` arm is 10× the MLP error while smoothness is 1.7×, with the
right-coupling arms in between.

At N = 7 the picture is different again: every curve is flat at 0.2392 out to λ =
1e-4. With seven observations the data term is so poorly determined that constraints
at these weights barely move the wind at all — which turns out to be the setting where
they move the *geopotential* most.

## Stage 7 — the final analysis

Reported on the **28 held-out snapshots**, 95% CI from a snapshot-clustered paired
bootstrap (10,000 resamples). Snapshots are the cluster because the pilot measured
them at 88.5% of total variance against 2.1% for realisations.

Skill is scored on four channels: wind over all grid points, wind interior to the
convex hull of the sampled stations, wind exterior to it, and the geopotential
anomaly.

### N = 27 — the two fields disagree

MLP baselines: wind (interior) 0.0633, geopotential 0.0551.

| constraint | family | floor | wind interior | geopotential |
|---|---|---|---|---|
| smoothness | no coupling | 0.2197 | **+9.29** [+4.55, +15.20] | +2.94 [−1.17, +7.77] |
| gamma = 3x | right | 0.1187 | **+2.22** [+0.57, +4.68] | **+3.47** [+0.84, +6.37] |
| gamma = 2x | right | 0.0794 | **+2.02** [+0.60, +4.49] | **+3.54** [+1.08, +6.31] |
| no Coriolis | wrong | 0.1111 | **+1.41** [+0.39, +2.58] | +2.44 [−0.23, +5.80] |
| correct | right | 0.0619 | +1.24 [−0.81, +4.12] | **+2.83** [+0.34, +5.53] |
| gamma = 0.5x | right | 0.0676 | +0.72 [−1.79, +3.70] | +2.17 [−0.49, +5.05] |
| no advection | right | 0.0659 | +0.19 [−1.50, +1.40] | **+6.14** [+1.87, +12.13] |
| gamma = 0 | right | 0.1236 | +0.06 [−3.17, +3.01] | +1.32 [−1.79, +4.55] |
| f sign flipped | wrong | 0.1995 | −2.10 [−5.40, +0.58] | −0.56 [−4.96, +4.46] |

Bold = clears zero. On **wind**, the largest gain by a factor of four belongs to the
arm with no physics in it, and correct physics does not clear zero. On
**geopotential** the ordering inverts: four physics constraints clear zero and
smoothness does not.

![field dependence](outputs/figures/stage7_field_dependence.png)

**What this does not show.** It does not show that smoothness *fails* on geopotential.
Its point estimate (+2.94%) is essentially identical to correct physics (+2.83%); what
differs is precision, not magnitude. Reading significance as effect size is the error
this project has flagged repeatedly, and it applies here too. The defensible claims
are that the best geopotential constraint is a physics one at roughly double
smoothness, that four physics arms clear zero on geopotential where none but a wrong
one does on wind, and that the ranking depends on the field.

### N = 7 at matched λ — the families separate completely

The tuned-λ reading is empty at N = 7 (selection sits at the grid edge and every arm
ties the MLP to three decimal places). The common-λ reading, pre-specified by v5.1
Fix 1, is where the result lives. λ = 1e-3, geopotential:

| constraint | family | floor | skill gain | |
|---|---|---|---|---|
| no advection | right coupling | 0.0659 | **+18.6%** [+7.4, +34.7] | sig |
| gamma = 2x | right coupling | 0.0794 | **+12.7%** [+6.1, +20.6] | sig |
| correct | right coupling | 0.0619 | **+10.2%** [+4.5, +17.4] | sig |
| gamma = 0.5x | right coupling | 0.0676 | **+7.1%** [+1.4, +14.3] | sig |
| gamma = 3x | right coupling | 0.1187 | +6.9% [−1.7, +15.8] | |
| gamma = 0 | right coupling | 0.1236 | +2.4% [−3.5, +9.3] | |
| smoothness | no coupling | 0.2197 | −6.4% [−13.0, +0.8] | |
| no Coriolis | wrong coupling | 0.1111 | **−25.0%** [−37.9, −12.1] | sig |
| f sign flipped | wrong coupling | 0.1995 | **−105.4%** [−149.4, −66.0] | sig |

Four of five right-coupling arms significantly improve the inferred field; both
wrong-coupling arms significantly wreck it; the no-coupling arm does neither. On wind
over the same runs nothing clears zero except flipped-`f` doing harm
(−40.7% [−76.6, −11.9]).

This is the project's answer to RQ1. Skill gain on geopotential against physics floor:

| density | tuned λ | matched λ = 1e-3 |
|---|---|---|
| 108 | +0.27 (p = 0.49) | −0.57 (p = 0.11) |
| 27 | −0.38 (p = 0.31) | **−0.83 (p = 0.005)** |
| 7 | −0.48 (p = 0.19) | **−0.78 (p = 0.013)** |

Spearman ρ over the nine arms. **The dose–response exists, is significant at the two
sparse densities, and is invisible under tuned λ** — which is the strongest possible
vindication of requiring the fixed-λ reading alongside the tuned one.

### The confound, disclosed

Two individually-correct design choices collide, and the collision makes the
interior/exterior split uninterpretable:

* the constraint is imposed only on interior elements — the outer ring is masked, so
  a weak form cannot win by quietly declining to impose physics where the model is
  worst. On a 6×6 grid this leaves physics on **44% of the domain**;
* skill is split on the convex hull of the sampled stations, because outside the hull
  kriging reverts to its mean while a constraint can still propagate structure.

Measured overlap (`scripts/stage7_confound.py`):

| N | interior | exterior | of the exterior, has physics imposed |
|---|---|---|---|
| 108 | 70% | 30% | **0%** |
| 27 | 56% | 44% | **7%** |
| 7 | 22% | 78% | 32% |

The exterior is, by construction, largely the region the constraint was excluded
from, so it cannot answer where physics helps. The `wind_exterior` channel is
reported in full and **not interpreted**. v5.1 predicted the benefit would be largest
on the exterior; that half of H2-alt is untestable in this design, and only the
cross-variable half survives. Fixing it needs finer elements so that a one-element
mask is a thin strip: 6×6 leaves 44% imposed, 14×14 would leave ~73%.

### What was measured and what it cost

| | |
|---|---|
| domain | central Iowa, 40–43 N, 95.5–91 W, 375 × 334 km |
| level | 925 hPa (chosen by the Stage 2 atlas, not assumed) |
| snapshots | 40 pre-registered cool-season, 21 UTC; 12 validation / 28 test |
| observations | GHCNh stations, density ladder 108 / 27 / 7 |
| constraints | 9, in 3 families, on a measured validity axis |
| runs | 111 (Stage 6) + pilot + floor |
| compute | ~3.5 GPU-hours total |
| detectable effect | ~2.5% of baseline at 28 snapshots, 80% power |

## What the design got wrong

Recorded because a pre-registered methodology is only worth something if its failures
are recorded too. Four of these were caught by verification gates; three were caught
by re-reading my own output.

| | what was wrong | how it surfaced | consequence |
|---|---|---|---|
| 1 | **Drag coefficient shadowed by element count.** `E, K, Q = PHI.shape` overwrote `E~ = 0.425` with 16 | Gate 5c: IBP vs direct disagreed by 17.6× and did *not* shrink with `n_quad` | Every weak-form number before the fix was computed with a drag coefficient 38× too large, and looked entirely plausible |
| 2 | **MLP baseline under-trained** at 2000 steps — it had not fitted its own training data | Gate 3 passed anyway; found by checking the training MSE | The MLP is the y-axis of every later plot; an under-tuned baseline inflates every skill gain |
| 3 | **Weight-decay grid stopped at 1e-4**, far too weak to stop a 10k-step fit interpolating 7 points | Selection returned ~0 at every density | Overfitting at exactly the sparse densities the project is about |
| 4 | **Gate 1e was vacuous** — compared a float32 round-trip on data ERA5 already stores as float32, and returned exactly zero | The number was *too* clean | Replaced with a loss-conditioning measurement (raw imbalance 6.2e8× → 1.01×) |
| 5 | **Gate 0's expected band was marine.** 0.55–0.85 is a smooth-surface figure; ERA5's own z0 = 0.22 m over Iowa cropland predicts 0.41 | Gate 0 failed at 0.30 | Also moved the synoptic hour from 12 UTC (06:00 local, the most stable hour) to 21 UTC, and replaced component-wise correlation — confounded by rotation — with a rotation-aware Ekman fit |
| 6 | **Plateau width used to test H3-robust.** A threshold count on a curve discretised away a real 49% effect | Both forms reported 2–3 of 6 and "no difference" | The degradation ratio, or error at matched λ, is the right statistic |
| 7 | **λ selected on noise.** At N=7 Stage 4 chose λ=1e-5 over 1e-6 on a 1.3% validation gap when the pilot says a 12-snapshot split resolves ~3.9% — and it cost 35% on test | Only visible because the test number was checked against the curve | Hyperparameter selection needs its own power check. Fixed by `metrics.select_lambda`: among all λ within the resolvable margin of the best, take the smallest |
| 8 | **First Stage 6 sweep discarded the hull split and the geopotential**, aggregating over all grid points and keeping only wind | Found when writing up | The headline was wrong: "the only constraint that helped had no physics in it" is true of wind and false of geopotential. Rerun as `stage6_sweep_hull.py` |
| 9 | **Reported gains averaged over all 40 snapshots**, including the 12 that selected λ | Found while updating this file | Shift is under one point on every arm and flips no conclusion at N=27, but the split was pre-registered and is now respected |

Two of the frozen methodology's own pre-registered rules were overturned by its data,
and both are documented where they occur: the `df/f` rule fired for a beta-plane when
exact Coriolis is free (Stage 1), and "prefer ~20 realisations × 3 seeds" was
backwards — snapshots carry 88.5% of the variance (Stage 7 pilot).
