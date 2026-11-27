# Variational PINNs for Sparse Meteorological Field Reconstruction

A controlled reconstruction experiment asking when an approximate momentum-balance
penalty helps interpolate sparse atmospheric fields. The final experiment uses
925 hPa ERA5 wind and geopotential over central Iowa. Each sampled location supplies
both wind components and geopotential, bilinearly interpolated from ERA5 at GHCNh
station coordinates. The gridded ERA5 fields provide the evaluation reference.

## The result

At 27 sites, the nominal momentum penalty reduced geopotential anomaly RMSE by
**2.8%** relative to the matched joint MLP. Smoothness reduced it by **2.9%**, and
ordinary kriging had substantially lower error on the same dates and layouts. For
interior wind, smoothness reduced error by **9.3%** relative to the MLP.

At seven sites, the variant without horizontal advection reduced geopotential
anomaly RMSE by **18.6%** relative to the MLP at a fixed penalty weight
(`lambda = 1e-3`). An exploratory comparison with ordinary kriging found a
**13.1%** reduction in the same setting. Wind-based validation selected a much
smaller penalty for this variant and yielded essentially the same error as the
MLP. The fixed-weight result motivates a targeted test on new dates.

The experiment evaluates interpolation with simulated, co-located measurements of
all three fields. It leaves wind-only recovery, performance on real observations,
and transfer to other regions or seasons open. The main comparison uses 28
snapshots excluded from final penalty-weight selection. The drag coefficient and
scales were estimated on all 40 snapshots, and the power pilot reused the 28
evaluation snapshots.

![Reconstruction error relative to the joint MLP across penalties and site counts](outputs/figures/stage7_money_plot.png)

[Saved results](outputs/tables/stage7_final_summary.csv) ·
[Direct kriging comparison and scope](#classical-baseline-on-the-same-cases)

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

The neural runs require CUDA (`vpinn.nets.device` raises if it is unavailable).
The recorded pipeline took about 3.5 GPU-hours, mostly in Stage 6. The two Stage 7
plotting scripts can regenerate their figures directly from the committed
results without training models.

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
| `outputs/tables/stage2_final.json` | the reduced momentum balance residuals |
| `outputs/tables/stage6_floor.json` | dense-fit wind RMSE at each penalty weight |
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

**In this strong-form wind experiment, the nominal penalty yielded higher
evaluation error than the joint MLP at all three densities.** Validation error
generally rose after the first two weights. At N=7 the selected model scored
0.3706 against the MLP's 0.2750, a **35% increase** in wind RMSE.

**But that N=7 number also exposes a flaw in the selection protocol.** lambda = 1e-5
was chosen over 1e-6 on a validation gap of 1.3%. This is small relative to the
pilot's wind-error estimate, and the selected weight performed poorly on the
evaluation dates. Stage 6 uses a heuristic that favours the smaller weight when
validation errors are close. Its margin comes from one wind pilot and is not a
power calculation for each field, density, and penalty.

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

On this analytic field, the weak loss is about a quarter of the strong loss under
the implemented normalizations. This is consistent with attenuation of the
element-mean residual. The losses have different scales and weight different
residual components, so the ratio alone cannot establish which components explain
the validation error curves.

Production quadrature stays at `n_quad = 3` (144 points), shared with Stage 4 so the
only difference between rungs is the projection. Residual IBP-vs-direct disagreement
there is 1.3e-4 on a smooth field and 7.5e-3 on a deliberately rough untrained
network — both far below the effect sizes being measured.

## Stage 6 results — the falsification controls

Nine constraints grouped by the terms they retain:

| family | constraints | what it isolates |
|---|---|---|
| no coupling | generic smoothness | a prior with no physics in it |
| wrong coupling | f flipped, no Coriolis | reverses or removes the Coriolis term |
| right coupling | correct, gamma variants, no advection | retains the nominal Coriolis term |

The family labels are shorthand used in the saved tables and figures. All
momentum variants retain a geopotential gradient and some wind dependence. The
Coriolis controls test sensitivity to the balance terms. The smoothness penalty
uses separate spatial gradients for each output, while both neural models still
share a trunk across outputs.

### Dense-fit wind diagnostic

Fit the dense reference fields under each constraint at `lambda = 1` and report
dimensionless vector wind RMSE. This diagnostic depends on the loss scaling,
weight, architecture and optimizer. It measures distortion under this setup
and does not estimate an irreducible error or a geopotential error floor.

| constraint | family | wind RMSE (lambda=1) | closure residual |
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

At this weight, the nominal penalty raised wind RMSE from 0.0061 to 0.0619, and
the flipped-Coriolis run had 3.22 times the nominal run's error. Closure residual
and dense-fit wind RMSE had a Spearman rank correlation of 0.881 across the eight
momentum variants, with different rankings for some variants. The dense-fit
result for smoothness describes the strength of that penalty at this numerical
weight. Stage 7 evaluates how useful each penalty was for sparse interpolation.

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

### Pilot sensitivity estimate

Approximate minimum detectable difference for the pilot's vector-wind comparison
at 80% power and alpha = 0.05:

| snapshots | minimum detectable effect |
|---|---|
| 14 | 3.60% of baseline |
| **28 (current test set)** | **2.55%** |
| 56 | 1.80% |

Extrapolating this pilot to a 2% effect gives about 46 snapshots under the same
variance assumptions. The 2.55% estimate applies to the pilot's comparison. It
does not establish power for other densities, geopotential, or differences
between two selected penalty variants.

Realisations are heavily over-provisioned: 9 would suffice for a 1% effect against
realisation noise, against the 20 currently used. **Halving realisations to 10 and
spending the compute on snapshots instead is strictly better** — and halves the
outstanding Stage 6 sweep from ~4.5 to ~2.3 GPU-hours.

### Result of the pilot comparison itself

Mean paired difference (PINN - MLP) = **+0.00013**, CI [-0.00104, +0.00200]. A clean
null at lambda = 1e-6 — as it should be, since that lambda is effectively no physics.
The pilot was measuring variance, not effect, and it did.

## Stage 5 sweep — strong, averaged, and weak penalties

The three rungs share the network trunk, training budget, and collocation points.
They use different penalty functionals. The table reports validation vector
wind RMSE.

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

The best validation errors on the grid were close. At the largest numerical
weight, `lambda = 1e-1`, the weak penalty gave lower validation error than the
strong penalty at each density. At N=108 the errors were 0.0737 and 0.1438,
respectively. A shared numerical weight does not equalize the strength of
different penalty functionals. A scale-matched comparison and an independent
evaluation would test whether the choice of projection improves robustness to
misspecification.

### A metric correction

Plateau width counts the sampled weights within 5% of the best validation error.
The widths were two or three of six for all rungs. The full curves show how
validation error varied over the chosen weight grid.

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

Reported on the **28 snapshots excluded from Stage 6 weight selection**. The
drag coefficient and scales used all 40 snapshots. The Stage 7 pilot used the
28 evaluation dates and informed the final design, so this split is not an
independent replication. The 95% intervals are pointwise, conditional on the
evaluated layouts, and use 10,000 paired bootstrap resamples of snapshots.
The intervals use the observed baseline mean as their denominator.

Skill is scored on four channels: wind over all grid points, wind interior to the
convex hull of the sampled stations, wind exterior to it, and the geopotential
anomaly.

### N = 27 with wind-based weight selection

MLP baselines: wind (interior) 0.0633, geopotential 0.0551.

| constraint | family | dense-fit wind RMSE | wind interior | geopotential |
|---|---|---|---|---|
| smoothness | no coupling | 0.2197 | **+9.29** [+4.51, +15.24] | +2.94 [−1.29, +7.82] |
| gamma = 3x | right | 0.1187 | **+2.22** [+0.56, +4.68] | **+3.47** [+0.88, +6.37] |
| gamma = 2x | right | 0.0794 | **+2.02** [+0.58, +4.47] | **+3.54** [+1.13, +6.24] |
| no Coriolis | wrong | 0.1111 | **+1.42** [+0.39, +2.58] | +2.44 [−0.25, +5.81] |
| correct | right | 0.0619 | +1.24 [−0.82, +4.08] | **+2.83** [+0.35, +5.52] |
| gamma = 0.5x | right | 0.0676 | +0.72 [−1.87, +3.69] | +2.17 [−0.48, +5.03] |
| no advection | right | 0.0659 | +0.18 [−1.50, +1.40] | **+6.14** [+1.85, +12.37] |
| gamma = 0 | right | 0.1236 | +0.07 [−3.30, +3.08] | +1.32 [−1.80, +4.55] |
| f sign flipped | wrong | 0.1995 | −2.10 [−5.42, +0.56] | −0.56 [−4.99, +4.46] |

Bold values have pointwise intervals that exclude zero relative to the MLP.
Smoothness had the largest gain against the MLP for interior wind. For
geopotential, the nominal momentum and smoothness penalties had nearly identical
point estimates. An exploratory direct comparison estimated a 0.12% increase in
error for the nominal penalty relative to smoothness, with a paired interval
from 4.74% lower to 5.52% higher.

![Wind and geopotential interpolation results at 27 sites](outputs/figures/stage7_field_dependence.png)

### N = 7 at a common numerical weight

Wind-based selection gave negligible geopotential gains for most variants at
N=7. The double-drag variant selected `lambda = 1e-3` and gained 12.7% relative
to the MLP. The table reports every variant at that common numerical weight,
which can impose different effective strengths across penalties.

| constraint | family | dense-fit wind RMSE | skill gain | pointwise interval |
|---|---|---|---|---|
| no advection | right coupling | 0.0659 | **+18.6%** [+7.4%, +34.7%] | excludes zero |
| gamma = 2x | right coupling | 0.0794 | **+12.7%** [+6.1%, +20.6%] | excludes zero |
| correct | right coupling | 0.0619 | **+10.2%** [+4.5%, +17.4%] | excludes zero |
| gamma = 0.5x | right coupling | 0.0676 | **+7.1%** [+1.4%, +14.3%] | excludes zero |
| gamma = 3x | right coupling | 0.1187 | +6.9% [−1.7%, +15.8%] | |
| gamma = 0 | right coupling | 0.1236 | +2.4% [−3.5%, +9.3%] | |
| smoothness | no coupling | 0.2197 | −6.4% [−13.0%, +0.8%] | |
| no Coriolis | wrong coupling | 0.1111 | **−25.0%** [−37.9%, −12.1%] | excludes zero |
| f sign flipped | wrong coupling | 0.1995 | **−105.4%** [−149.4%, −66.0%] | excludes zero |

Four of the six variants that retain nominal Coriolis had positive geopotential
gains with pointwise intervals excluding zero. The two Coriolis controls had
higher error. These comparisons are against the MLP and do not isolate
cross-variable information transfer from changes in regularization.

Spearman rank correlations between geopotential gain and the dense-fit wind
diagnostic:

| density | tuned λ | matched λ = 1e-3 |
|---|---|---|
| 108 | +0.27 (p = 0.49) | −0.57 (p = 0.11) |
| 27 | −0.38 (p = 0.31) | **−0.83 (p = 0.005)** |
| 7 | −0.48 (p = 0.19) | **−0.78 (p = 0.013)** |

These are descriptive correlations across nine deliberately chosen penalties
evaluated on shared cases. The nominal p-values in parentheses give context for
the rank statistic. The ordering at a fixed weight is specific to this matrix.

### Classical baseline on the same cases

An exploratory analysis fit ordinary kriging separately to each of the three
fields using the 12 validation snapshots, then evaluated it on the same three
layouts and 28 dates as the saved Stage 6 neural errors. Each entry averages
per-snapshot dimensionless RMSE over those cases. Stage 3's reported numbers use
a different aggregation and more layouts. The original
[kriging code](src/vpinn/baselines.py) was used for this comparison.

| Sites | Target | Ordinary kriging | Neural arm | Neural error |
|---|---|---:|---|---:|
| 27 | geopotential anomaly | 0.02992 | nominal momentum, wind-tuned | 0.05354 |
| 27 | interior wind | 0.05540 | smoothness, wind-tuned | 0.05745 |
| 7 | geopotential anomaly | 0.14206 | no horizontal advection, fixed weight | 0.12346 |

At seven sites the fixed-weight variant's error was 13.1% lower than
kriging's. A paired bootstrap resampling the 28 dates gave a pointwise 95%
interval of 3.5% to 21.2% lower, using 30,000 draws and recomputing the ratio
of means in each draw. This checks one exploratory setting against a univariate
statistical baseline. A new region or season and a multivariate statistical
baseline would test how well that result transfers.

[Moreno Soto et al. (2024)](https://ore.eu/article/view/622) also used PINNs to
reconstruct wind and pressure, with evaluation at withheld weather stations.
[Lorenc (1981)](https://doi.org/10.1175/1520-0493%281981%29109%3C0701%3AAGTDMS%3E2.0.CO%3B2)
describes multivariate statistical interpolation of wind and geopotential
height. The present experiment uses simulated observations to compare penalty
variants under matched neural architectures.

### The confound, disclosed

Two individually-correct design choices collide, and the collision makes the
interior/exterior split uninterpretable:

* the constraint is imposed only on interior elements — the outer ring is masked, so
  a weak form cannot win by quietly declining to impose physics where the model is
  worst. On a 6×6 grid this leaves physics on **44% of the domain**;
* skill is split on the convex hull of the sampled stations to distinguish
  interpolation from extrapolation. Kriging predictions can approach an estimated
  mean at large distances, depending on the covariance and layout.

Measured overlap (`scripts/stage7_confound.py`):

| N | interior | exterior | of the exterior, has physics imposed |
|---|---|---|---|
| 108 | 70% | 30% | **0%** |
| 27 | 56% | 44% | **7%** |
| 7 | 22% | 78% | 32% |

The exterior is, by construction, largely the region the constraint was excluded
from, so it cannot answer where physics helps. The `wind_exterior` channel is
reported in full. The enclosure and the penalty mask would need to vary
independently to compare where the penalty helps. A finer element grid would
reduce the width of the masked strip.

### What was measured and what it cost

| | |
|---|---|
| domain | central Iowa, 40–43 N, 95.5–91 W, 375 × 334 km |
| level | 925 hPa (chosen by the Stage 2 atlas, not assumed) |
| snapshots | 40 pre-registered cool-season, 21 UTC; 12 validation / 28 test |
| observations | simulated ERA5 wind and geopotential at GHCNh coordinates, density ladder 108 / 27 / 7 |
| constraints | 9, in 3 families, on a measured validity axis |
| runs | 111 (Stage 6) + pilot + floor |
| compute | ~3.5 GPU-hours total |
| pilot sensitivity | ~2.5% of baseline at 28 snapshots and 80% power for the pilot's wind comparison |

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
| 6 | **Plateau width used to compare sensitivity to λ.** Both forms reported 2–3 of 6 | The full curves showed differences at higher weights | The curves describe numerical-weight sensitivity. Equal nominal weights can apply unequal regularization. |
| 7 | **Small validation gap at N=7.** Stage 4 chose λ=1e-5 over 1e-6 on a 1.3% gap | The selected run had 35% higher evaluation wind error than the MLP | Stage 6 added a heuristic in `metrics.select_lambda` that favours smaller weights when validation errors are close. |
| 8 | **First Stage 6 sweep retained only full-grid wind error** | Found when writing up | The revised sweep records wind by region and geopotential anomaly over the full grid. |
| 9 | **Reported gains averaged over all 40 snapshots**, including the 12 that selected λ | Found while updating this file | Shift is under one point on every arm and flips no conclusion at N=27, but the split was pre-registered and is now respected |

Two of the frozen methodology's own pre-registered rules were overturned by its data,
and both are documented where they occur: the `df/f` rule fired for a beta-plane when
exact Coriolis is free (Stage 1), and "prefer ~20 realisations × 3 seeds" was
backwards — snapshots carry 88.5% of the variance (Stage 7 pilot).
