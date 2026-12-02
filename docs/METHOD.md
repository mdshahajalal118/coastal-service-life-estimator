# Method

All parameter values are in `config/parameters.yaml`. The defaults quoted here are the values in that file; see the warning at its top.

## 1. Governing equation

Chloride content `C(x, t)` at depth `x` and time `t` follows Fick's second law:

```
∂C/∂t = D(t) · ∂²C/∂x²
```

with `C = Cs(t)` at the surface and no flow through the far boundary (300 mm).

## 2. Diffusion coefficient

```
D28   = 10^(−12.06 + 2.40 · w/cm)                      [m²/s, at 28 days and 20 °C]
m     = 0.2 + 0.4 · (FA/50 + SG/70)                    FA ≤ 50 %, SG ≤ 70 %
D(t)  = D28 · (28 days / t)^m                          held constant after 25 years
D(T)  = D(20 °C) · exp[ (U/R) · (1/293.15 − 1/T) ]     U = 35 000 J/mol
```

`FA` and `SG` are fly ash and slag as percentages of the cementitious material.

## 3. Surface chloride

`Cs` rises linearly from zero to a maximum over a build-up period, then stays constant:

| Zone | Maximum (% by mass of concrete) | Build-up (years) |
|---|---|---|
| marine_splash | 0.8 | 0 |
| marine_spray | 1.0 | 10 |
| within_800m | 0.6 | 15 |
| within_1500m | 0.6 | 30 |

## 4. Start of corrosion

Corrosion is taken to start when chloride at the cover depth reaches 0.05 % by mass of concrete. Six years are added as a propagation period to estimate the time to first repair.

## 5. Numerical solution

Explicit finite differences on a 5 mm grid. The time step is 0.4 · Δx² / D_max, which satisfies the stability condition Δt ≤ Δx² / (2D). Chloride at the cover depth is interpolated between grid points, and the crossing time is interpolated within the step.

**Check.** With `m = 0` and an instantaneous surface chloride the equation has the exact solution `C = Cs · [1 − erf(x / (2√(D t)))]`. The numerical crossing time agrees with it within 3 % (see `tests/test_model.py`).

## 6. Uncertainty

Monte Carlo sampling, 2,000 samples by default:

| Quantity | Distribution | Spread (assumed) |
|---|---|---|
| D28 | lognormal | coefficient of variation 0.25 |
| m | normal | standard deviation 0.03 |
| cover | normal | standard deviation 8 mm |
| surface chloride maximum | lognormal | coefficient of variation 0.20 |
| threshold | lognormal | coefficient of variation 0.20 |

The spreads are the author's assumptions. The output is the 10th, 50th and 90th percentiles of the initiation time and the share of samples in which corrosion starts before the design life. Samples that do not reach the threshold within the horizon are counted at the horizon.

## 7. Surrogate

1. Draw 3,000 designs at random across the supported ranges (w/cm 0.30–0.60, slag 0–70 %, fly ash 0–50 %, slag plus fly ash at most 70 %, cover 25–100 mm, temperature 10–30 °C, one of the four zones).
2. Simulate each to a horizon of 300 years. Designs that do not reach the threshold (0.9 %) are set to 300 years.
3. Train `HistGradientBoostingRegressor` on 80 % of the designs to predict log10 of the years; test on the other 20 %.

The surrogate is a fast copy of the simulator and inherits all its limits.
