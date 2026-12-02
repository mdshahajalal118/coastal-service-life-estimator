"""Chloride ingress model.

Chlorides from sea water and sea spray move into concrete by diffusion. Corrosion of
the reinforcing steel is taken to start when the chloride content at the depth of
the steel reaches a threshold. The model here is the widely used simplified one:

  * Fick's second law in one dimension;
  * a diffusion coefficient that depends on the water-cementitious ratio, falls
    with age (faster when slag or fly ash is used) and rises with temperature;
  * a chloride content at the surface that builds up over a number of years to a
    maximum set by the exposure zone.

The relations and default numbers follow the published description of the Life-365
service-life model as the author understands it. They are stored in
config/parameters.yaml and must be checked against a cited source before any real use.

Units: depth in mm, time in years, diffusion coefficient in mm2/year internally,
chloride content in % by mass of concrete, temperature in degrees Celsius.
"""
import numpy as np
import yaml

SECONDS_PER_YEAR = 365.25 * 24 * 3600
M2_TO_MM2 = 1.0e6
GAS_CONSTANT = 8.314  # J/(mol K)


def load_parameters(path):
    with open(path, encoding="utf-8") as fh:
        return yaml.safe_load(fh)


def d28_m2_per_s(w_cm, params):
    """Diffusion coefficient at 28 days and the reference temperature, in m2/s."""
    return 10.0 ** (params["d28_intercept"] + params["d28_slope"] * np.asarray(w_cm, dtype=float))


def decay_index(slag_pct, fly_ash_pct, params):
    """Exponent m that describes how fast diffusion slows with age.

    Slag and fly ash increase m. Their contributions are capped at the percentages
    beyond which the relation is not supported.
    """
    sg = np.minimum(np.asarray(slag_pct, dtype=float), params["slag_cap_pct"])
    fa = np.minimum(np.asarray(fly_ash_pct, dtype=float), params["fly_ash_cap_pct"])
    return params["m_base"] + params["m_scm_gain"] * (fa / params["fly_ash_cap_pct"] + sg / params["slag_cap_pct"])


def temperature_factor(temp_c, params):
    """Multiplier on the diffusion coefficient for a temperature other than the reference."""
    t = np.asarray(temp_c, dtype=float) + 273.15
    t_ref = params["reference_temp_c"] + 273.15
    return np.exp(params["activation_energy_j_per_mol"] / GAS_CONSTANT * (1.0 / t_ref - 1.0 / t))


def diffusion_mm2_per_year(age_years, d28, m, temp_factor, params):
    """Diffusion coefficient at a given age. It stops falling after the hold age."""
    t_ref = params["reference_age_days"] / 365.25
    age = np.clip(age_years, t_ref, params["decay_hold_years"])
    return d28 * (t_ref / age) ** m * temp_factor * M2_TO_MM2 * SECONDS_PER_YEAR


def surface_chloride(age_years, cs_max, buildup_years):
    """Chloride content at the surface: rises linearly to its maximum, then stays there."""
    buildup = np.asarray(buildup_years, dtype=float)
    frac = np.where(buildup > 0, np.minimum(age_years / np.maximum(buildup, 1e-12), 1.0), 1.0)
    return np.asarray(cs_max, dtype=float) * frac


def time_to_initiation(w_cm, slag_pct, fly_ash_pct, cover_mm, temp_c, cs_max, buildup_years,
                       threshold, params, horizon_years=150.0, d28_factor=1.0, m_shift=0.0,
                       dx_mm=5.0, depth_mm=300.0):
    """Years until chloride at the cover depth reaches the threshold.

    Every argument may be a number or an array; arrays are solved together, one
    case per element. Returns an array of years; cases that do not reach the
    threshold within the horizon return numpy.inf.

    The diffusion equation is solved with an explicit finite-difference scheme. The
    time step is chosen from the largest diffusion coefficient so that the scheme is
    stable (dt <= dx^2 / (2 D)).
    """
    args = np.broadcast_arrays(*(np.atleast_1d(np.asarray(a, dtype=float)) for a in
                                 (w_cm, slag_pct, fly_ash_pct, cover_mm, temp_c, cs_max, buildup_years,
                                  threshold, d28_factor, m_shift)))
    w_cm, slag, fa, cover, temp, cs_max, buildup, thr, dfac, mshift = args
    n = len(w_cm)

    d28 = d28_m2_per_s(w_cm, params) * dfac
    m = np.clip(decay_index(slag, fa, params) + mshift, 0.0, None)
    tfac = temperature_factor(temp, params)

    x = np.arange(0.0, depth_mm + dx_mm, dx_mm)
    conc = np.zeros((n, len(x)))
    t_ref = params["reference_age_days"] / 365.25
    d_max = diffusion_mm2_per_year(t_ref, d28, m, tfac, params).max()
    dt = 0.4 * dx_mm ** 2 / d_max
    steps = int(np.ceil(horizon_years / dt))
    dt = horizon_years / steps

    result = np.full(n, np.inf)
    prev = np.zeros(n)
    rows = np.arange(n)
    # position of the cover depth on the grid, for linear interpolation
    idx = np.clip((cover // dx_mm).astype(int), 0, len(x) - 2)
    wgt = (cover - x[idx]) / dx_mm

    for k in range(1, steps + 1):
        t = k * dt
        d = diffusion_mm2_per_year(t - dt / 2, d28, m, tfac, params)
        lam = (d * dt / dx_mm ** 2)[:, None]
        conc[:, 1:-1] += lam * (conc[:, 2:] - 2 * conc[:, 1:-1] + conc[:, :-2])
        conc[:, 0] = surface_chloride(t, cs_max, buildup)
        conc[:, -1] = conc[:, -2]          # no flow through the far boundary
        at_cover = conc[rows, idx] * (1 - wgt) + conc[rows, idx + 1] * wgt
        newly = (at_cover >= thr) & np.isinf(result)
        if newly.any():
            # interpolate within the step for the crossing time
            frac = (thr[newly] - prev[newly]) / np.maximum(at_cover[newly] - prev[newly], 1e-12)
            result[newly] = t - dt + frac * dt
        prev = at_cover
        if not np.isinf(result).any():
            break
    return result
