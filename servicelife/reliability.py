"""Monte Carlo analysis: how uncertain is the time to corrosion initiation?"""
import numpy as np

from .model import time_to_initiation


def _lognormal(rng, mean, cov, size):
    """Lognormal samples with the given mean and coefficient of variation."""
    if cov <= 0:
        return np.full(size, float(mean))
    sigma = np.sqrt(np.log(1 + cov ** 2))
    return rng.lognormal(np.log(mean) - sigma ** 2 / 2, sigma, size)


def monte_carlo(case, params, design_life_years, samples=2000, horizon_years=150.0, seed=0):
    """Sample the uncertain inputs and return the distribution of initiation time.

    case: dict with w_cm, slag_pct, fly_ash_pct, cover_mm, temp_c, zone.
    Returns a dict with percentiles of the initiation time and the probability that
    corrosion starts before the design life.
    """
    rng = np.random.default_rng(seed)
    u = params["uncertainty"]
    zone = params["exposure_zones"][case["zone"]]

    d_factor = _lognormal(rng, 1.0, u["d28_cov"], samples)
    m_shift = rng.normal(0.0, u["m_sd"], samples)
    cover = np.clip(rng.normal(case["cover_mm"], u["cover_sd_mm"], samples), 10.0, None)
    cs = _lognormal(rng, zone["cs_max"], u["cs_cov"], samples)
    thr = _lognormal(rng, params["chloride_threshold_pct"], u["threshold_cov"], samples)

    t = time_to_initiation(case["w_cm"], case["slag_pct"], case["fly_ash_pct"], cover, case["temp_c"],
                           cs, zone["buildup_years"], thr, params, horizon_years=horizon_years,
                           d28_factor=d_factor, m_shift=m_shift)
    finite = np.where(np.isinf(t), horizon_years, t)   # censored at the horizon
    pct = np.percentile(finite, [10, 50, 90])
    return {
        "samples": int(samples),
        "p10_years": float(pct[0]),
        "median_years": float(pct[1]),
        "p90_years": float(pct[2]),
        "censored_at_horizon": bool(pct[2] >= horizon_years),
        "prob_initiation_before_design_life": float(np.mean(t < design_life_years)),
        "share_beyond_horizon": float(np.mean(np.isinf(t))),
    }
