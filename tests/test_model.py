"""Tests for the chloride ingress model. Run with:  python -m unittest discover tests"""
import copy
import unittest
from pathlib import Path

import numpy as np
from scipy.special import erfinv

from servicelife.model import (M2_TO_MM2, SECONDS_PER_YEAR, d28_m2_per_s, decay_index, load_parameters,
                               surface_chloride, temperature_factor, time_to_initiation)
from servicelife.reliability import monte_carlo

PARAMS = load_parameters(Path(__file__).resolve().parent.parent / "config" / "parameters.yaml")


def life(**kw):
    base = dict(w_cm=0.45, slag_pct=0, fly_ash_pct=0, cover_mm=50, temp_c=20, cs_max=0.8, buildup_years=0,
                threshold=0.05, params=PARAMS, horizon_years=300)
    base.update(kw)
    return float(time_to_initiation(**base)[0])


class Relations(unittest.TestCase):
    def test_d28_formula(self):
        self.assertAlmostEqual(float(d28_m2_per_s(0.40, PARAMS)), 10 ** (-12.06 + 2.40 * 0.40))
        self.assertGreater(float(d28_m2_per_s(0.50, PARAMS)), float(d28_m2_per_s(0.40, PARAMS)))

    def test_decay_index(self):
        self.assertAlmostEqual(float(decay_index(0, 0, PARAMS)), 0.2)
        self.assertAlmostEqual(float(decay_index(35, 0, PARAMS)), 0.2 + 0.4 * 0.5)
        self.assertAlmostEqual(float(decay_index(70, 50, PARAMS)), 1.0)
        self.assertAlmostEqual(float(decay_index(90, 0, PARAMS)), float(decay_index(70, 0, PARAMS)))  # capped

    def test_temperature_factor(self):
        self.assertAlmostEqual(float(temperature_factor(20, PARAMS)), 1.0)
        self.assertGreater(float(temperature_factor(30, PARAMS)), 1.0)
        self.assertLess(float(temperature_factor(10, PARAMS)), 1.0)

    def test_surface_chloride_builds_up(self):
        self.assertAlmostEqual(float(surface_chloride(5, 1.0, 10)), 0.5)
        self.assertAlmostEqual(float(surface_chloride(20, 1.0, 10)), 1.0)
        self.assertAlmostEqual(float(surface_chloride(0.1, 0.8, 0)), 0.8)


class AgainstClosedForm(unittest.TestCase):
    def test_matches_error_function_solution(self):
        """With a constant diffusion coefficient and constant surface chloride the
        equation has an exact solution: C = Cs * (1 - erf(x / (2 sqrt(D t))))."""
        p = copy.deepcopy(PARAMS)
        p["m_base"], p["m_scm_gain"] = 0.0, 0.0     # no decline with age
        w_cm, cover, cs, thr = 0.40, 50.0, 0.8, 0.05
        d = float(d28_m2_per_s(w_cm, p)) * M2_TO_MM2 * SECONDS_PER_YEAR
        z = erfinv(1 - thr / cs)
        exact = cover ** 2 / (4 * d * z ** 2)
        numeric = float(time_to_initiation(w_cm, 0, 0, cover, 20, cs, 0, thr, p, horizon_years=100, dx_mm=2.5)[0])
        self.assertAlmostEqual(numeric / exact, 1.0, delta=0.03)


class Behaviour(unittest.TestCase):
    def test_more_cover_lasts_longer(self):
        self.assertGreater(life(cover_mm=75), life(cover_mm=50))

    def test_lower_water_ratio_lasts_longer(self):
        self.assertGreater(life(w_cm=0.38), life(w_cm=0.50))

    def test_slag_and_fly_ash_last_longer(self):
        plain = life()
        self.assertGreater(life(slag_pct=40), plain)
        self.assertGreater(life(fly_ash_pct=25), plain)

    def test_hotter_climate_is_shorter(self):
        self.assertLess(life(temp_c=30), life(temp_c=15))

    def test_milder_exposure_lasts_longer(self):
        self.assertGreater(life(cs_max=0.6, buildup_years=30), life(cs_max=0.8, buildup_years=0))

    def test_threshold_never_reached_returns_infinity(self):
        self.assertEqual(life(cs_max=0.04), float("inf"))   # surface below the threshold

    def test_arrays_solve_case_by_case(self):
        both = time_to_initiation([0.45, 0.45], 0, 0, [50, 75], 20, 0.8, 0, 0.05, PARAMS, horizon_years=300)
        self.assertAlmostEqual(both[0], life(cover_mm=50), delta=0.2)
        self.assertAlmostEqual(both[1], life(cover_mm=75), delta=0.3)


class MonteCarlo(unittest.TestCase):
    def test_percentiles_are_ordered_and_repeatable(self):
        case = {"w_cm": 0.45, "slag_pct": 30, "fly_ash_pct": 0, "cover_mm": 60, "temp_c": 20, "zone": "within_800m"}
        a = monte_carlo(case, PARAMS, 50, samples=300, horizon_years=150, seed=1)
        b = monte_carlo(case, PARAMS, 50, samples=300, horizon_years=150, seed=1)
        self.assertLessEqual(a["p10_years"], a["median_years"])
        self.assertLessEqual(a["median_years"], a["p90_years"])
        self.assertTrue(0.0 <= a["prob_initiation_before_design_life"] <= 1.0)
        self.assertEqual(a, b)


if __name__ == "__main__":
    unittest.main()
