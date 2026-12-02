"""Machine-learning surrogate of the simulation.

A full simulation of one design takes a noticeable time, and a Monte Carlo analysis
takes thousands of them. The surrogate is a gradient-boosting model trained on the
output of the simulator, so that many design options can be screened instantly.

The surrogate learns from simulated cases only. It reproduces the simulator; it adds
no information about real structures and is only as right as the simulator is.
"""
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.model_selection import train_test_split

from .model import time_to_initiation

FEATURES = ["w_cm", "slag_pct", "fly_ash_pct", "cover_mm", "temp_c", "cs_max", "buildup_years"]
RANGES = {"w_cm": (0.30, 0.60), "slag_pct": (0.0, 70.0), "fly_ash_pct": (0.0, 50.0),
          "cover_mm": (25.0, 100.0), "temp_c": (10.0, 30.0)}


def sample_designs(n, params, seed=0):
    """Random designs across the supported ranges, one exposure zone each.

    Slag and fly ash together are limited to 70% of the cementitious material.
    """
    rng = np.random.default_rng(seed)
    df = pd.DataFrame({k: rng.uniform(lo, hi, n) for k, (lo, hi) in RANGES.items()})
    # half the designs use one supplementary material or none, as most real mixes do
    choice = rng.integers(0, 4, n)
    df.loc[choice == 0, ["slag_pct", "fly_ash_pct"]] = 0.0
    df.loc[choice == 1, "fly_ash_pct"] = 0.0
    df.loc[choice == 2, "slag_pct"] = 0.0
    total = df["slag_pct"] + df["fly_ash_pct"]
    scale = np.where(total > 70.0, 70.0 / total, 1.0)
    df["slag_pct"] *= scale; df["fly_ash_pct"] *= scale
    zones = list(params["exposure_zones"].values())
    pick = rng.integers(0, len(zones), n)
    df["cs_max"] = [zones[i]["cs_max"] for i in pick]
    df["buildup_years"] = [float(zones[i]["buildup_years"]) for i in pick]
    return df


def simulate_designs(df, params, horizon_years):
    return time_to_initiation(df["w_cm"], df["slag_pct"], df["fly_ash_pct"], df["cover_mm"], df["temp_c"],
                              df["cs_max"], df["buildup_years"], params["chloride_threshold_pct"], params,
                              horizon_years=horizon_years)


def train(params, n=3000, horizon_years=300.0, seed=0):
    """Simulate n designs, train the surrogate on 80% and test it on the other 20%.

    The target is log10 of the initiation time. Designs that do not reach the
    threshold within the horizon are set to the horizon and counted in the report.
    """
    designs = sample_designs(n, params, seed)
    t = simulate_designs(designs, params, horizon_years)
    censored = np.isinf(t)
    y = np.log10(np.where(censored, horizon_years, t))
    X_tr, X_te, y_tr, y_te = train_test_split(designs[FEATURES], y, test_size=0.2, random_state=seed)
    model = HistGradientBoostingRegressor(max_iter=600, learning_rate=0.05, max_leaf_nodes=31, random_state=seed)
    model.fit(X_tr, y_tr)
    pred = model.predict(X_te)
    ratio = 10 ** np.abs(pred - y_te)
    metrics = {
        "simulated_designs": int(n),
        "test_designs": int(len(y_te)),
        "horizon_years": float(horizon_years),
        "share_beyond_horizon": float(censored.mean()),
        "r2_log_time": float(r2_score(y_te, pred)),
        "mae_log10_time": float(mean_absolute_error(y_te, pred)),
        "median_error_pct": float((np.median(ratio) - 1) * 100),
        "p90_error_pct": float((np.percentile(ratio, 90) - 1) * 100),
    }
    return model, metrics


def predict_years(model, df):
    return 10 ** model.predict(df[FEATURES])


def save(model, path):
    joblib.dump(model, path)


def load(path):
    return joblib.load(path)
