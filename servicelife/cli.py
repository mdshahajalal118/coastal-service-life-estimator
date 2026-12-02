"""Command-line interface.

    python -m servicelife.cli simulate --wcm 0.42 --slag 30 --cover 65 --zone marine_spray --temp 21 --design-life 75
    python -m servicelife.cli train
    python -m servicelife.cli screen examples/options.csv --zone marine_spray --temp 21
"""
import argparse
import json
from pathlib import Path

import pandas as pd

from . import __version__
from .model import load_parameters, time_to_initiation
from .reliability import monte_carlo
from .surrogate import FEATURES, RANGES, load, predict_years, save, train

ROOT = Path(__file__).resolve().parent.parent
PARAMS_PATH = ROOT / "config" / "parameters.yaml"
MODEL_PATH = ROOT / "results" / "surrogate.joblib"
METRICS_PATH = ROOT / "results" / "surrogate_metrics.json"


def _zone(params, name):
    zones = params["exposure_zones"]
    if name not in zones:
        raise SystemExit(f"Unknown zone '{name}'. Choose from: {', '.join(zones)}")
    return zones[name]


def cmd_simulate(args):
    params = load_parameters(args.params)
    zone = _zone(params, args.zone)
    t = float(time_to_initiation(args.wcm, args.slag, args.fly_ash, args.cover, args.temp, zone["cs_max"],
                                 zone["buildup_years"], params["chloride_threshold_pct"], params,
                                 horizon_years=args.horizon)[0])
    prop = params["propagation_years"]
    print(f"Design: w/cm {args.wcm}, slag {args.slag}%, fly ash {args.fly_ash}%, cover {args.cover} mm, "
          f"{args.zone}, {args.temp} C")
    if t == float("inf"):
        print(f"Best estimate: corrosion does not start within {args.horizon:.0f} years")
    else:
        print(f"Best estimate: corrosion starts after {t:.1f} years; first repair after about {t + prop:.1f} years")
    case = {"w_cm": args.wcm, "slag_pct": args.slag, "fly_ash_pct": args.fly_ash, "cover_mm": args.cover,
            "temp_c": args.temp, "zone": args.zone}
    mc = monte_carlo(case, params, args.design_life, samples=args.samples, horizon_years=args.horizon)
    top = f">{args.horizon:.0f}" if mc["censored_at_horizon"] else f"{mc['p90_years']:.1f}"
    print(f"With uncertainty ({mc['samples']} samples): 10th percentile {mc['p10_years']:.1f} years, "
          f"median {mc['median_years']:.1f}, 90th percentile {top}")
    print(f"Probability that corrosion starts before {args.design_life:.0f} years: "
          f"{mc['prob_initiation_before_design_life']:.1%}")


def cmd_train(args):
    params = load_parameters(args.params)
    model, metrics = train(params, n=args.designs)
    save(model, MODEL_PATH)
    METRICS_PATH.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
    print(f"Simulated {metrics['simulated_designs']} designs; surrogate tested on {metrics['test_designs']} it had not seen")
    print(f"R2 (log time) = {metrics['r2_log_time']:.3f}; typical error {metrics['median_error_pct']:.1f}%, "
          f"9 in 10 within {metrics['p90_error_pct']:.1f}% of the simulator")
    print(f"Designs that did not reach the threshold within {metrics['horizon_years']:.0f} years: "
          f"{metrics['share_beyond_horizon']:.1%}")


def cmd_screen(args):
    if not MODEL_PATH.exists():
        raise SystemExit("No surrogate found. Run:  python -m servicelife.cli train")
    params = load_parameters(args.params)
    zone = _zone(params, args.zone)
    df = pd.read_csv(args.options, comment="#")
    for col in ("option_id", "w_cm", "slag_pct", "fly_ash_pct", "cover_mm"):
        if col not in df.columns:
            raise SystemExit(f"Options file needs a '{col}' column.")
    df["temp_c"] = args.temp
    df["cs_max"] = zone["cs_max"]
    df["buildup_years"] = float(zone["buildup_years"])
    out = df[["option_id", "w_cm", "slag_pct", "fly_ash_pct", "cover_mm"]].copy()
    out["surrogate_years"] = predict_years(load(MODEL_PATH), df).round(1)
    sim = time_to_initiation(df["w_cm"], df["slag_pct"], df["fly_ash_pct"], df["cover_mm"], df["temp_c"],
                             df["cs_max"], df["buildup_years"], params["chloride_threshold_pct"], params,
                             horizon_years=args.horizon)
    out["simulated_years"] = pd.Series(sim).round(1)
    bad = []
    for _, row in df.iterrows():
        bad.append(", ".join(k for k, (lo, hi) in RANGES.items() if row[k] < lo or row[k] > hi))
    out["outside_supported_range"] = bad
    out = out.sort_values("simulated_years", ascending=False).reset_index(drop=True)
    print(f"Exposure: {args.zone}, {args.temp} C. Years to the start of corrosion (best estimate):\n")
    print(out.to_string(index=False))
    if args.out:
        out.to_csv(args.out, index=False)
        print(f"\nSaved to {args.out}")


def main(argv=None):
    p = argparse.ArgumentParser(prog="servicelife", description="Estimate time to corrosion initiation for reinforced concrete exposed to chlorides.")
    p.add_argument("--version", action="version", version=__version__)
    sub = p.add_subparsers(dest="command", required=True)

    s = sub.add_parser("simulate", help="one design, with uncertainty")
    s.add_argument("--wcm", type=float, required=True, help="water-cementitious ratio")
    s.add_argument("--slag", type=float, default=0.0, help="slag, %% of cementitious material")
    s.add_argument("--fly-ash", type=float, default=0.0, help="fly ash, %% of cementitious material")
    s.add_argument("--cover", type=float, required=True, help="cover to the reinforcement, mm")
    s.add_argument("--zone", required=True, help="exposure zone name from the parameters file")
    s.add_argument("--temp", type=float, default=20.0, help="mean annual temperature, C")
    s.add_argument("--design-life", type=float, default=75.0)
    s.add_argument("--samples", type=int, default=2000)
    s.add_argument("--horizon", type=float, default=150.0)
    s.add_argument("--params", default=str(PARAMS_PATH))
    s.set_defaults(func=cmd_simulate)

    t = sub.add_parser("train", help="train the machine-learning surrogate on simulated designs")
    t.add_argument("--designs", type=int, default=3000)
    t.add_argument("--params", default=str(PARAMS_PATH))
    t.set_defaults(func=cmd_train)

    c = sub.add_parser("screen", help="compare several design options")
    c.add_argument("options", help="CSV with columns option_id, w_cm, slag_pct, fly_ash_pct, cover_mm")
    c.add_argument("--zone", required=True)
    c.add_argument("--temp", type=float, default=20.0)
    c.add_argument("--horizon", type=float, default=300.0)
    c.add_argument("--params", default=str(PARAMS_PATH))
    c.add_argument("--out")
    c.set_defaults(func=cmd_screen)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
