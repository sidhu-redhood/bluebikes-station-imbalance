"""Does the HMM change what the operator should do?

The simulated world runs on the HMM-corrected demand (bikes.hmm.json), our best estimate of the truth.
The same forecast-based van policy is then run twice:
  planned with the trip rates (bikes.json)      under-counts demand where stations run empty
  planned with the HMM rates  (bikes.hmm.json)  uses the corrected demand
Every policy faces the same simulated riders each day, so the gap between the two is the value of
the HMM, in riders served per day. Uses operator_sim.py as is.

    python -m coolboston.hmm_value --days 50
"""

import argparse
from pathlib import Path

import numpy as np

from coolboston.operator_sim import Forecast, NoOp, Threshold, evaluate, load_cluster, summarize

ROOT = Path(__file__).resolve().parents[3]
TRIP_RATES = ROOT / "web" / "data" / "bikes.json"
HMM_RATES = ROOT / "web" / "data" / "bikes.hmm.json"


def check_same_stations(trip_doc, hmm_doc):
    a = [(s["id"], s["capacity"]) for s in trip_doc["stations"]]
    b = [(s["id"], s["capacity"]) for s in hmm_doc["stations"]]
    if a != b:
        raise ValueError("the two bikes files do not list the same stations in the same order")


def compare(world_models, plan_models, bikes0, vans, van_capacity, days, seed=0, interval=60):
    policies = {
        "no-op": NoOp(),
        "threshold": Threshold(vans, van_capacity),
        "forecast, trip rates": Forecast(plan_models, vans, van_capacity),
        "forecast, HMM rates": Forecast(world_models, vans, van_capacity),
    }
    return {name: evaluate(world_models, bikes0, p, days, seed, interval=interval) for name, p in policies.items()}


def paired_gain(results, a, b):
    """Riders per day that policy b serves beyond policy a, with its standard error."""
    diff = np.array([x.unmet - y.unmet for x, y in zip(results[a], results[b])], dtype=float)
    se = diff.std(ddof=1) / np.sqrt(len(diff)) if len(diff) > 1 else 0.0
    return float(diff.mean()), float(se)


def print_table(results):
    base = summarize(results["no-op"])["unmet"]
    print(f"{'policy':<24}{'unmet/day':>11}{'(+/- se)':>10}{'vs no-op':>10}{'bikes moved':>13}")
    for name, days in results.items():
        r = summarize(days)
        rel = "" if name == "no-op" else f"{(r['unmet'] / base - 1) * 100:+.0f}%"
        print(f"{name:<24}{r['unmet']:>11.1f}{r['unmet_se']:>10.1f}{rel:>10}{r['moved']:>13.0f}")
    gain, se = paired_gain(results, "forecast, trip rates", "forecast, HMM rates")
    print(f"\nplanning with HMM rates serves {gain:.1f} +/- {se:.1f} more riders per day")


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--trip-rates", type=Path, default=TRIP_RATES)
    p.add_argument("--hmm-rates", type=Path, default=HMM_RATES)
    p.add_argument("--days", type=int, default=50)
    p.add_argument("--vans", type=int, default=2)
    p.add_argument("--van-capacity", type=int, default=12)
    p.add_argument("--interval", type=int, default=60)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args(argv)

    trip_doc, plan_models, _ = load_cluster(args.trip_rates)
    hmm_doc, world_models, bikes0 = load_cluster(args.hmm_rates)
    check_same_stations(trip_doc, hmm_doc)
    print(f"{len(world_models)} stations, world = {args.hmm_rates.name}, {args.days} simulated days")
    results = compare(world_models, plan_models, bikes0, args.vans, args.van_capacity, args.days,
                      args.seed, args.interval)
    print_table(results)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
