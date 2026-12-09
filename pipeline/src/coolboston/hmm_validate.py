"""Check the HMM against the poller: hide some polls, guess them, compare with what was really there.

Every 3rd poll is hidden. The HMM guesses it from the polls that are left (most likely count of the
smoothed posterior), and two simple baselines guess it too:
  carry forward   the last poll seen before it
  interpolate     a straight line between the polls just before and just after

Reported for each method: exact hits, within one bike, mean absolute error, and how well it finds
the moments the station was really EMPTY (the thing demand censoring depends on).

    python -m coolboston.hmm_validate --db data/bb-copy.db --start 2026-11-09 --days 5
"""

import argparse
import json
import sqlite3
from bisect import bisect_right
from datetime import date, datetime, timedelta
from pathlib import Path

import numpy as np

from coolboston.bike_markov import STEP_MIN, StationModel
from coolboston.hmm import boston_tz, posterior

HIDE_EVERY = 3
METHODS = ("HMM", "carry forward", "interpolate")


# ---------- loading data ----------

def load_days(db_path, station_ids, first, days):
    """All polls for these stations and weekdays in one query. Returns {(station, day): [144 counts]}."""
    tz = boston_tz()
    day_list = [first + timedelta(days=i) for i in range(days + 1)]
    starts = [int(datetime(d.year, d.month, d.day, tzinfo=tz).timestamp()) for d in day_list]
    step = STEP_MIN * 60
    slots = 24 * 60 // STEP_MIN
    uri = Path(db_path).resolve().as_uri() + "?mode=ro"
    conn = sqlite3.connect(uri, uri=True)
    marks = ",".join("?" * len(station_ids))
    rows = conn.execute(
        f"""SELECT st.short_name, s.fetched_at, s.num_bikes_available
              FROM station_status s JOIN stations st ON st.station_id = s.station_id
             WHERE s.fetched_at >= ? AND s.fetched_at < ? AND st.short_name IN ({marks})
               AND s.num_bikes_available IS NOT NULL
               AND COALESCE(s.is_installed, 1) = 1 AND COALESCE(s.is_renting, 1) = 1
             ORDER BY s.fetched_at""",
        (starts[0], starts[-1], *station_ids),
    ).fetchall()
    conn.close()
    out = {}
    for station, fetched_at, bikes in rows:
        d = bisect_right(starts, fetched_at) - 1
        if day_list[d].weekday() >= 5:
            continue
        slot = (fetched_at - starts[d]) // step
        if slot < slots:
            out.setdefault((station, d), [None] * slots)[slot] = bikes
    return out


# ---------- hiding and guessing ----------

def hide(obs, every=HIDE_EVERY):
    shown = list(obs)
    hidden = []
    for t in range(1, len(obs), every):
        if obs[t] is not None:
            hidden.append(t)
            shown[t] = None
    return shown, hidden


def nearest(shown, t, direction):
    k = t + direction
    while 0 <= k < len(shown):
        if shown[k] is not None:
            return k
        k += direction
    return None


def carry_forward(shown, t):
    k = nearest(shown, t, -1)
    if k is None:
        k = nearest(shown, t, +1)
    return shown[k]


def interpolate(shown, t):
    before, after = nearest(shown, t, -1), nearest(shown, t, +1)
    if before is None:
        return shown[after]
    if after is None:
        return shown[before]
    frac = (t - before) / (after - before)
    return int(round(shown[before] + frac * (shown[after] - shown[before])))


# ---------- scoring ----------

def new_score():
    return {"n": 0, "exact": 0, "within1": 0, "abs_err": 0.0,
            "true_empty": 0, "caught_empty": 0, "said_empty": 0, "said_empty_right": 0}


def add(score, guess, truth, said_empty):
    score["n"] += 1
    score["exact"] += guess == truth
    score["within1"] += abs(guess - truth) <= 1
    score["abs_err"] += abs(guess - truth)
    score["true_empty"] += truth == 0
    score["caught_empty"] += truth == 0 and said_empty
    score["said_empty"] += said_empty
    score["said_empty_right"] += said_empty and truth == 0


def validate_day(model, obs, scores, every=HIDE_EVERY):
    shown, hidden = hide(obs, every)
    if not hidden or all(o is None for o in shown):
        return
    gamma, _ = posterior(model, shown)
    C = model.capacity
    for t in hidden:
        truth = min(obs[t], C)
        hmm_guess = int(gamma[t].argmax())
        add(scores["HMM"], hmm_guess, truth, gamma[t, 0] > 0.5)
        cf = min(carry_forward(shown, t), C)
        add(scores["carry forward"], cf, truth, cf == 0)
        ip = min(interpolate(shown, t), C)
        add(scores["interpolate"], ip, truth, ip == 0)


def summary(score):
    n = max(score["n"], 1)
    return {
        "hidden polls": score["n"],
        "exact %": 100 * score["exact"] / n,
        "within 1 %": 100 * score["within1"] / n,
        "mean error": score["abs_err"] / n,
        "empty caught %": 100 * score["caught_empty"] / max(score["true_empty"], 1),
        "empty calls right %": 100 * score["said_empty_right"] / max(score["said_empty"], 1),
    }


def print_table(scores):
    cols = ["exact %", "within 1 %", "mean error", "empty caught %", "empty calls right %"]
    print(f"{'method':<15}" + "".join(f"{c:>21}" for c in cols))
    for name in METHODS:
        s = summary(scores[name])
        print(f"{name:<15}" + "".join(f"{s[c]:>21.2f}" for c in cols))
    first = scores["HMM"]
    print(f"\n{first['n']} hidden polls, {first['true_empty']} of them really empty")


# ---------- main ----------

def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--db", required=True)
    p.add_argument("--start", required=True)
    p.add_argument("--days", type=int, default=5)
    p.add_argument("--bikes-json", default="web/data/bikes.json")
    p.add_argument("--every", type=int, default=HIDE_EVERY)
    args = p.parse_args(argv)

    stations = json.loads(Path(args.bikes_json).read_text())["stations"]
    data = load_days(args.db, [s["id"] for s in stations], date.fromisoformat(args.start), args.days)
    if not data:
        print("no poller data for those days")
        return 1
    scores = {name: new_score() for name in METHODS}
    for s in stations:
        model = StationModel(s["capacity"], np.array(s["ratesIn"]), np.array(s["ratesOut"]))
        for d in range(args.days):
            if (s["id"], d) in data:
                validate_day(model, data[(s["id"], d)], scores, args.every)
    print_table(scores)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
