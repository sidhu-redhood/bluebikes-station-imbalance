import sqlite3
from datetime import date, datetime
from pathlib import Path

import numpy as np
import pytest

from coolboston.bike_markov import StationModel, simulate_day
from coolboston.hmm import boston_tz
from coolboston.hmm_validate import (
    METHODS, carry_forward, hide, interpolate, load_days, new_score, summary, validate_day,
)
from coolboston.hmm_value import check_same_stations, compare, paired_gain

SCHEMA = Path(__file__).resolve().parents[2] / "polling" / "schema.sql"


# ---------- validation ----------

def test_hide_every_third_poll():
    shown, hidden = hide([5, 6, 7, 8, None, 9, 10], every=3)
    assert hidden == [1]                     # slot 4 was already missing, so nothing to score there
    assert shown == [5, None, 7, 8, None, 9, 10]


def test_baselines():
    shown = [4, None, None, 10, None]
    assert carry_forward(shown, 1) == 4
    assert interpolate(shown, 1) == 6        # 4 + (10 - 4) / 3
    assert interpolate(shown, 4) == 10       # nothing after: use the one before
    assert carry_forward([None, None, 3], 0) == 3


def test_hmm_finds_empty_station_on_simulated_days():
    rng = np.random.default_rng(3)
    m = StationModel(8, np.r_[np.full(12, 2.0), np.full(12, 6.0)], np.r_[np.full(12, 6.0), np.full(12, 2.0)])
    scores = {name: new_score() for name in METHODS}
    for _ in range(10):
        truth = simulate_day(m, 2, rng).bikes[::10][:144]
        validate_day(m, [int(b) for b in truth], scores)
    hmm = summary(scores["HMM"])
    assert scores["HMM"]["n"] == 10 * 48 and scores["HMM"]["true_empty"] > 20
    assert hmm["within 1 %"] > 80
    assert hmm["empty caught %"] > 60


def test_load_days_one_query_and_skips_weekends(tmp_path):
    db = tmp_path / "t.db"
    conn = sqlite3.connect(db)
    conn.executescript(SCHEMA.read_text())
    conn.execute("INSERT INTO stations (station_id, short_name, first_seen, last_seen) VALUES ('u1', 'B1', 0, 0)")
    fri = int(datetime(2026, 11, 13, tzinfo=boston_tz()).timestamp())
    polls = [(fri + 30, 4, 1), (fri + 630, 5, 0), (fri + 86400 + 30, 7, 1)]   # Fri ok, Fri closed, Sat
    for i, (ts, bikes, renting) in enumerate(polls):
        conn.execute("INSERT INTO fetch_log (fetch_id, feed_name, fetched_at, ok) VALUES (?, 'station_status', ?, 1)",
                     (i + 1, ts))
        conn.execute("INSERT INTO station_status (station_id, fetched_at, fetch_id, num_bikes_available, is_renting) "
                     "VALUES ('u1', ?, ?, ?, ?)", (ts, i + 1, bikes, renting))
    conn.commit()
    conn.close()
    data = load_days(db, ["B1"], date(2026, 11, 13), 2)
    assert list(data) == [("B1", 0)]
    assert data[("B1", 0)][:2] == [4, None]


# ---------- value of the HMM ----------

def test_compare_runs_every_policy_on_the_same_days():
    plan = [StationModel(10, np.full(24, 3.0), np.full(24, 3.0))] * 2
    world = [StationModel(10, np.full(24, 2.0), np.full(24, 6.0)), StationModel(10, np.full(24, 6.0), np.full(24, 2.0))]
    results = compare(world, plan, [5, 5], vans=1, van_capacity=6, days=4)
    assert list(results) == ["no-op", "threshold", "forecast, trip rates", "forecast, HMM rates"]
    assert all(len(r) == 4 for r in results.values())
    gain, se = paired_gain(results, "no-op", "forecast, HMM rates")
    assert gain > 0                           # vans with the right demand beat doing nothing


def test_station_lists_must_match():
    a = {"stations": [{"id": "A", "capacity": 10}]}
    check_same_stations(a, a)
    with pytest.raises(ValueError):
        check_same_stations(a, {"stations": [{"id": "B", "capacity": 10}]})
