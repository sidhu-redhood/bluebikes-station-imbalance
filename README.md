# 🚲 Bluebikes Station Imbalance

CS5100 Foundations of AI, Northeastern University
Predicting where Boston's Bluebikes stations run empty or full, and learning how an operator should respond.

## Overview

Commutes drain residential stations and fill downtown and campus ones, then flip in the evening. We forecast demand, estimate hidden bike counts and hidden demand with an HMM, and compare van rebalancing strategies in a simulator on a cluster of 42 stations. Following feedback from the course staff we focused on vans; rider incentives and app nudges are future work. All methods are implemented from scratch.

## Results

- **HMM accuracy.** With every 3rd poll hidden (9,743 polls, Nov 9–13), the HMM guesses the bike count within one bike 95.0% of the time and catches 90.5% of the moments a station was empty. That ties with straight-line interpolation (95.0%, 92.6%) and beats carrying the last poll forward (90.4%, 84.8%), and the HMM also gives probabilities, which the demand correction needs.
- **Hidden demand.** The HMM corrected 41 of 42 stations. HMS/HSPH is empty 36% of the time, so its true pickups are about 2× what the trip data shows.
- **Vans.** Simulator, 2 vans of 12 bikes, 50 weekdays, same riders for every policy. Riders turned away per day: doing nothing 417.4, rule (fullest to emptiest) 220.8, forecast planner on trip-data demand 191.0, forecast planner on HMM-corrected demand **172.8** (−59%). Planning with the HMM-corrected demand serves 18.2 ± 3.3 more riders per day. In the web app's RL panel, Q-learning loses to the rule on trip-data demand and beats it on HMM-corrected demand.
- **Limits.** The simulator treats the HMM-corrected demand as the truth. Rates come from August trips and the HMM from 5 days of November polls. Stations are independent, vans have no travel time, and weather is loaded but not used by the model.

## Setup

```bash
git clone https://github.com/sidhu-redhood/bluebikes-station-imbalance.git
cd bluebikes-station-imbalance
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
```

On macOS the command is `python3`; inside the activated venv, `python` and `pip` work as usual. Run `source .venv/bin/activate` each time you open a new terminal.

## Data

Data files are not stored in this repo (`data/` is in `.gitignore`). Each person downloads them into `data/raw/`:

```bash
mkdir -p data/raw
```

| File | Where to get it | Save as |
|---|---|---|
| Trip history (one month) | [bluebikes.com/system-data](https://bluebikes.com/system-data): download `YYYYMM-bluebikes-tripdata.zip` and unzip | `data/raw/202608-bluebikes-tripdata.csv` |
| Station list (dock capacity) | Same page, current station list CSV | `data/raw/current_bluebikes_stations.csv` |
| Daily weather | [NOAA Climate Data Online](https://www.ncei.noaa.gov/cdo-web/): Daily Summaries, station Boston Logan International Airport (USW00014739), same month, CSV | `data/raw/noaa_boston_daily_aug.csv` |
| Live station polls (HMM only) | A copy of the poller's SQLite database (see `polling/`) | e.g. `data/bb-copy.db` |

**Do not open and save the trip CSV in Excel.** Excel rewrites the timestamps and deletes the date and hour. Inspect files in Python (`df.head()`) instead.

## Reproducing Results

**1. Data loading.** Builds the station cluster around Northeastern and filters trips and weather to it:

```bash
python code/load_data.py
```

This writes three files to `data/processed/`:

- `neu_stations.csv`: cluster stations with ID, name, location, dock capacity, and distance to NEU
- `neu_trips_YYYY-MM.csv`: trips that start or end in the cluster
- `weather_YYYY-MM.csv`: daily weather for the month

The month, cluster radius, and file names are set in the CONFIG block at the top of `code/load_data.py`.

**2. Markov model per station.** Estimates hourly weekday in/out rates from the trips and writes `web/data/bikes.json`; the model itself is `pipeline/src/coolboston/bike_markov.py`. See [BIKES.md](BIKES.md) for the model and [RUNNING.md](RUNNING.md) for every run command (tests, web app, demo, poller):

```bash
export PYTHONPATH=$PWD/pipeline/src
python -m coolboston.build_bikes_saad      # NEU cluster -> web/data/bikes.json
python -m pytest pipeline -q
```

**3. HMM to correct demand censoring.** Runs the HMM (`pipeline/src/coolboston/hmm.py`) on each station's polls and writes the corrected rates to `web/data/bikes.hmm.json`, in the same format as `bikes.json`:

```bash
python -m coolboston.hmm --db data/bb-copy.db --station B32062 --start 2026-11-09 --days 5   # one station: hourly P(empty), P(full)
python -m coolboston.build_bikes_hmm --db data/bb-copy.db --start 2026-11-09 --days 5         # all stations -> bikes.hmm.json
python -m coolboston.hmm_validate --db data/bb-copy.db --start 2026-11-09 --days 5            # accuracy on hidden polls
```

**4. Van rebalancing simulator.**

```bash
python -m coolboston.operator_sim --bikes web/data/bikes.json --days 100 --vans 2 --van-capacity 12
python -m coolboston.hmm_value --days 50      # planning with trip-data vs HMM-corrected demand
```

## Code Organization

```
bluebikes-station-imbalance/
├── code/                 # step 1: data loading
│   ├── load_data.py      # load trips, stations, weather; build the NEU cluster
│   └── load_data_helper.py  # quick check that prints the cluster (no weather needed)
├── pipeline/             # steps 2-4
│   ├── src/coolboston/   # bike_markov.py (model), build_bikes*.py (rates -> bikes.json),
│   │                     # hmm.py, hmm_fit.py, build_bikes_hmm.py, hmm_validate.py (HMM),
│   │                     # operator_sim.py, hmm_value.py (van simulator)
│   └── tests/
├── web/                  # Next.js map app (/bikes); web/lib/markov.ts mirrors bike_markov.py,
│                         # lib/rl.ts (Q-learning vans), lib/hmm.ts (forward filter on live polls)
├── demo/bikes/           # builds a single-file offline demo HTML
├── polling/              # live GBFS poller -> SQLite (separate from the model pipeline)
├── Notebooks/            # exploratory preprocessing notebook (same logic as load_data.py)
├── tasks/                # task plan for the Markov model
├── data/                 # not tracked by git
│   ├── raw/              # downloaded files (see Data)
│   └── processed/        # outputs of load_data.py
├── BIKES.md              # model description
├── RUNNING.md            # code guide and run instructions for every subsystem
├── requirements.txt
└── README.md
```

`bikes.json` is the contract between the Python pipeline, the web app and the demo. If you change `bike_markov.py`, update `web/lib/markov.ts` and `demo/bikes/markov.js` too, and run both test suites. `web/data/bikes.hmm.json` (HMM-corrected rates) has the same format. `data/` in `.gitignore` also matches `web/data/`, so add new files there with `git add -f`.

## Team

Sidharthan Rajarajan, Muhammad Saad Malik, Nishant Naravarajula, Samarth Srinivas