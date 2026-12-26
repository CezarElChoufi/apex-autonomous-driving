# APEX Autonomous

A simulation-only autonomous driving research platform. Our own software observes
the road, decides, and controls a simulated car. Every run is recorded, scored
against fixed limits, and repeats exactly for the same random seed.

This is a student research project. It never controls a real vehicle and is not
road-certified.

## Status

| Milestone | State |
|---|---|
| 0. Laptop benchmark and setup | Done: [results](docs/milestone-0.md) |
| 1. Baseline steering and speed control | Built and tested: [how it works](docs/milestone-1.md) |
| 2. Traffic, following and lane changes | Next |

The baseline driver passes 60 of 60 held-out runs on three traffic-free roads
(straight, bends, hill), using perfect sensing. See
[known limits](docs/milestone-1.md#known-limits).

## Setup (Windows, PowerShell)

Needs Python 3.13. From the project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Use

```powershell
python -m apex list                                  # the scenarios
python -m apex run curves --window                   # drive one and watch
python -m apex replay results\curves_baseline_seed0  # watch the recording
python -m apex evaluate                              # 20 random starts per scenario
python -m pytest                                     # automated tests
```

Each run saves `telemetry.csv`, `run.json` and `plot.png` in `results/`.

## Layout

| Path | Purpose |
|---|---|
| `src/apex/interfaces.py` | What passes between driver and simulator |
| `src/apex/driver.py` | Our steering and speed control |
| `src/apex/simulator.py` | HighwayEnv backend, actuators, drag and hills |
| `src/apex/evaluation.py` | Metrics and pass limits |
| `src/apex/runner.py` | Runs, records and reloads |
| `configs/scenarios/` | Road and starting conditions |
| `scripts/` | Simulator smoke test and laptop benchmark |

## Components and dependencies

The controllers, actuator model, scenarios, evaluation and telemetry are included in this repository. Lane shapes, basic vehicle motion and
road drawing come from [HighwayEnv](https://highway-env.farama.org/). Its built-in
driving policies are not used.
