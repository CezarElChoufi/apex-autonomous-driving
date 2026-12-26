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
| 1. Baseline steering and speed control | Done: [how it works](docs/milestone-1.md) |
| 2. Traffic, following, merging and lane changes | Built and tested: [how it works](docs/milestone-2.md) |
| 3. Cameras, noisy sensors and tracking | Next |

The driver passes 200 of 200 held-out runs in ten scenarios, using perfect sensing. A
[stress test](docs/milestone-2.md#looking-for-the-breaking-point) shows where it breaks:
slower cars that cut in from very close.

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
python -m apex run merge --window                    # drive one and watch
python -m apex replay results\merge_traffic_seed0    # watch the recording
python -m apex evaluate                              # 20 random starts per scenario
python -m pytest                                     # automated tests
python scripts\stress_test.py                        # look for the breaking point
```

Each run saves `telemetry.csv`, `traffic.csv`, `run.json` and `plot.png` in `results/`.
Add `--driver follower`, `baseline` or `none` to compare with simpler drivers.

## Layout

| Path | Purpose |
|---|---|
| `src/apex/interfaces.py` | What passes between driver and simulator |
| `src/apex/planner.py` | Our traffic-aware driver: lanes, gaps and the safety layer |
| `src/apex/world.py` | Our driver's picture of the cars around it |
| `src/apex/driver.py` | Our steering and speed control |
| `src/apex/simulator.py`, `road.py` | HighwayEnv backend, actuators, drag and hills |
| `src/apex/traffic.py` | The other cars |
| `src/apex/evaluation.py` | Metrics and pass limits |
| `src/apex/runner.py` | Runs, records and reloads |
| `configs/scenarios/` | Roads, traffic and starting conditions |
| `scripts/` | Smoke test, laptop benchmark and stress test |

## Components and dependencies

The driver, controllers, actuator model, traffic cars, scenarios, evaluation and
telemetry are included in this repository. The traffic cars use
the published Intelligent Driver Model to keep their distance. Lane shapes, basic vehicle
motion, collision detection and road drawing come from
[HighwayEnv](https://highway-env.farama.org/). Its built-in driving policies are not used.
