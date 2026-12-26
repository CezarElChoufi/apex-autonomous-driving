# APEX Autonomous

A simulation-only autonomous driving research platform. Our own software observes
the road, decides, and controls a simulated car. Every run is recorded, scored
against fixed limits, and repeats to the millimetre for the same random seed.

This is a student research project. It never controls a real vehicle and is not
road-certified.

## Status

| Milestone | State |
|---|---|
| 0. Laptop benchmark and setup | Done: [results](docs/milestone-0.md) |
| 1. Baseline steering and speed control | Done: [how it works](docs/milestone-1.md) |
| 2. Traffic, following, merging and lane changes | Done: [how it works](docs/milestone-2.md) |
| 3a. Noisy sensors and tracking | Done: [how it works](docs/milestone-3.md) |
| 3b. Computer vision on real footage | Done: [results](docs/milestone-3b.md) |
| 4a. Automatic parking | Built and tested: [how it works](docs/milestone-4a.md) |
| 4b. Intersections and roundabouts | Next |

With simulated noisy sensors, the driver passes 200 of 200 held-out runs in ten
scenarios. Without our tracking software, the same driver passes 150 and has 3
collisions. A [stress test](docs/milestone-3.md#stress-test) shows where it breaks: cars
that cut in or stop suddenly from very close.

**Automatic parking** passes 95 of 100 held-out attempts in five layouts, including
parallel parking, without a collision. When it cannot park safely, it stops.

On **real recorded footage**, our camera pipeline was compared with the recording car's
radar on three drives it had never seen. It meets all targets on one, by day. It fails at
night, where it finds only 41% of the cars, and in dense traffic, where distances are off
by 15%.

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
python -m apex replay results\merge_traffic_normal_seed0  # watch the recording
python -m apex evaluate                              # 20 random starts per scenario
python -m apex park parallel --window                # park the car and watch
python -m apex evaluate-parking                      # 20 random starts per layout
python -m pytest                                     # automated tests
python scripts\stress_test.py                        # look for the breaking point
python scripts\download_data.py                      # real footage and the detection model
python -m apex vision --video                        # find cars in the real footage
```

In the window, our car is yellow, other cars are blue, and orange outlines show where our
car believes they are.

Each run saves its telemetry, the other cars, a summary and a plot in `results/`. Options
for comparison:

| Option | Choices |
|---|---|
| `--sensors` | `normal` (default), `poor` or `ideal` |
| `--raw` | Skip tracking and give the driver unprocessed readings |
| `--driver` | `traffic` (default), `follower`, `baseline` or `none` |

## Layout

| Path | Purpose |
|---|---|
| `src/apex/interfaces.py` | What passes between driver and simulator |
| `src/apex/planner.py` | Our traffic-aware driver: lanes, gaps and the safety layer |
| `src/apex/parking/` | Automatic parking: planner, control, safety layer and tests |
| `src/apex/perception.py` | Our tracking: from noisy readings to a stable picture |
| `src/apex/vision.py`, `recorded.py` | Finding cars in real footage and checking against radar |
| `src/apex/world.py` | Sorts the tracked cars into lanes |
| `src/apex/driver.py` | Our steering and speed control |
| `src/apex/simulator.py`, `road.py` | HighwayEnv backend, actuators, drag and hills |
| `src/apex/sensors.py` | Virtual sensors and their flaws |
| `src/apex/traffic.py` | The other cars |
| `src/apex/evaluation.py` | Metrics and pass limits |
| `src/apex/runner.py` | Runs, records and reloads |
| `configs/` | Roads, traffic, parking layouts and starting conditions |
| `scripts/` | Smoke test, laptop benchmark, stress test and data download |

## Components and dependencies

The driver, tracking, virtual sensors, controllers, actuator model, traffic cars,
scenarios, evaluation and telemetry are included in this repository. The traffic cars use
the published Intelligent Driver Model to keep their distance. Lane shapes, basic vehicle
motion, collision detection and road drawing come from
[HighwayEnv](https://highway-env.farama.org/). Its built-in driving policies are not used.
The neural network that finds cars in images is the pretrained YOLOX-S; the real footage is
from comma.ai. Neither is included here:
[sources and licences](docs/milestone-3b.md#sources-and-licences).
