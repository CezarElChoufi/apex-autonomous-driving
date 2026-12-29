# APEX Autonomous

Software that drives a simulated car: it senses, tracks other cars, plans, brakes in an
emergency, gives way at junctions and parks. It is tested on hundreds of situations it has
never seen, and the failures are reported along with the successes.

![Our car overtaking. The orange frames show where its own tracking believes the other cars are](docs/images/metadrive.jpg)

**This is a student research project in simulation only.** It never controls a real vehicle
and is not road-certified.

## What it can do

| Ability | Passed on unseen situations | Collisions |
|---|---:|---:|
| Motorway driving: follow, overtake, merge, emergency stop | 200 of 200 | 0 |
| The same driver, unchanged, in a [3D simulator with real physics](docs/milestone-6.md) | 63 of 80 | 0 |
| In 3D, [seeing the cars ahead with its own camera and neural network](docs/milestone-6b.md) | 73 of 80 | 0 |
| [Junctions and roundabouts](docs/milestone-4b.md) with buildings that block the view | 133 of 140 | 0 |
| [Parking](docs/milestone-4a.md), including parallel parking | 95 of 100 | 0 |

A run passes only if it meets *every* limit for safety and comfort. The limits were fixed
before the first run, and the sensors are noisy and late in all of them.

**Why these numbers mean something:** simple drivers fail the same tests. One that never
gives way crashes in 22 of the 140 junction runs. One that ignores parked cars hits something
in all 100 parking attempts. Without our tracking software, the motorway driver passes 150
of 200 and crashes 3 times.

**Driving by camera** uses a small neural network trained in this project. On roads it was not
trained on, it finds 90% of the cars 30-50 m away, against 44% for the ready-made YOLOX-S. In
its first exam the car passed 65 of 80 drives and crashed once: the training pictures had
hardly ever shown a car close ahead. That was [found and fixed](docs/milestone-6b.md#why-it-crashed),
and the 73 of 80 above come from a second exam on new roads. Simulated sensors pass 75 there.

**What does not work well:** in the 3D world, the car takes very tight bends slightly too fast
for comfort, which is why 17 drives did not pass. At busy roundabouts it sometimes waits too
long. On [real camera footage](docs/milestone-3b.md), the detection meets its targets by day,
but at night it finds only 41% of the cars. Each page linked here lists its known limits.

## Try it

Needs Windows and Python 3.13. In PowerShell, from the project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python -m apex dashboard
```

The dashboard opens in the browser. Choose a situation, watch it, and compare two drivers in
the same traffic:

![The dashboard: the same traffic with a careful and a reckless driver](docs/images/dashboard.png)

For the 3D world, install MetaDrive once in an environment of its own (about 1 GB):

```powershell
py -3.13 -m venv .venv-metadrive
.\.venv-metadrive\Scripts\python.exe -m pip install -r requirements-metadrive.txt
python -m apex drive3d traffic --window
python -m apex drive3d traffic --sensors camera --window
```

<details>
<summary>All commands</summary>

```powershell
python -m apex list                                  # every scenario
python -m apex run merge --window                    # drive on a road and watch
python -m apex junction roundabout --window          # give way
python -m apex park parallel --window                # park
python -m apex drive3d busy --window                 # drive in 3D
python -m apex evaluate                              # 20 random situations per road
python -m apex evaluate-junctions                    # the same for junctions,
python -m apex evaluate-parking                      # parking
python -m apex evaluate3d                            # and the 3D world
python -m apex replay results\merge_traffic_normal_seed0  # watch a recording again
python -m pytest                                     # automated tests
python scripts\stress_test.py                        # look for the breaking point
python scripts\download_data.py                      # real footage and the detection model
python -m apex vision --video                        # find cars in the real footage
```

`--sensors` chooses `normal`, `poor` or `ideal` sensors, `--driver` another driver to
compare with, and `--seed` another random situation. The same seed always gives the same
run.

</details>

## How it works

The [architecture page](docs/architecture.md) explains the whole system with a diagram.
Each part has a page about how it works, its results, and what testing found:

| Part | |
|---|---|
| Laptop benchmark and choice of simulator | [Milestone 0](docs/milestone-0.md) |
| Steering and speed control | [Milestone 1](docs/milestone-1.md) |
| Traffic, lane changes, merging, safety layer | [Milestone 2](docs/milestone-2.md) |
| Noisy sensors and tracking, with a [stress test](docs/milestone-3.md#stress-test) | [Milestone 3](docs/milestone-3.md) |
| Computer vision on real footage | [Milestone 3b](docs/milestone-3b.md) |
| Automatic parking | [Milestone 4a](docs/milestone-4a.md) |
| Junctions and roundabouts | [Milestone 4b](docs/milestone-4b.md) |
| Dashboard | [Milestone 5](docs/milestone-5.md) |
| 3D world | [Milestone 6](docs/milestone-6.md) |
| Driving by camera with our own neural network | [Milestone 6b](docs/milestone-6b.md) |

| Folder | Content |
|---|---|
| `src/apex/` | The software. [Architecture](docs/architecture.md) says what is where. |
| `configs/` | Every scenario, as text files that can be changed without programming |
| `tests/` | Automated tests |
| `scripts/` | Benchmarks, stress test and data download |

## Components and dependencies

The driver, tracking, virtual sensors, controllers, parking planner, junction logic,
scenarios, evaluation, telemetry and dashboard are included in this repository. In the 2D world, so are the other cars, which keep their distance with the
published Intelligent Driver Model.

| From others | Used for |
|---|---|
| [HighwayEnv](https://highway-env.farama.org/) | 2D world: lane shapes, basic vehicle motion, collisions, drawing |
| [MetaDrive](https://github.com/metadriverse/metadrive) | 3D world: roads, physics, picture, and the other cars with their drivers |
| YOLOX-S, pretrained | Finding cars in images |
| Real footage by comma.ai | Testing the camera software |
| [FastAPI](https://fastapi.tiangolo.com/) | The dashboard's server |

No built-in driving policy ever steers our car. The model, the footage and MetaDrive's 3D
models are downloaded and not included here:
[sources and licences](docs/milestone-3b.md#sources-and-licences).

## Licence

[MIT](LICENSE). The software and data of others listed above have their own licences.
