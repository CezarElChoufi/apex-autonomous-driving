# APEX Autonomous

A simulation-only autonomous driving research platform. It will observe virtual
traffic, plan, and control a simulated car, then measure how well it did through
repeatable experiments. It is a student research project: it never controls a
real vehicle and is not road-certified.

## Status

**Milestone 0: setup and laptop benchmark (in progress).** There is no driving
software yet. The two scripts below only check that the simulator works and
measure how fast it runs.

## Setup (Windows, PowerShell)

Needs Python 3.13. From the project folder:

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

## Run

```powershell
python scripts\smoke_test.py
python scripts\benchmark.py
```

`smoke_test.py` checks that the simulator runs, repeats exactly for a given seed,
and draws a window. `benchmark.py` measures simulator speed against a 50 ms
budget per step (20 decisions per simulated second) and saves
`results/benchmark.json`.

## Dependencies

The road, traffic and vehicle physics come from
[HighwayEnv](https://highway-env.farama.org/), an open-source simulator. Direct
dependencies are listed in `requirements.in`; `requirements.txt` pins every
version.
