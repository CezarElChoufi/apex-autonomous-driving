# Milestone 0: laptop and simulator check

**Exit criterion:** a local simulation runs and basic measurements are recorded.
**Result:** met, December 2026.

## Laptop

Dell Inspiron 7400: Intel Core i7-1165G7 (4 cores, 8 threads), 16 GB RAM, NVIDIA
GeForce MX350 (2 GB), Windows 11 Home, Python 3.13.17.

## Benchmark

`python scripts/benchmark.py`, plugged in, 10 seconds per case. The software makes
20 decisions per simulated second, so one step may take at most 50 ms.

| Case | Median step | 95% of steps under | Speed vs real time | CPU (all cores) |
|---|---:|---:|---:|---:|
| 5 other cars | 4.9 ms | 7.6 ms | 9.3x | 33% |
| 20 other cars | 8.1 ms | 10.1 ms | 6.0x | 27% |
| 50 other cars | 24.2 ms | 32.6 ms | 2.0x | 25% |
| 20 other cars, drawn | 11.4 ms | 15.2 ms | 4.2x | 28% |

Memory use stayed near 105 MB.

## Decisions

- **HighwayEnv is the local simulator.** It keeps up with real time in every case.
- **Live demos use up to about 20 cars**, leaving roughly 35 ms per step for our
  software. Fifty cars leave about 17 ms, so those runs are better done offline.
- **CARLA waits until Milestone 6.** The MX350's 2 GB is far below the 8 GB CARLA
  recommends, and nothing before Milestone 6 needs it. CARLA has not been tried on
  this laptop.
  Later decision: [Milestone 6](milestone-6.md) uses MetaDrive instead.
