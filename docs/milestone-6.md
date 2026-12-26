# Milestone 6: the same driver in a 3D world

**Exit criterion:** a second simulator is connected without replacing the first one, and
the results are measured, not just shown.

![Our car overtaking in MetaDrive. The orange frames show where our own tracking believes the other cars are](images/metadrive.jpg)

The original plan named CARLA. It recommends 8 GB of graphics memory and the project's
laptop has 2 GB. [MetaDrive](https://github.com/metadriverse/metadrive) is a lighter 3D
simulator made for research. Before connecting it,
[a small test](../scripts/metadrive_check.py) with a limit set in advance (30 ms per step)
showed that the laptop is fast enough: 27 ms, including the picture.

## Why it matters

A driver that only works in the simulator it was developed in proves little. MetaDrive
differs in almost everything:

| | 2D world (HighwayEnv) | 3D world (MetaDrive) |
|---|---|---|
| Our car | Goes where its wheels point | Has weight, tyres, suspension, engine and brakes |
| Strength of engine and brakes | Known | Different for every car, and not told to our driver |
| Roads | Designed for this project | Generated at random, with bends down to about 20 m radius |
| Other cars | Written for this project | MetaDrive's own drivers |

**The driver is the same code, without a single changed line.** Planning, tracking,
steering, speed control and the safety layer come straight from Milestones 1 to 3.

## How it works

1. **The connection** (`world3d/backend.py`) answers the same questions as the 2D
   simulator: which lanes are there, which cars, and how does our car move? The driver
   cannot tell which simulator it is in. This was the point of defining that interface in
   Milestone 1.
2. **Pedals** (`world3d/pedals.py`). Our driver asks for an acceleration, but MetaDrive has
   a throttle and a brake. How strongly they work differs per car, so the controller
   compares what it asked for with what happened and learns within about a second.
3. **Two environments.** MetaDrive's packages would overwrite ones this project uses, so it
   is installed separately. `world3d/launch.py` starts it as another program and brings
   the recording back.
4. **Same scoring, same recording.** The limits are those of the 2D world. 3D runs appear in
   the dashboard with playback, graphs and reports.

## Results

Four scenarios with 20 roads each that were never used before (seeds 200-219):

| Driver | Sensors | Passed | Collisions |
|---|---|---:|---:|
| Ours | ideal | 68/80 | 0 |
| **Ours** | **normal** | **63/80** | **0** |
| Ours | poor | 53/80 | 0 |
| Ours, without our tracking | normal | 32/80 | 0 |
| Our first driver, which does not see other cars | normal | 20/80 | 53 |

By scenario, for our driver with normal sensors:

| Scenario | Passed | Smallest gap | Hardest cornering | Hardest braking |
|---|---:|---:|---:|---:|
| Limit | | 2 m | 3.5 m/s² | 5.0 m/s² (bends: 3.5) |
| Empty road with tight bends | 15/20 | - | 3.9 m/s² | 2.0 m/s² |
| Bends and slower cars | 15/20 | 11.2 m | 4.2 m/s² | 4.9 m/s² |
| The same with twice as many cars | 14/20 | 4.4 m | 4.1 m/s² | 8.1 m/s² |
| On-ramp and off-ramp | 19/20 | 5.5 m | 2.6 m/s² | 6.4 m/s² |

Every drive with our driver reached the end of the road. Of the 17 that did not pass, 14
took a bend a little too fast and 4 braked harder than allowed (one did both). In the 2D
world the same driver passes 200 of 200, so it does lose comfort on unfamiliar roads, but
not safety.

## What testing found

| Found by | Problem | Fix |
|---|---|---|
| "Busy" and "light" traffic gave the same result | MetaDrive had placed only one car | Place the cars ourselves, at random but repeatable |
| Hard braking behind us, by a car 30 m away | MetaDrive's drivers stab the brakes for 1/20 s when they first notice a car | Measure braking over half a second, and only of cars close enough to react |
| First evaluation (seeds 100-119): our car "left the road" twice | The road bends back beside itself, and our position lookup jumped to the wrong stretch | Search only near the last position |
| No orange frames in the picture | MetaDrive's own line tool stayed invisible | Draw them ourselves |

These were mistakes in the connection and the test, not in the driver. Because the first
evaluation was used to find one of them, the results above come from new seeds. In that
first evaluation there was also one collision: a car swerved into ours while we were
beside it, and our car could only brake.

Weaknesses of the driver were left as they are, because the question was how well it
transfers:

- **It speeds up slightly too early** at the end of very tight bends. That is the most
  common failure: cornering at 3.5 to 4.2 m/s² where 3.5 is allowed.
- **Needless braking beside another car in a tight bend.** For a moment the tracking
  believes that the car next to us is moving into our lane. It was developed on motorway
  bends.

## Known limits

- **The other cars are slower than ours** (20 to 45 km/h against 60). MetaDrive's drivers
  do not slow down for bends, so they cannot be faster.
- **Only driving along a road.** Junctions and parking stay in the 2D world.
- **The camera picture is not used.** Our car senses other cars with the same simulated
  sensors as in 2D.
- **The lanes come from the map**, with the same errors added as in 2D.
- **With very many cars the window can run slower than real time.** This does not change
  the result, because the car drives by simulated time.

Reproduce with `python -m apex evaluate3d`, adding `--sensors poor`, `--sensors ideal`,
`--raw` or `--driver baseline`.
