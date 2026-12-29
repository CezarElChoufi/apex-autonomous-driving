# Milestone 2: driving in traffic

**Exit criterion:** several interaction scenarios run successfully, or fail with clear,
reproducible diagnostic information.
**Result:** met, December 2026, on the Windows laptop: 200 of 200 runs, with recordings
identical to those made on a Linux machine.

This page describes commit `31b931e`, where the driver still saw everything exactly. Add
`--sensors ideal` to repeat these tests with the current version. Results can differ
slightly, because the driver now looks around for a moment before its first lane change.

## How the driver thinks

Every 0.05 seconds, four stages run in order (`src/apex/planner.py`):

1. **World model** (`src/apex/world.py`). Sorts the detected cars into lanes and works
   out, for each lane, who is ahead, who is behind, how far, and how fast. A car
   drifting towards our lane counts as in it 1.5 seconds early.
2. **Behaviour.** Stay in the lane, overtake on the left, return to the right, leave a
   lane that is ending, or give up a lane change that has become unsafe.
3. **Planning.** A smooth path between lanes, and an acceleration that keeps a
   1.5-second gap to the car ahead.
4. **Safety layer.** Calculates the braking needed to avoid a collision. If comfortable
   braking is not enough, it overrides everything else and brakes up to 8 m/s².

The safety layer is separate and runs last, so a mistake in the planner cannot switch
it off.

### Is a gap big enough?

The driver looks two seconds ahead, to when our car is in the new lane, and asks how
hard the car behind would then have to brake: speed difference² / (2 × distance). Above
0.7 m/s² the driver waits (1.4 m/s² when its own lane is ending).

### How it merges

Think of the lane beside us as a moving belt. Seen from the belt, every gap stands
still. The driver picks the gap it can reach soonest, moves alongside it, matches the
belt's speed, and only then moves over. If no gap comes, it stops before the lane ends.

## The other cars

They are part of the test environment, not of our driver. They follow their lane, keep
their distance using the published Intelligent Driver Model, and can have scripted
events such as sudden braking. One correction was needed: the plain model brakes at up
to 8 m/s² when somebody moves in ahead, even where 1 m/s² is enough. Our version brakes
comfortably unless physics or a braking leader requires more.

## Results

Seeds 100-119, which were not used for tuning. 20 random starts per scenario.

| Scenario | Traffic driver | Without lane changes | Milestone 1 driver | Nobody driving |
|---|---:|---:|---:|---:|
| Straight, bends, hill | 60/60 | 60/60 | 60/60 | 0/60 |
| Follow a slow car | 20/20 | 20/20 | 0/20 | 0/20 |
| Car ahead brakes to a stop | 20/20 | 20/20 | 0/20 | 0/20 |
| Car ahead makes an emergency stop | 20/20 | 20/20 | 0/20 | 0/20 |
| Car cuts in | 20/20 | 20/20 | 0/20 | 2/20 |
| Three-lane highway | 20/20 | 20/20 | 0/20 | 0/20 |
| Overtake | 20/20 | 0/20 | 0/20 | 0/20 |
| Merge | 20/20 | 0/20 | 0/20 | 0/20 |
| **Total** | **200/200** | **160/200** | **60/200** | **2/200** |

The worst values of the traffic driver over all 200 runs: smallest gap 4.55 m, shortest
time to collision 2.12 s, hardest braking 5.34 m/s² (in an emergency stop), and no
collisions. Limits are in `src/apex/evaluation.py`. A scenario may allow harder braking
where that is the point of it.

On the highway, lane changes raise the average speed by only about 3%, because traffic
in all three lanes tends to settle at a similar speed.

Reproduce with `python -m apex evaluate`, adding `--driver follower`, `baseline` or
`none` for the other columns.

## Looking for the breaking point

A perfect score mostly shows that the scenarios are within the driver's ability, so
`scripts/stress_test.py` goes further. Results on seeds from 3000, which were not used
before:

| Situation | Passed | Collisions |
|---|---:|---:|
| Merge | 100/100 | 0 |
| Highway | 40/40 | 0 |
| Cut-in | 96/100 | 0 |
| Overtake | 60/60 | 0 |
| Merge into dense traffic (15-35 m gaps) | 40/40 | 0 |
| Merge into packed traffic (8-20 m gaps) | 30/30 | 0 |
| Highway, dense traffic | 20/20 | 0 |
| **Cut-in from 8-15 m ahead** | **10/40** | **8** |
| **Cut-in from 2-6 m ahead** | **0/20** | **17** |
| Full stop from 15-20 m ahead | 30/30 | 0 |
| Full stop from 10-12 m ahead | 29/30 | 0 |

**The breaking point is a slower car that cuts in from very close.** An analysis of
earlier seeds found that all 20 collisions started with a gap under 5 m, where even
near-perfect full braking would have left at most 0.4 m. Steering away was not
considered and is not something this driver can do.

## What testing found

These problems were found and fixed during development:

| Found by | Problem | Fix |
|---|---|---|
| Pass limits | Pulled out in front of fast cars | Judge a gap by the braking it causes |
| Pass limits | Braked for the slow car while pulling out to pass it | Leave that to the safety layer |
| Looking at the plots | Steering jitter during lane changes | Measure the path from the car itself |
| Tests | The cut-in scenario could be passed by coasting | Made the scenario stricter |
| Stress test | Ran past the end of the lane in 3 of 100 merges | Plan around reachable gaps |
| Stress test | Stopped emergency braking while still side by side | Fall back until there is room |

The first evaluation also scored 200 of 200, *before* the stress test found the last two
problems. The merge and cut-in seeds that revealed them are now automated tests or were
replaced by fresh seeds for the table above.

## Known limits

- **Perfect sensing.** Positions and speeds of other cars are exact.
  [Milestone 3](milestone-3.md) changes that.
- **Simple traffic.** Other cars are predictable, never yield to let us in, and change
  lanes only when scripted.
- **No evasive steering.** The safety layer only brakes.
- **Not covered:** intersections, roundabouts, oncoming traffic, pedestrians, parking.
- **Simple physics.** No tyre slip, and assumed values for brakes and delays.
