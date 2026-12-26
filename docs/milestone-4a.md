# Milestone 4, part A: automatic parking

**Exit criterion for Milestone 4:** parking and additional scenario results are
reproducible and documented. This page covers parking. Intersections and roundabouts
follow in [part B](milestone-4b.md).

Parking is a different problem from motorway driving: slow, forwards *and* backwards, at
full lock, and centimetres from other cars. It has its own planner, controller and
simulator in `src/apex/parking/`.

## How it works

1. **Shortest manoeuvres** (`curves.py`). In an empty space, the shortest way between two
   poses is always one of 48 patterns of full-lock arcs and straight lines (Reeds and
   Shepp, 1990). Our implementation checks every result by driving it on paper.
2. **Finding a way around obstacles** (`planner.py`). Hybrid A* explores short arcs that the
   car can really drive, always continuing from the most promising place, and tries to
   finish with one of the shortest manoeuvres. It **searches from the bay outwards**,
   because leaving a tight space is easier to find than entering it. The result is driven
   the other way round.
3. **Precise driving** (`driving.py`). The controller follows the path and corrects for
   being beside it or pointing the wrong way. For every point it knows how slowly to drive
   so that the steering wheel can keep up, and it brakes early because brakes respond with
   a delay. With ideal sensors it stays within 3 cm of the plan.
4. **Safety layer** (`ProximityGuard`). It uses only the short-range sensors. It works out
   from how fast the car can still stop in time, and brakes by itself if the car is faster.
   Closer than 7 cm, it stops for good and leaves the rest to a person.

Position is estimated by combining our own motion with late, noisy position readings. The
parked cars also seem to be a few centimetres from where they really are.

## Results

Five layouts with 20 random starts each (seeds 200-219, not used during development). The
limits were set before the first attempt.

| Driver | Sensors | Passed | Parked | Gave up safely | Collisions |
|---|---|---:|---:|---:|---:|
| Ours | ideal | 99/100 | 100 | 0 | 0 |
| **Ours** | **normal** | **95/100** | **99** | **1** | **0** |
| Ours | poor | 74/100 | 81 | 19 | 0 |
| Shortest manoeuvre, ignoring obstacles | ideal | 0/100 | 0 | 0 | 100 |

A further 300 attempts with poor sensors (seeds 1000-1059) gave the same picture: 221
passed, 267 parked, 33 gave up safely, and none collided. The closest approach was 6 cm.
This is good evidence for the safety layer in these layouts, not a proof.

By layout, with normal sensors:

| Layout | Passed | Worst sideways error | Worst heading error | Closest to anything |
|---|---:|---:|---:|---:|
| Limit | | 0.15 m | 2.5° | 0.15 m |
| Forwards into a 60° bay | 20/20 | 0.05 m | 1.0° | 0.23 m |
| Forwards into a bay | 20/20 | 0.05 m | 1.1° | 0.21 m |
| Backwards into a bay | 20/20 | 0.06 m | 0.9° | 0.25 m |
| Backwards into a narrow bay, narrow aisle | 19/20 | 0.05 m | 0.7° | 0.18 m |
| Parallel, gap 1.8 m longer than the car | 16/20 | 0.05 m | 1.2° | 0.13 m |

The worst values are for the attempts that ended parked. The five failures with normal
sensors: two came within 13 to 15 cm of another car, two needed more than 6 changes of
direction, and one stopped for safety. Parallel parking is clearly the hardest.

Planning typically takes 2 to 3 s, at worst 7 s with normal sensors and 51 s with poor
ones. The car stands still while it plans, but the longest times are not acceptable for a
real product. On the project's laptop (a 2020 Intel i7), 95 of 100 attempts passed as well.

Reproduce with `python -m apex evaluate-parking`, adding
`--sensors ideal`, `--sensors poor`, or `--driver direct --sensors ideal`.

## What testing found

| Found by | Problem | Fix |
|---|---|---|
| First attempts: 11 of 30 passed | The path demanded steering faster than a steering wheel can turn | Round the jumps and slow down for them |
| A constant 22 cm deviation | The car rolled too far at every stop | Allow for the brakes' delay |
| "No way in" at the kerb | Shuffling moves were shorter than the grid that remembers visited places | Finer grid in tight places, when needed |
| Clearance checks | Corners of other cars slipped between our outline points | Check points closer together |
| Held-out evaluation | **2 collisions with poor sensors.** The safety layer only asked for less speed instead of braking | It now knows its stopping distance and brakes by itself |
| Its new test | After stopping, the plan could still creep forwards | Stop means stop |

The held-out evaluation that found the collisions used seeds 100-119. Because those runs
were then examined to fix the problem, the results above use new seeds.

## Known limits

- **Nothing moves** except our car. People or cars crossing behind us are not handled.
- **The free bay is given.** Finding one is not part of this.
- **All parked cars have the same size**, and there are no pillars, trolleys or slopes.
- **Simulated sensors** with assumed error sizes. The short-range sensors always see the
  nearest object, without blind spots.
- **After a safety stop it does not try again.** A better system would back away and
  re-plan with what it has learned.
