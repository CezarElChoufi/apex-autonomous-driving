# Milestone 4, part B: junctions and roundabouts

**Exit criterion for Milestone 4:** parking and additional scenario results are
reproducible and documented. [Part A](milestone-4a.md) covers parking. This page covers
places where our car has to give way.

On a motorway everyone drives the same way. At a junction, paths cross, and the question
becomes: *is there enough time before the next car comes?* The code is in
`src/apex/junction/`.

## How it works

1. **The map** (`roads.py`) knows every way through the junction. Where our way and
   another come too close to be used at once, there is a **conflict zone**.
2. **A timetable** (`GapJudge` in `driving.py`). Twenty times per second the car works out
   when it would enter and leave each zone if it drove on now. For every other car it
   works out the *earliest* it could arrive, assuming it speeds up. If the two times come
   too close, our car waits.
3. **Nobody tells us where they are going.** A car that approaches might go straight or
   turn off, so the driver considers every way it could take. The simulated cars have no
   indicators.
4. **What it cannot see might be there.** Where a building or another car blocks the view,
   it assumes that a car is coming from just behind it. If that is the only reason to wait,
   it creeps forwards to look round the corner, as people do.
5. **One glance is not enough.** A gap has to look safe for 0.3 s before the car sets off,
   because a single noisy reading can hide a car.
6. **Never insist on priority.** Inside a roundabout others must give way to us. If one of
   them is too fast to stop, our car lets it go.

The gaps it accepts are close to what people accept. From standstill it needs about 5.9 s
to turn right. Traffic engineers commonly assume
[6.2 s](https://docs.bentley.com/LiveContent/web/CUBE%207-v1/en/GUID-3BE70300-5C19-411E-B811-29E5A57819A5.html)
for a typical driver on a two-lane road.

## Results

Seven scenarios with 20 random traffic situations each (seeds 200-219). The limits were
set before the first attempt, and the driver was not changed after this evaluation.

| Driver | Sensors | Passed | Collisions | Waited too long |
|---|---|---:|---:|---:|
| Ours | ideal | 129/140 | 0 | 11 |
| **Ours** | **normal** | **133/140** | **0** | **7** |
| Ours | poor | 130/140 | 0 | 8 |
| Waits until the road is empty | normal | 31/140 | 1 | 104 |
| Never gives way | normal | 79/140 | 22 | 0 |

*Waited too long* means that the car had not crossed within 120 s. It is safe, but
annoying for everyone behind.

By scenario, for our driver with normal sensors:

| Scenario | Passed | Shortest time apart | Closest to a car | Hardest braking caused |
|---|---:|---:|---:|---:|
| Limit | | 1.0 s | 0.8 m | 3.0 m/s² |
| Straight across a main road | 20/20 | 1.5 s | 1.16 m | 2.2 m/s² |
| The same, with buildings blocking the view | 20/20 | 1.6 s | 1.19 m | 2.2 m/s² |
| Left off a main road, across oncoming traffic | 20/20 | 1.3 s | 1.32 m | 2.0 m/s² |
| Left from a side road | 19/20 | 2.8 s | 1.11 m | 1.8 m/s² |
| Right from a side road | 20/20 | - | 0.83 m | 0.5 m/s² |
| Roundabout, second exit | 17/20 | - | 1.08 m | 2.5 m/s² |
| Roundabout, third exit | 17/20 | - | 1.14 m | 2.5 m/s² |

*Time apart* is the time between one car leaving a spot and another reaching it. Traffic
engineers call it post-encroachment time and count less than about 1 s as a near miss.

In all 420 runs of our driver, no car was closer than 0.56 m. That happened with poor
sensors, which miss the 0.8 m limit twice. The other results hardly depend on the sensors,
and the small differences between them are chance. Half of all runs wait less than 20 s.

The two simple drivers show what the judgement is worth. Waiting for an empty road means
hardly ever getting across. Its one crash came from not looking again after setting off.
Never giving way works in more than half of the runs, but often only because the others
brake hard.

Seeds 0-13 were used for tuning, and 100-113 were looked at once with poor sensors. Seeds
200-219 were not touched before this evaluation.

Reproduce with `python -m apex evaluate-junctions`, adding
`--sensors poor`, `--sensors ideal`, `--driver reckless` or `--driver timid`.

## What testing found

| Found by | Problem | Fix |
|---|---|---|
| Watching the first runs | The car stopped *inside* the junction when its view was blocked | Once inside, only a real car is a reason to stop |
| A collision in the roundabout | A simulated car drove in without checking when it would meet us | Corrected the rules of the simulated traffic |
| The next collision | Two reasons to stop; the driver followed the one further away | The nearest stopping place always wins |
| Close look at a run that passed within 48 cm | The decision flickered between go and wait, and the car crept into the junction | A gap must look safe for 0.3 s, and the car holds still while waiting |
| Same case with poor sensors | At the edge of a zone it believed it was already inside | Allow for the position error |
| A new test | At the blind crossing it could see 72 m but needed 76 m, so it waited for ever | Creep forwards to look round the corner |

Two of the near misses were in runs that did not collide. Only looking at the *closest*
runs, not just the pass rate, showed them. They are now automated tests.

## Known limits

- **It can wait too long**, above all at busy roundabouts. Without indicators to go by, it
  waits for cars that then turn off. People also take shorter gaps the longer they wait.
- **The simulated traffic reacts to us.** It brakes when somebody pulls out in front of it.
  That is realistic, but it also hides mistakes, especially in the roundabout. This is why
  the braking we cause is measured.
- **No people, bicycles or traffic lights**, and only one lane per direction.
- **The map is given.** Our car knows the lanes exactly and has to find only its own
  position and the other cars.
- **Buildings are known obstacles.** The driver knows their outlines from the map.
