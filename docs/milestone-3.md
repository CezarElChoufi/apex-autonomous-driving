# Milestone 3, part A: noisy sensors and tracking

**Exit criterion:** at least one genuine perception pipeline is evaluated on its own and
connected to the driver where feasible.

- **Part A, this page:** simulated radar and lane sensors with realistic flaws, and the
  tracking software that makes them usable. Confirmed on the Windows laptop: 200 of 200.
- **[Part B](milestone-3b.md):** computer vision on real recorded footage.

## The problem

Until now the driver knew exactly where every car was. Real sensors do not. Our virtual
sensors (`src/apex/sensors.py`) make these mistakes on purpose:

| Flaw | Normal | Poor (think heavy rain) |
|---|---:|---:|
| Everything arrives late | 0.1 s | 0.2 s |
| Distance error | 0.4 m | 1.0 m |
| Angle error | 0.3° | 0.8° |
| Echo wanders along the car's body | 0.4 m | 0.8 m |
| Car missed, within 50 m | 5% | 25% |
| Car missed, at 150 m | 30% | 70% |
| False alarms per second | 2 | 10 |
| Lane markings disappear | every 33 s | every 7 s |

Cars also hide behind other cars, and a detection does not say which car it is. Errors
are standard deviations. **They are assumptions, not values from a datasheet.**

## The solution

`src/apex/perception.py` has three parts:

- **Odometry** adds up our own speed and rotation. A reading that is 0.1 s old was made
  2.5 m further back at 90 km/h, so it must be placed where we were *then*.
- **The tracker** runs one Kalman filter per car. Each step it predicts where the car
  should be, compares that with the new reading, and settles in between, depending on
  how much it trusts each. This gives speeds and braking, bridges missed readings, and
  exposes false alarms, because they do not move like cars. A new car is believed after
  three matching readings.
- **The lane map** averages successive views of the lanes and bridges lost markings.

## Results

Same driver, same limits, 20 random starts in each of ten scenarios (seeds 100-119, not
used for tuning).

| Sensors | Tracking | Passed | Collisions |
|---|---|---:|---:|
| Ideal | not needed | 200/200 | 0 |
| **Normal** | **yes** | **200/200** | **0** |
| Normal | no, raw readings | 150/200 | 3 |
| Poor | yes | 182/200 | 0 |
| Poor | no, raw readings | 13/200 | 32 |

Perception measured on its own, for cars from 60 m behind to 100 m ahead. The targets
were set before the tracker was first run:

| | Target | Normal, tracked | Normal, raw | Poor, tracked |
|---|---:|---:|---:|---:|
| Visible cars the driver knew about | at least 95% | 100.0% | 94.4% | 99.9% |
| Reported cars that were real | at least 98% | 100.0% | 94.5% | 100.0% |
| Position error (RMS) | at most 0.6 m | 0.29 m | 0.69 m | 0.64 m |
| Speed error (RMS) | at most 0.5 m/s | 0.37 m/s | 0.75 m/s | 0.64 m/s |

Percentages are rounded: a few cars are missed for a moment when they first appear.
With poor sensors, 12 of the 18 failures are the car sitting slightly off centre, because
the lane sensor itself is off by a slowly changing amount that averaging cannot remove.
The other 6 are braking harder than allowed.

Reproduce with `python -m apex evaluate`, adding `--sensors ideal`, `--sensors poor` or
`--raw`.

### Stress test

`python scripts/stress_test.py --first-seed 4000`, normal sensors, unused seeds:

| Situation | Passed | Collisions | Before, with ideal sensors |
|---|---:|---:|---:|
| Merge | 100/100 | 0 | 100/100 |
| Highway | 40/40 | 0 | 40/40 |
| **Cut-in** | **91/100** | **3** | 96/100, no collisions |
| Overtake | 60/60 | 0 | 60/60 |
| Merge into dense traffic (15-35 m gaps) | 40/40 | 0 | 40/40 |
| Merge into packed traffic (8-20 m gaps) | 30/30 | 0 | 30/30 |
| Highway, dense traffic | 20/20 | 0 | 20/20 |
| **Cut-in from 8-15 m ahead** | **4/40** | **13** | 10/40, 8 collisions |
| **Cut-in from 2-6 m ahead** | **0/20** | **20** | 0/20, 17 collisions |
| Full stop from 15-20 m ahead | 30/30 | 0 | 30/30 |
| **Full stop from 10-12 m ahead** | **19/30** | **7** | 29/30, no collisions |

The last column comes from Milestone 2 and used other seeds, so compare it only roughly.
The pattern is clear, though: realistic sensing costs reaction time, and that shows where
time is shortest. A reading is 0.1 s old when it arrives, and the tracker needs a few
more to be sure of what it sees. The normal evaluation (200 of 200) contains no cut-in
close enough to show this.

## What testing found

| Found by | Problem | Fix |
|---|---|---|
| Suspicion of a perfect score | Errors were independent in every frame, which averaging removes too easily | Added errors that change slowly |
| Poor sensors on an empty road | Slowed down for bends that did not exist, because old and new lane points did not line up | Shift new points like their neighbours |
| Poor sensors on the highway | **Phantom braking**: noise made cars in the next lane seem to move into ours | React only to drift that the tracker's own uncertainty does not explain |
| A more realistic echo model | The tracker trusted angles too much for cars beside us | Tell it that echoes wander along a car's body |

Phantom braking is a known problem of real driver-assistance systems. It is a trade-off:
ignoring more drift avoids needless braking but reacts later to a true cut-in. Several
settings were measured on tuning seeds, and the one with the fewest failures overall was
chosen.

A test with nearly noise-free sensors shows the whole chain is accurate to about 5 mm, so
there is no hidden mistake in the handling of delays, axes or turning.

## Known limits

- **Simulated sensors.** No real radar or camera was used, and the error sizes are
  assumptions.
- **The tracker knows how good its sensors are.** A real system would have to notice when
  they degrade.
- **All vehicles are cars** of the same size, and lanes are always counted correctly.
- **The distance to a lane's end** is assumed to come from a map, with a small error.
- **Close cut-ins and sudden stops** are the breaking point, and more so than with ideal
  sensors. The driver only brakes. It cannot steer around an obstacle.
