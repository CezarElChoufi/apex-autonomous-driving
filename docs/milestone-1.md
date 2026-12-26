# Milestone 1: the baseline driver

**Exit criterion:** our code controls a simulated vehicle in simple scenarios and
produces repeatable telemetry.
**Result:** met, December 2026. The same seed gave the same recording, to six decimals,
on the Windows laptop and on a Linux machine.

This page describes the project as it was at commit `228e2d9`. That driver is still
available as `--driver baseline`.

## The loop

Twenty times per simulated second:

1. The simulator gives the driver an **Observation**: its speed, the cruise speed,
   and points along the lane centre for the next 120 m.
2. The driver returns a **Decision**: acceleration, steering angle and a reason.
3. The simulator moves the car, and the step is recorded.

The driver never receives the simulator's exact state. That goes only to the
recorder and the evaluator (`src/apex/interfaces.py`).

## How it steers: pure pursuit

Look at a point on the lane centre about 0.8 seconds ahead, and steer along the
circle that passes through it. Looking further ahead is smoother but cuts corners;
looking closer is more precise but can make the car weave.

## How it controls speed: PI control

- **P (proportional):** the further from the target speed, the harder it accelerates
  or brakes. On a hill, P alone settles slightly too slow, because it needs some
  error to produce any push.
- **I (integral):** adds up the remaining error over time until it is gone. A test
  shows this: on a constant slope, P alone stays 0.5 m/s too slow, and P with I
  reaches the target.
- **Anti-windup:** the integral pauses while the car is already accelerating or
  braking as hard as allowed. Otherwise it would overshoot afterwards.

## How it handles bends

Sideways acceleration is speed² / radius. For a comfortable 2.5 m/s², a 50 m bend
allows about 11 m/s (40 km/h). The driver estimates the radius from the lane points
and brakes early enough to reach that speed.

## Results

Limits were set before the controller was first run. Gains were tuned on seeds 0-9
and judged on seeds 100-119, which were not used for tuning. Each number is the
worst of 20 random starts.

| Scenario | Passed | Max distance from centre | Settled error (RMS) | Speed overshoot | Cornering |
|---|---:|---:|---:|---:|---:|
| Limit | | 1.0 m | 0.20 m | 1.0 m/s | 3.5 m/s² |
| Straight | 20/20 | 0.59 m | 0.000 m | 0.00 m/s | 2.49 m/s² |
| Bends | 20/20 | 0.39 m | 0.073 m | 0.00 m/s | 2.42 m/s² |
| Hill | 20/20 | 0.29 m | 0.000 m | 0.71 m/s | 1.48 m/s² |

The maximum distances include the deliberately off-centre start. With nobody driving
(`--driver none`), 0 of 60 runs pass, so the checks do detect bad driving.

Tuning changed one value: the P gain rose from 0.8 to 1.2, which cut the hill
overshoot from 0.98 to 0.71 m/s. The lane points were also moved from 5 m to 2 m
apart, because the wider spacing cut across bends.

Reproduce with `python -m apex evaluate straight curves hill --driver baseline`.

## Known limits

- **Perfect sensing.** The lane points and speed are exact. Noise comes in Milestone 3.
- **No traffic.** This driver does not see other cars. [Milestone 2](milestone-2.md)
  adds that.
- **Simple physics.** There is no tyre slip, so results at high cornering loads would
  not carry over to a real car. Actuator delay and drag are plausible assumptions.
- **Small offset in bends** (up to 0.095 m). Two causes were checked: the car's centre
  swings wide of its rear axle (about 0.05-0.06 m), and the simulator's 50 ms physics
  step (about 0.03 m, which disappears with finer steps).
- **Three scenarios.** Passing them says nothing about other roads.
