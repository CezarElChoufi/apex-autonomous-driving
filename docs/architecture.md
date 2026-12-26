# Architecture

One idea holds the project together: **the driver never touches a simulator.** It receives
an observation and returns a decision, 20 times per second. Everything it knows comes from
simulated sensors with noise, gaps and delay. The exact truth goes only to the scoring.

```mermaid
flowchart LR
    subgraph sim [Simulator, 2D or 3D]
        world[Roads, cars, physics]
    end
    subgraph car [Our software]
        direction LR
        perception[Perception<br/>tracks cars and lanes] --> planning[Planning<br/>lane, gap and speed]
        planning --> safety[Safety layer<br/>brakes if it must]
        safety --> control[Control<br/>steering and speed]
    end
    world -- exact state --> sensors[Virtual sensors<br/>noise, gaps, delay]
    sensors -- readings --> perception
    control -- command --> actuators[Actuators<br/>delay and limits]
    actuators --> world
    world -. exact state .-> scoring[Scoring<br/>fixed limits]
    scoring --> dashboard[Dashboard and reports]
```

## One step of 50 ms

1. **Sense** (`sensors.py`). The exact state becomes flawed readings: a few cars are missed,
   some detections are not real, and everything arrives late.
2. **Perceive** (`perception.py`). One Kalman filter per car combines the readings over
   time. The result is an estimate of where every car is and how it moves.
3. **Understand** (`world.py`). Who is ahead of us and behind us, in each lane?
4. **Plan** (`planner.py`). Keep the lane, change it, or merge, and keep a safe distance.
5. **Check** (`SafetyLayer` in `planner.py`). It comes last, so no earlier mistake can
   bypass it. If comfortable braking is not enough, it brakes hard.
6. **Act** (`driver.py`, `actuators.py`). Steering follows the path, and the car responds
   with a delay, as a real one does.

`loop.py` runs these steps and records them. It is the same for every simulator.

## Special situations

Slow manoeuvres need different planning, so they have their own drivers:

| Situation | Where | Main idea |
|---|---|---|
| Junctions and roundabouts | `junction/` | Work out when everyone would use the same spot, and go only if there is enough time between |
| Parking | `parking/` | Search for a drivable path around the parked cars, forwards and backwards |
| Real camera footage | `vision.py`, `recorded.py` | Find cars in images and compare with the recording car's radar |

They are separate programs for separate situations. Nothing yet decides by itself when to
switch between them.

## Decisions worth explaining

| Decision | Why |
|---|---|
| The driver only sees an `Observation` | It cannot use anything a real car would not know. It also made it possible to connect a second simulator without changing the driver. |
| Limits are fixed before the first run | Otherwise it is tempting to choose limits that the result happens to meet. |
| Separate seeds for tuning and for the final test | A driver can be tuned to known situations. Only new ones show what it can do. |
| Every run comes from a random seed | Any failure can be repeated exactly, watched and fixed. |
| Simple drivers for comparison | "95% passed" means little unless one knows that a simple driver passes 0%. |
| Classical methods instead of learned driving | Every decision can be explained and tested, and it runs on a laptop. |
| MetaDrive in an environment of its own | Its packages overwrite ones that the rest of the project needs. |

## Adding to it

- **A scenario** is a text file in `configs/`. No code is needed. It appears in the commands
  and the dashboard by itself.
- **A driver** is a class with one method, `decide(observation)`. Add it to `DRIVERS` in
  `loop.py` and it can be compared with the others.
- **A simulator** has to provide the few functions of `Simulator` in `interfaces.py`.
