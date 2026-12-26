"""Look for the driver's breaking point with fresh seeds and harsher situations.

The normal evaluation shows that the driver handles what it was designed for. This
script goes beyond that on purpose, so failures here are expected and informative.

    python scripts/stress_test.py                     # a few minutes
    python scripts/stress_test.py --first-seed 5000   # a new set of random situations
"""

import argparse
import os
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from apex.runner import execute_case
from apex.scenario import Scenario, load_scenario
from apex.sensors import SENSORS


def with_spacing(name: str, low: float, high: float) -> Scenario:
    scenario = load_scenario(name)
    return replace(scenario, time_limit=120.0, random_traffic=replace(
        scenario.random_traffic, spacing=(low, high)))


def with_cut_in(low: float, high: float, after: float) -> Scenario:
    scenario = load_scenario("cut_in")
    car = scenario.traffic[0]
    event = replace(car.events[0], time=(after, after))
    return replace(scenario, traffic=(replace(car, gap=(low, high), events=(event,)),))


def with_sudden_stop(low: float, high: float, after: float) -> Scenario:
    scenario = load_scenario("emergency_stop")
    car = scenario.traffic[0]
    stop = replace(car.events[0], time=(after, after), rate=(8.0, 8.0))
    return replace(scenario, time_limit=120.0, traffic=(
        replace(car, gap=(low, high), events=(stop, car.events[1])),))


# (title, scenario, number of seeds)
CASES = [
    ("merge", load_scenario("merge"), 100),
    ("highway", load_scenario("highway"), 40),
    ("cut_in", load_scenario("cut_in"), 100),
    ("overtake", load_scenario("overtake"), 60),
    ("merge, dense traffic (15-35 m)", with_spacing("merge", 15.0, 35.0), 40),
    ("merge, packed traffic (8-20 m)", with_spacing("merge", 8.0, 20.0), 30),
    ("highway, dense traffic (15-45 m)", with_spacing("highway", 15.0, 45.0), 20),
    ("cut-in from 8-15 m ahead", with_cut_in(8.0, 15.0, after=1.0), 40),
    ("cut-in from 2-6 m ahead", with_cut_in(2.0, 6.0, after=0.5), 20),
    ("full stop from 15-20 m ahead", with_sudden_stop(15.0, 20.0, after=1.0), 30),
    ("full stop from 10-12 m ahead", with_sudden_stop(10.0, 12.0, after=0.5), 30),
]


def main() -> None:
    parser = argparse.ArgumentParser(description="APEX stress test")
    parser.add_argument("--first-seed", type=int, default=3000)
    parser.add_argument("--driver", default="traffic")
    parser.add_argument("--sensors", choices=SENSORS, default="normal")
    parser.add_argument("--workers", type=int, default=max(1, (os.cpu_count() or 2) // 2))
    args = parser.parse_args()

    print(f"=== APEX STRESS TEST: driver {args.driver}, {args.sensors} sensors, "
          f"seeds from {args.first_seed} ===")
    print(f"{'situation':<34}{'passed':>9}{'crashes':>9}  checks that failed")
    with ProcessPoolExecutor(args.workers) as pool:
        for title, scenario, count in CASES:
            records = list(pool.map(execute_case, [
                (scenario, args.first_seed + i, args.driver, args.sensors) for i in range(count)], chunksize=2))
            passed = sum(record["passed"] for record in records)
            crashes = sum(record["outcome"] == "collision" for record in records)
            failed = Counter(name for r in records for name in r["failed_checks"].split())
            print(f"{title:<34}{f'{passed}/{count}':>9}{crashes:>9}  "
                  + ", ".join(f"{name} {n}" for name, n in failed.most_common()), flush=True)
    print("=== END ===")


if __name__ == "__main__":
    main()
