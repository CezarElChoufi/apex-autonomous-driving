"""Run many cases at the same time and report on them. Shared by the evaluation commands."""

from __future__ import annotations

import csv
import hashlib
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

FAILURES_SHOWN = 5


def run_cases(function, cases: list, workers: int, per_scenario: int, print_row) -> list[dict]:
    """Spread the cases over processes. `print_row` gets each scenario's records when ready."""
    records = []
    with ProcessPoolExecutor(workers) as pool:
        for record in pool.map(function, cases, chunksize=2):
            records.append(record)
            if len(records) % per_scenario == 0:
                print_row(records[-per_scenario:])
    return records


class Diary:
    """Keeps every finished case of a long evaluation, so that it can continue after a break.

    Failed cases are kept like the others: continuing is not a second chance. If the software
    or the network has changed, the old entries do not count and everything is run again.
    """

    def __init__(self, path: Path, files: list[Path]):
        self.path = path
        self.version = hashlib.sha256(b"".join(file.read_bytes() for file in files)).hexdigest()
        self.finished: dict[str, dict] = {}
        lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
        for line in lines:
            try:
                entry = json.loads(line)
            except ValueError:
                continue  # the last line, if the computer was switched off while writing it
            if entry["version"] == self.version:
                self.finished[entry["case"]] = entry["record"]

    def add(self, case: str, record: dict) -> None:
        self.finished[case] = record
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write("\n" + json.dumps({"version": self.version, "case": case,
                                          "record": record}, default=lambda v: v.item()))


def run_with_diary(function, cases: dict[str, tuple], diary: Diary) -> list[dict]:
    """Like `run_cases`, for evaluations that take an hour. The cases have names.

    One case at a time and without a process pool, which would not stop at Ctrl+C: it would
    go on with the next case.
    """
    left = {name: case for name, case in cases.items() if name not in diary.finished}
    if len(left) < len(cases):
        print(f"{len(cases) - len(left)} of {len(cases)} were finished earlier. Continuing.")
    started = time.perf_counter()
    for done, (name, case) in enumerate(left.items(), 1):
        record = function(case)
        diary.add(name, record)
        minutes = (time.perf_counter() - started) / done * (len(left) - done) / 60
        print(f"  {len(cases) - len(left) + done:>3} of {len(cases)}  {name:<14}"
              f"{'pass' if record['passed'] else 'FAIL'}   about {minutes:.0f} min left",
              flush=True)
    return [diary.finished[name] for name in cases]


def write_csv(records: list[dict], path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for record in records for key in record))
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(records)


def print_failures(records: list[dict], command) -> int:
    """List the first failures, with the command that shows each one. Returns how many."""
    failures = [record for record in records if not record["passed"]]
    for record in failures[:FAILURES_SHOWN]:
        print(f"Failed: {record['outcome']}; {record['failed_checks'].replace(' ', ', ')}\n"
              f"  watch it: python -m apex {command(record)} --window")
    if len(failures) > FAILURES_SHOWN:
        print(f"...and {len(failures) - FAILURES_SHOWN} more, listed in the results file")
    return len(failures)
