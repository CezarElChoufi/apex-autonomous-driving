"""Run many cases at the same time and report on them. Shared by the evaluation commands."""

from __future__ import annotations

import csv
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
