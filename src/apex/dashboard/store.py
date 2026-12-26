"""Finds and reads what earlier runs and evaluations saved in the results folder."""

from __future__ import annotations

import json
import re
from collections import Counter
from datetime import datetime
from pathlib import Path

from apex import runner
from apex.batch import write_csv
from apex.recording import METRICS

SAFE_NAME = re.compile(r"[A-Za-z0-9_-]{1,120}")


class NotFound(ValueError):
    """There is no such run or evaluation."""


def run_folder(id: str) -> Path:
    """The folder of a run. The id comes from the browser, so do not trust it."""
    folder = runner.RESULTS / id
    if not SAFE_NAME.fullmatch(id) or not (folder / "summary.json").is_file():
        raise NotFound(f"There is no saved run {id!r}")
    return folder


def _read(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def _newest_first(items: list[dict]) -> list[dict]:
    return sorted(items, key=lambda item: item["created"], reverse=True)


def runs() -> list[dict]:
    found = []
    for path in runner.RESULTS.glob("*/summary.json"):
        try:
            found.append(_read(path))
        except (OSError, json.JSONDecodeError):
            pass  # being written at this very moment
    return _newest_first(found)


def summary(id: str) -> dict:
    return _read(run_folder(id) / "summary.json")


def _evaluations() -> Path:
    return runner.RESULTS / "evaluations"


def evaluation_file(id: str, suffix: str = ".json") -> Path:
    path = _evaluations() / f"{id}{suffix}"
    if not SAFE_NAME.fullmatch(id) or not path.is_file():
        raise NotFound(f"There is no saved evaluation {id!r}")
    return path


def evaluation(id: str) -> dict:
    return _read(evaluation_file(id))


def evaluations() -> list[dict]:
    """All evaluations, without their long lists of failures."""
    found = [_read(path) for path in _evaluations().glob("*.json")]
    return _newest_first([{k: v for k, v in e.items() if k != "failures"} for e in found])


def save_evaluation(request: dict, records: list[dict]) -> str:
    """Count the results of every driver in every scenario and save them."""
    created = datetime.now().astimezone()
    id = f"{created:%Y%m%d-%H%M%S-%f}"[:19] + f"_{request['kind']}"
    table = []
    for scenario in request["scenarios"]:
        for driver in request["drivers"]:
            own = [r for r in records if r["scenario"] == scenario and r["driver"] == driver]
            outcomes = Counter(record["outcome"] for record in own)
            table.append({"scenario": scenario, "driver": driver, "runs": len(own),
                          "passed": sum(record["passed"] for record in own),
                          "crashes": outcomes["collision"]})
    failures = [{name: record[name] for name in
                 ("scenario", "driver", "sensors", "seed", "outcome")}
                | {"missed": [METRICS[check][0] for check in record["failed_checks"].split()]}
                for record in records if not record["passed"]]
    _evaluations().mkdir(parents=True, exist_ok=True)
    write_csv(records, _evaluations() / f"{id}.csv")
    (_evaluations() / f"{id}.json").write_text(json.dumps(
        request | {"id": id, "created": created.isoformat(timespec="seconds"), "table": table,
                   "failures": failures}, indent=1), encoding="utf-8")
    return id
