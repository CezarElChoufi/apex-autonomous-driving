"""Reports as single web pages without any links to other files: easy to keep, send or print."""

from __future__ import annotations

import base64
from html import escape
from pathlib import Path

from apex.dashboard import catalogue

STYLE = """
body { font: 15px/1.5 system-ui, sans-serif; color: #191919; max-width: 900px;
       margin: 40px auto; padding: 0 20px; }
h1 { font-size: 26px; margin-bottom: 4px; } h2 { font-size: 18px; margin-top: 32px; }
.muted { color: #666; } img { width: 100%; }
table { border-collapse: collapse; width: 100%; } .number { text-align: right; }
th, td { text-align: left; padding: 6px 10px; border-bottom: 1px solid #e7e7e7; }
code { background: #f3f3f3; padding: 8px 10px; display: block; border-radius: 6px;
       overflow-wrap: anywhere; }
"""
NOTE = ("Simulation only. The limits are engineering targets of this student project, not a "
        "safety standard, and passing them says nothing about real roads.")


def _page(title: str, *parts: str) -> str:
    return (f'<!doctype html><html lang="en"><head><meta charset="utf-8"><title>{escape(title)}'
            f"</title><style>{STYLE}</style></head><body><h1>{escape(title)}</h1>"
            + "".join(parts) + f'<p class="muted">{NOTE}</p></body></html>')


def _table(titles: list[str], rows: list[list[str]], numbers_from: int = 1) -> str:
    def cells(tag: str, texts: list[str]) -> str:
        return "".join(
            f'<{tag}{" class=number" if i >= numbers_from else ""}>{escape(text)}</{tag}>'
            for i, text in enumerate(texts))

    return (f"<table><thead><tr>{cells('th', titles)}</tr></thead><tbody>"
            + "".join(f"<tr>{cells('td', row)}</tr>" for row in rows) + "</tbody></table>")


def _when(item: dict) -> str:
    return item["created"].replace("T", " ")[:16]


def _verdict(passed: bool | None) -> str:
    return "" if passed is None else "✓ passed" if passed else "✕ failed"


def run_report(summary: dict, picture: Path) -> str:
    kind = catalogue.find(summary["kind"])
    settings = [
        ["Kind", kind.label],
        ["Scenario", f"{summary['scenario']}: {summary['description']}"],
        ["Driver", f"{summary['driver']}: {kind.drivers.get(summary['driver'], '')}"],
        ["Sensors", kind.sensors.get(summary["sensors"], summary["sensors"])],
        ["Random seed", str(summary["seed"])],
        ["Outcome", summary["outcome"]],
    ]
    measures = [[m["label"], "yes" if m["value"] is None and m["passed"] else
                 "no" if m["value"] is None else f"{m['value']:.{m['decimals']}f} {m['unit']}",
                 "" if m["limit"] is None else
                 f"{m['bound']} {m['limit']:.{m['decimals']}f} {m['unit']}",
                 _verdict(m["passed"])] for m in summary["measures"]]
    image = base64.b64encode(picture.read_bytes()).decode()
    return _page(
        f"Run report: {summary['scenario']} {_verdict(summary['passed'])}",
        f'<p class="muted">APEX Autonomous, {_when(summary)}</p>',
        _table(["Setting", "Choice"], settings, numbers_from=9),
        "<h2>Results</h2>", _table(["Measure", "Result", "Limit", ""], measures),
        "<h2>What happened</h2>",
        f'<img alt="Graphs of the run" src="data:image/png;base64,{image}">',
        "<h2>Repeat this run</h2><p>The same command gives the same run, to the millimetre.</p>",
        f"<code>{escape(summary['command'])}</code>")


def evaluation_report(evaluation: dict) -> str:
    kind = catalogue.find(evaluation["kind"])
    drivers, scenarios = evaluation["drivers"], evaluation["scenarios"]
    cells = {(row["scenario"], row["driver"]): row for row in evaluation["table"]}

    def totals(rows: list[dict]) -> str:
        passed, runs = (sum(row[name] for row in rows) for name in ("passed", "runs"))
        crashes = sum(row["crashes"] for row in rows)
        return f"{passed}/{runs}" + (f" ({crashes} crashed)" if crashes else "")

    rows = [[scenario, *(totals([cells[scenario, driver]]) for driver in drivers)]
            for scenario in scenarios]
    rows.append(["All together", *(totals([cells[scenario, driver] for scenario in scenarios])
                                   for driver in drivers)])
    last_seed = evaluation["first_seed"] + evaluation["seeds"] - 1
    failures = [[f["scenario"], f["driver"], str(f["seed"]), f["outcome"],
                 ", ".join(f["missed"])] for f in evaluation["failures"]]
    return _page(
        f"Evaluation report: {kind.label.lower()}",
        f'<p class="muted">APEX Autonomous, {_when(evaluation)}</p>',
        f"<p>Every driver drove every scenario with the same {evaluation['seeds']} random seeds "
        f"({evaluation['first_seed']} to {last_seed}). Sensors: "
        f"{escape(kind.sensors[evaluation['sensors']].lower())}.</p>",
        "<ul>" + "".join(f"<li><b>{escape(d)}</b>: {escape(kind.drivers[d])}</li>"
                         for d in drivers) + "</ul>",
        "<h2>Runs that met every limit</h2>", _table(["Scenario", *drivers], rows),
        f"<h2>All {len(failures)} failures</h2>",
        _table(["Scenario", "Driver", "Seed", "Outcome", "Limits not met"], failures,
               numbers_from=9) if failures else "<p>None.</p>")
