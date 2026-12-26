"""The dashboard: recordings, background jobs, reports and the web server."""

import json
import math
import os
import re
import socket
import time

import pytest
from fastapi.testclient import TestClient

from apex import recording, runner
from apex.dashboard import catalogue, report, server, store
from apex.dashboard.jobs import Jobs

CASES = {"road": ("curves", 0, "traffic", "normal"),
         "junction": ("right_turn", 0, "careful", "normal"),
         "parking": ("angled_bay", 0, "planner", "normal")}


@pytest.fixture(scope="module")
def results(tmp_path_factory):
    """A results folder with one run of every kind."""
    folder = tmp_path_factory.mktemp("results")
    for kind, case in CASES.items():
        catalogue.run_and_save(folder, kind, *case)
    return folder


@pytest.fixture
def client(results, monkeypatch):
    monkeypatch.setattr(runner, "RESULTS", results)
    jobs = Jobs(workers=1)
    with TestClient(server.create_app(jobs), base_url="http://localhost") as client:
        yield client


def finished(client, response, seconds=90):
    """Wait for the job that a request started."""
    assert response.status_code == 202, response.text
    job = response.json()
    until = time.time() + seconds
    while job["status"] == "running":
        assert time.time() < until, "the job took too long"
        time.sleep(0.1)
        job = client.get(f"/api/jobs/{job['id']}").json()
    return job


# --- Recordings -------------------------------------------------------------------------

@pytest.mark.parametrize("kind", CASES)
def test_recording_is_complete_and_matches_the_telemetry(results, kind):
    (folder,) = (path.parent for path in results.glob("*/summary.json")
                 if json.loads(path.read_text(encoding="utf-8"))["kind"] == kind)
    summary, playback = (json.loads((folder / f"{name}.json").read_text(encoding="utf-8"))
                         for name in ("summary", "playback"))
    steps = len((folder / "telemetry.csv").read_text(encoding="utf-8").splitlines()) - 1
    for name in ("x", "y", "heading", "steering", "speed", "reason", "others", "seen"):
        assert len(playback[name]) == steps
    assert all(len(series["values"]) == steps
               for graph in playback["graphs"] for series in graph["series"])
    assert playback["scene"]["areas"] and playback["scene"]["lines"]
    travelled = sum(math.hypot(b - a, d - c) for a, b, c, d in zip(
        playback["x"], playback["x"][1:], playback["y"], playback["y"][1:]))
    speeds = [abs(v) for v in playback["speed"]]
    assert travelled == pytest.approx(sum(speeds) * playback["step"], rel=0.05)

    assert summary["passed"] and summary["seed"] == 0
    assert all(m["passed"] in (True, None) for m in summary["measures"])
    assert {m["passed"] for m in summary["measures"]} == {True, None}
    assert summary["command"].startswith("python -m apex ") and "--seed 0" in summary["command"]


def test_every_check_and_metric_has_a_name_people_can_read():
    from apex import evaluation as road
    from apex.junction import evaluation as junction
    from apex.parking import evaluation as parking
    known = {name for limits in (road, junction, parking)
             for name in (*limits.AT_MOST, *limits.AT_LEAST)}
    assert known | {"completed", "parked", *road.SEEN_AT_MOST, *road.SEEN_AT_LEAST} <= set(
        recording.METRICS)


# --- Jobs (these functions run in another process) --------------------------------------

def double(value):
    return 2 * value


def wait_and_return(value):
    time.sleep(0.3)
    return value


def complain(value):
    raise ValueError(f"cannot do {value}")


def vanish(value):
    os._exit(1)


def settle(job, seconds=60):
    until = time.time() + seconds
    while job.status == "running" and time.time() < until:
        time.sleep(0.05)
    return job


def test_jobs_return_results_in_order_and_survive_problems():
    jobs = Jobs(workers=2)
    try:
        seen = []
        job = settle(jobs.start(double, [(i,) for i in range(5)], lambda r: seen.append(r) or "id"))
        assert (job.status, job.done, job.result, seen) == ("finished", 5, "id", [[0, 2, 4, 6, 8]])
        job = settle(jobs.start(complain, [("this",)], str))
        assert job.status == "failed" and job.error == "ValueError: cannot do this"
        job = settle(jobs.start(vanish, [(1,)], str))
        assert job.status == "failed" and "stopped unexpectedly" in job.error
        assert settle(jobs.start(double, [(4,)], str)).result == "[8]"  # it works again
    finally:
        jobs.close()


def test_a_job_can_be_cancelled():
    jobs = Jobs(workers=1)
    try:
        job = jobs.start(wait_and_return, [(i,) for i in range(40)], str)
        jobs.cancel(job.id)
        assert settle(job).status == "cancelled" and job.done < 40 and job.result is None
    finally:
        jobs.close()


# --- Server -----------------------------------------------------------------------------

def test_catalogue_offers_everything(client):
    kinds = {kind["id"]: kind for kind in client.get("/api/catalogue").json()}
    assert {len(kinds[id]["scenarios"]) for id in ("road", "junction", "parking")} == {10, 7, 5}
    # The drivers offered here must be exactly the ones that exist.
    from apex.junction.driving import DRIVERS as junction
    from apex.parking.simulation import DRIVERS as parking
    for id, drivers in (("road", runner.DRIVERS), ("junction", junction), ("parking", parking)):
        assert {driver["id"] for driver in kinds[id]["drivers"]} == set(drivers)


def test_run_from_the_page_is_the_same_as_from_the_terminal(client):
    job = finished(client, client.post("/api/runs", json={
        "kind": "road", "scenario": "hill", "driver": "baseline", "sensors": "poor-raw",
        "seed": 3}))
    assert job["status"] == "finished", job["error"]
    assert job["result"] == "hill_baseline_poor-raw_seed3"
    run = client.get(f"/api/runs/{job['result']}").json()
    assert run["command"].endswith("hill --seed 3 --driver baseline --sensors poor --raw")
    saved = json.loads((runner.RESULTS / job["result"] / "run.json").read_text(encoding="utf-8"))
    from apex.scenario import load_scenario
    expected = runner.execute(load_scenario("hill"), 3, "baseline", "poor", tracking=False)
    assert saved["fingerprint"] == runner.fingerprint(expected)
    assert client.get("/api/runs").json()[0]["id"] == job["result"]  # the newest comes first


def test_reports_and_data_can_be_saved(client):
    id = "junction_right_turn_careful_normal_seed0"
    page = client.get(f"/api/runs/{id}/report.html?download=true")
    assert page.headers["content-disposition"] == f'attachment; filename="report_{id}.html"'
    assert "python -m apex junction right_turn --seed 0" in page.text
    assert "data:image/png;base64," in page.text and "Simulation only" in page.text
    assert not re.search(r'(src|href)="(?!data:)', page.text)  # it needs no other files
    data = client.get(f"/api/runs/{id}/telemetry.csv")
    assert data.text.startswith("time,x,y,heading,speed")
    assert len(client.get(f"/api/runs/{id}/playback").json()["x"]) > 100


def test_evaluation_compares_drivers(client):
    job = finished(client, client.post("/api/evaluations", json={
        "kind": "parking", "scenarios": ["reverse_bay"], "drivers": ["planner", "direct"],
        "sensors": "ideal", "seeds": 2, "first_seed": 0}))
    assert job["status"] == "finished" and job["done"] == job["total"] == 4, job["error"]
    evaluation = client.get(f"/api/evaluations/{job['result']}").json()
    ours, direct = evaluation["table"]
    assert (ours["driver"], ours["passed"], ours["runs"], ours["crashes"]) == ("planner", 2, 2, 0)
    assert (direct["driver"], direct["passed"], direct["crashes"]) == ("direct", 0, 2)
    assert [failure["seed"] for failure in evaluation["failures"]] == [0, 1]
    assert "Parked in the bay" in evaluation["failures"][0]["missed"]
    (listed,) = client.get("/api/evaluations").json()
    assert listed["id"] == job["result"] and "failures" not in listed
    page = client.get(f"/api/evaluations/{job['result']}/report.html").text
    assert "2/2" in page and "0/2 (2 crashed)" in page
    assert client.get(f"/api/evaluations/{job['result']}/runs.csv").text.count("\n") == 5


@pytest.mark.parametrize("change, status, words", [
    ({"scenario": "moon"}, 400, "Unknown scenario"),
    ({"driver": "autopilot"}, 400, "Unknown driver"),
    ({"sensors": "perfect"}, 400, "Unknown sensors"),
    ({"kind": "boat"}, 400, "Unknown kind"),
    ({"seed": -1}, 422, "greater than or equal"),
    ({"scenario": "../../secret"}, 422, "match pattern"),
])
def test_wrong_choices_are_explained(client, change, status, words):
    good = {"kind": "road", "scenario": "hill", "driver": "traffic", "sensors": "normal", "seed": 0}
    answer = client.post("/api/runs", json=good | change)
    assert answer.status_code == status and words in answer.text


def test_too_large_an_evaluation_is_refused(client):
    names = [s["id"] for s in client.get("/api/catalogue").json()[0]["scenarios"]]
    answer = client.post("/api/evaluations", json={
        "kind": "road", "scenarios": names, "drivers": ["traffic", "none"], "sensors": "normal",
        "seeds": 200, "first_seed": 0})
    assert answer.status_code == 400 and "4000 runs" in answer.text


@pytest.mark.parametrize("id", ["nothing", "..", "%2e%2e%2fconfigs", "..%5c..%5csecret", "a%00b"])
def test_only_saved_runs_can_be_read(client, id):
    for path in (f"runs/{id}", f"runs/{id}/playback", f"runs/{id}/report.html",
                 f"evaluations/{id}", f"evaluations/{id}/runs.csv"):
        assert client.get(f"/api/{path}").status_code == 404
    with pytest.raises(store.NotFound):
        store.run_folder("../results")


def test_other_web_sites_cannot_use_the_server(client):
    assert client.get("/api/runs", headers={"Host": "evil.example"}).status_code == 400
    # A form on another site can only send plain text or form data, never JSON.
    body = '{"kind":"road","scenario":"hill","driver":"none","sensors":"ideal","seed":0}'
    for type in ("text/plain", "application/x-www-form-urlencoded"):
        answer = client.post("/api/runs", content=body, headers={"Content-Type": type})
        assert answer.status_code == 422
    answer = client.options("/api/runs", headers={
        "Origin": "http://evil.example", "Access-Control-Request-Method": "POST"})
    assert "access-control-allow-origin" not in answer.headers


def test_page_and_scripts_are_served(client):
    assert "APEX Autonomous" in client.get("/").text
    for name in ("app.js", "page.js", "charts.js", "playback.js"):
        script = client.get(f"/{name}")
        assert script.headers["content-type"].startswith("text/javascript")
        assert script.headers["cache-control"] == "no-cache"
        assert "http://" not in script.text.replace("http://www.w3.org/2000/svg", "")
        assert "https://" not in script.text and "innerHTML" not in script.text


def test_a_half_written_run_does_not_break_the_list(client):
    broken = runner.RESULTS / "broken"
    broken.mkdir()
    (broken / "summary.json").write_text('{"id": "bro', encoding="utf-8")
    ids = [run["id"] for run in client.get("/api/runs").json()]
    assert "broken" not in ids and len(ids) >= 3


def test_report_shows_text_as_text(results):
    folder = results / "curves_traffic_normal_seed0"
    summary = json.loads((folder / "summary.json").read_text(encoding="utf-8"))
    page = report.run_report(summary | {"description": "<script>alert(1)</script>"},
                             folder / "plot.png")
    assert "<script>" not in page and "&lt;script&gt;" in page


def test_a_busy_port_is_explained():
    with socket.socket() as taken:
        taken.bind((server.HOST, 0))
        taken.listen()
        port = taken.getsockname()[1]
        with pytest.raises(ValueError, match=f"already in use.*--port {port + 1}"):
            server.serve(port, open_browser=False)
