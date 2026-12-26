"""The web server behind the dashboard. It only listens to this computer."""

from __future__ import annotations

import mimetypes
import socket
import threading
import webbrowser
from contextlib import asynccontextmanager
from functools import partial
from pathlib import Path

import uvicorn
from fastapi import FastAPI, Request
from fastapi.responses import FileResponse, HTMLResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from starlette.middleware.trustedhost import TrustedHostMiddleware

from apex import runner
from apex.dashboard import catalogue, report, store
from apex.dashboard.jobs import Jobs

HOST = "127.0.0.1"  # never reachable from other computers
STATIC = Path(__file__).parent / "static"
MOST_RUNS = 3000  # in one evaluation

# Some Windows computers are set up to call .js files plain text, and browsers refuse those.
mimetypes.add_type("text/javascript", ".js")

Name = Field(pattern=r"^[a-z0-9_-]{1,40}$")
Seed = Field(ge=0, le=1_000_000)


class RunRequest(BaseModel):
    kind: str = Name
    scenario: str = Name
    driver: str = Name
    sensors: str = Name
    seed: int = Seed
    window: bool = False  # show it live as well, where that is possible


class EvaluationRequest(BaseModel):
    kind: str = Name
    scenarios: list[str] = Field(min_length=1, max_length=50)
    drivers: list[str] = Field(min_length=1, max_length=10)
    sensors: str = Name
    seeds: int = Field(ge=1, le=200)
    first_seed: int = Seed


def create_app(jobs: Jobs | None = None) -> FastAPI:
    jobs = jobs or Jobs()

    @asynccontextmanager
    async def lifespan(_app):
        yield
        jobs.close()

    app = FastAPI(title="APEX Autonomous", lifespan=lifespan, docs_url=None, redoc_url=None)
    # Other web sites must not be able to reach this server through the user's browser.
    app.add_middleware(TrustedHostMiddleware, allowed_hosts=[HOST, "localhost"])

    @app.middleware("http")
    async def always_fresh(request: Request, call_next):
        response = await call_next(request)
        response.headers["Cache-Control"] = "no-cache"  # so an update of the code shows at once
        return response

    @app.exception_handler(ValueError)
    async def explain(_request: Request, error: ValueError):
        missing = isinstance(error, store.NotFound)
        return JSONResponse({"detail": str(error)}, status_code=404 if missing else 400)

    @app.get("/api/catalogue")
    def get_catalogue() -> list[dict]:
        return catalogue.describe()

    @app.post("/api/runs", status_code=202)
    def start_run(request: RunRequest) -> dict:
        case = (request.scenario, request.seed, request.driver, request.sensors)
        catalogue.find(request.kind).case(*case)  # complain now if something is wrong
        return jobs.start(
            catalogue.run_and_save, [(runner.RESULTS, request.kind, *case, request.window)],
            finish=lambda results: results[0]).describe()

    @app.post("/api/evaluations", status_code=202)
    def start_evaluation(request: EvaluationRequest) -> dict:
        kind = catalogue.find(request.kind)
        scenarios, drivers = (list(dict.fromkeys(names))
                              for names in (request.scenarios, request.drivers))
        seeds = range(request.first_seed, request.first_seed + request.seeds)
        cases = [(request.kind, scenario, seed, driver, request.sensors)
                 for scenario in scenarios for driver in drivers for seed in seeds]
        if len(cases) > MOST_RUNS:
            raise ValueError(f"That would be {len(cases)} runs. The most is {MOST_RUNS}.")
        for scenario in scenarios:
            for driver in drivers:
                kind.case(scenario, 0, driver, request.sensors)
        settings = request.model_dump() | {"scenarios": scenarios, "drivers": drivers}
        return jobs.start(catalogue.summarise, cases, partial(store.save_evaluation, settings),
                          pool="evaluation").describe()

    def job(id: int):
        if id not in jobs.jobs:
            raise store.NotFound("This job is no longer known. Was the dashboard restarted?")
        return jobs.jobs[id]

    @app.get("/api/jobs/{id}")
    def get_job(id: int) -> dict:
        return job(id).describe()

    @app.delete("/api/jobs/{id}")
    def cancel_job(id: int) -> dict:
        jobs.cancel(job(id).id)
        return job(id).describe()

    @app.get("/api/runs")
    def get_runs() -> list[dict]:
        return store.runs()

    @app.get("/api/runs/{id}")
    def get_run(id: str) -> dict:
        return store.summary(id)

    @app.get("/api/runs/{id}/playback")
    def get_playback(id: str):
        return FileResponse(store.run_folder(id) / "playback.json", media_type="application/json")

    @app.get("/api/runs/{id}/telemetry.csv")
    def get_telemetry(id: str):
        return FileResponse(store.run_folder(id) / "telemetry.csv", filename=f"{id}.csv")

    @app.get("/api/runs/{id}/report.html")
    def get_run_report(id: str, download: bool = False):
        page = report.run_report(store.summary(id), store.run_folder(id) / "plot.png")
        return _page(page, f"report_{id}.html" if download else None)

    @app.get("/api/evaluations")
    def get_evaluations() -> list[dict]:
        return store.evaluations()

    @app.get("/api/evaluations/{id}")
    def get_evaluation(id: str) -> dict:
        return store.evaluation(id)

    @app.get("/api/evaluations/{id}/runs.csv")
    def get_evaluation_csv(id: str):
        return FileResponse(store.evaluation_file(id, ".csv"), filename=f"evaluation_{id}.csv")

    @app.get("/api/evaluations/{id}/report.html")
    def get_evaluation_report(id: str, download: bool = False):
        page = report.evaluation_report(store.evaluation(id))
        return _page(page, f"evaluation_{id}.html" if download else None)

    app.mount("/", StaticFiles(directory=STATIC, html=True))
    return app


def _page(html: str, download_as: str | None) -> HTMLResponse:
    if download_as is None:
        return HTMLResponse(html)
    return HTMLResponse(html, headers={
        "Content-Disposition": f'attachment; filename="{download_as}"'})


def serve(port: int, open_browser: bool) -> int:
    with socket.socket() as probe:
        if probe.connect_ex((HOST, port)) == 0:
            raise ValueError(f"Port {port} is already in use. Is the dashboard already running? "
                             f"Otherwise try: python -m apex dashboard --port {port + 1}")
    address = f"http://{HOST}:{port}"
    print(f"=== APEX DASHBOARD: {address} ===")
    print("Keep this window open. Press Ctrl+C here to stop.")
    if open_browser:
        threading.Timer(1.5, webbrowser.open, [address]).start()
    uvicorn.run(create_app(), host=HOST, port=port, log_level="warning")
    print("Dashboard stopped.")
    return 0
