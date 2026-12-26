"""Runs simulations in other processes, so that the page keeps responding meanwhile."""

from __future__ import annotations

import multiprocessing
import os
import signal
import threading
import traceback
from collections.abc import Callable
from concurrent.futures import CancelledError, Future, ProcessPoolExecutor, as_completed
from concurrent.futures.process import BrokenProcessPool
from dataclasses import dataclass, field
from itertools import count

from apex.window import WindowClosed

REMEMBERED = 50  # finished jobs


@dataclass
class Job:
    id: int
    total: int
    done: int = 0
    status: str = "running"  # then "finished", "failed" or "cancelled"
    result: str | None = None  # the id of what was saved
    error: str | None = None
    futures: list[Future] = field(default_factory=list, repr=False)

    def describe(self) -> dict:
        return {name: getattr(self, name)
                for name in ("id", "total", "done", "status", "result", "error")}


class Jobs:
    """Single runs have their own process, so they never wait for a long evaluation."""

    def __init__(self, workers: int | None = None):
        self.workers = workers or max(1, (os.cpu_count() or 2) // 2)
        self.pools: dict[str, ProcessPoolExecutor] = {}
        self.jobs: dict[int, Job] = {}
        self.numbers = count(1)
        self.lock = threading.Lock()

    def start(self, function: Callable, cases: list[tuple], finish: Callable[[list], str],
              pool: str = "run") -> Job:
        """Call the function for every case. `finish` saves the results and returns an id."""
        with self.lock:
            job = Job(next(self.numbers), len(cases))
            self.jobs[job.id] = job
            for old in [j.id for j in self.jobs.values() if j.status != "running"][:-REMEMBERED]:
                del self.jobs[old]
            if pool not in self.pools:
                # "spawn" starts clean processes, on every system the way Windows does it.
                self.pools[pool] = ProcessPoolExecutor(
                    1 if pool == "run" else self.workers, multiprocessing.get_context("spawn"),
                    # Ctrl+C is for the server. It will tell these processes to stop.
                    initializer=signal.signal, initargs=(signal.SIGINT, signal.SIG_IGN))
            job.futures = [self.pools[pool].submit(function, *case) for case in cases]
        threading.Thread(target=self._follow, args=(job, finish, pool), daemon=True).start()
        return job

    def _follow(self, job: Job, finish: Callable[[list], str], pool: str) -> None:
        try:
            for future in as_completed(job.futures):
                future.result()
                job.done += 1
            job.result = finish([future.result() for future in job.futures])
            job.status = "finished"
        except CancelledError:
            job.status = "cancelled"
        except BrokenProcessPool:
            with self.lock:
                self.pools.pop(pool, None)  # the next job gets a fresh one
            job.error, job.status = "The simulation process stopped unexpectedly.", "failed"
        except WindowClosed:
            job.error, job.status = "The window was closed before the end.", "failed"
        except Exception as error:  # whatever went wrong belongs on the page, not in a thread
            traceback.print_exc()
            self._cancel_waiting(job)
            job.error, job.status = f"{type(error).__name__}: {error}", "failed"

    @staticmethod
    def _cancel_waiting(job: Job) -> None:
        for future in job.futures:
            future.cancel()

    def cancel(self, id: int) -> None:
        """Stop a job. Runs that are already being computed finish first."""
        self._cancel_waiting(self.jobs[id])

    def close(self) -> None:
        for pool in self.pools.values():
            pool.shutdown(wait=False, cancel_futures=True)
