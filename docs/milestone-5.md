# Milestone 5: the dashboard

**Exit criterion:** a user can run a scenario, inspect its results, and reproduce tests
without editing core source files.

![Two drivers in the same traffic, side by side](images/dashboard.png)

Start it with:

```powershell
python -m apex dashboard
```

The browser opens at `http://127.0.0.1:8000`. Stop it with Ctrl+C in the terminal.

## What it can do

| Page | Purpose |
|---|---|
| **Drive** | Choose a scenario, driver, sensors and seed. Watch the run from above, check it against its limits, and read the graphs. |
| **Compare** | The same traffic with another driver, side by side, with both runs in every graph. |
| **Saved runs** | Every run so far, including those from the terminal. Tick two to compare them. |
| **Driver tests** | Repeat many scenarios with many random seeds for several drivers, and watch any failure with one click. |

Every run and test can be saved as a report: a single file that opens in any browser and
prints to PDF. The raw numbers can be saved as CSV. Each run also shows the terminal
command that repeats it.

It covers roads, junctions and parking. The camera pipeline of Milestone 3b still runs in
the terminal, because it needs the recorded footage.

## How it works

1. **The server** (`dashboard/server.py`) uses FastAPI. It checks each request, starts the
   simulation and hands out saved results. It has no driving code of its own, so a run
   from the page is identical to one from the terminal. A test compares the two.
2. **Background jobs** (`jobs.py`). Simulations run in other processes, so the page never
   freezes. Single runs have their own process and do not wait for a long test.
3. **One recording format** (`recording.py`). Roads, junctions and parking are simulated
   differently, but each run is saved with the same kind of description: shapes to draw,
   positions per step, and graphs. The page only has to know that one format.
4. **The page** (`dashboard/static/`) is plain HTML, CSS and JavaScript without any
   framework or build step. It draws only what was recorded and computes no results itself.

## Why it is only for this computer

The server listens to `127.0.0.1`, which other computers cannot reach. It has no login, so
it must not be opened to a network. Another web page in the same browser could still try
to use it, so it refuses requests under any other name and accepts only JSON, which other
sites cannot send. Names of runs are checked, so that nobody can read other files through
it. All of this is tested. The page loads nothing from the internet and works offline.

## What was checked

- 27 automated tests: recordings, jobs that fail, crash or get cancelled, reports, wrong
  input, and attempts to misuse the server.
- The page itself was operated in Chromium on Linux: run, play, compare, test and report,
  in light and dark mode and at the width of a phone.

## Known limits

- **The page has no automated tests** in this repository, only the server does.
- **Running the same settings again replaces the earlier run.** Driver tests are all kept.
- **Tests can take minutes.** Half of the processor cores are used, so that the computer
  stays usable.
- **Runs from before this milestone are not listed.** They lack the new recording. Running
  them again adds it.
