// The pages of the dashboard. The address after # says which one is shown.

import { Chart } from "./charts.js";
import { call, element, number, options, table, title, verdict, when, words } from "./page.js";
import { Player } from "./playback.js";

const page = document.getElementById("page");
const message = document.getElementById("message");
let kinds = [];
let open = []; // players and charts to close when leaving a page
let visit = 0; // counts page changes, so that late answers cannot overwrite a newer page

const kindOf = (id) => kinds.find((kind) => kind.id === id);
const labelOf = (choices, id) => choices.find((choice) => choice.id === id)?.label ?? id;
const firstWords = (label) => label.split(":")[0];

function complain(error) {
  message.textContent = error.message;
  message.hidden = false;
  message.scrollIntoView({ block: "nearest" });
}

// Wait for a job, telling `progress(job)` how it goes. Returns the id of the result.
async function follow(job, progress = () => {}) {
  while (job.status === "running") {
    progress(job);
    await new Promise((resolve) => setTimeout(resolve, 400));
    job = await call(`jobs/${job.id}`);
  }
  if (job.status !== "finished") throw new Error(job.error || "This was cancelled.");
  return job.result;
}

// Do something slow after a click: disable the button, show what is happening, report errors.
async function busy(button, text, work) {
  const before = button.textContent;
  message.hidden = true;
  button.disabled = true;
  button.classList.add("busy");
  button.textContent = text;
  try {
    await work();
  } catch (error) {
    complain(error);
  } finally {
    button.disabled = false;
    button.classList.remove("busy");
    button.textContent = before;
  }
}

async function startRun(settings) {
  return follow(await call("runs", { body: settings }));
}

// --- Drive ---------------------------------------------------------------------------------

const chosen = { kind: "junction", scenario: "roundabout", driver: "careful", sensors: "normal",
                 seed: 0, window: false };

function driveForm() {
  const kind = element("select", {}, options(kinds, chosen.kind));
  const scenario = element("select"), driver = element("select"), sensors = element("select");
  const about = element("span", { class: "hint" });
  const seed = element("input", { type: "number", min: 0, max: 1000000, value: chosen.seed,
                                  required: true });
  const start = element("button", { class: "main" }, "Start the run");
  const live = element("input", { type: "checkbox", checked: chosen.window });
  const liveRow = element("label", { class: "tick" }, live, element("span", {},
    "Watch it live in a 3D window. It opens on this computer and runs at normal speed."));
  const describe = () => {
    about.textContent = labelOf(kindOf(kind.value).scenarios, scenario.value);
  };
  const fill = () => {
    const { scenarios, drivers, sensors: qualities, window: canWatch } = kindOf(kind.value);
    liveRow.hidden = !canWatch;
    scenario.replaceChildren(...options(
      scenarios.map(({ id }) => ({ id, label: title(id) })), chosen.scenario));
    driver.replaceChildren(...options(drivers, chosen.driver));
    sensors.replaceChildren(...options(qualities, chosen.sensors));
    describe();
  };
  kind.addEventListener("change", fill);
  scenario.addEventListener("change", describe);
  fill();
  return element("form", { class: "panel", onsubmit: (event) => {
    event.preventDefault();
    Object.assign(chosen, { kind: kind.value, scenario: scenario.value, driver: driver.value,
                            sensors: sensors.value, seed: Number(seed.value),
                            window: live.checked && !liveRow.hidden });
    busy(start, chosen.window ? "Driving in the 3D window…" : "Computing the run…", async () => {
      const id = await startRun(chosen);
      if (location.hash === `#/run/${id}`) await route(); // the same run again
      else location.hash = `#/run/${id}`;
    });
  } },
    element("h2", { style: "margin:0" }, "Choose a run"),
    element("label", {}, "What to test", kind),
    element("label", {}, "Scenario", scenario, about),
    element("label", {}, "Driver", driver),
    element("label", {}, "Sensors", sensors),
    element("label", {}, "Random seed", element("div", { class: "row" },
      element("div", { style: "flex:1" }, seed),
      element("button", { type: "button", onclick: () => {
        seed.value = Math.floor(Math.random() * 100000);
      } }, "Surprise me")),
      element("span", { class: "hint" }, "Decides the traffic and the starting position. The "
        + "same seed always gives the same run.")),
    liveRow, start);
}

async function drivePage(id) {
  const [summary, playback] = id
    ? await Promise.all([call(`runs/${id}`), call(`runs/${id}/playback`)]) : [];
  if (summary) for (const name in chosen) if (name in summary) chosen[name] = summary[name];
  return element("div", { class: "split" }, driveForm(), element("div", { class: "stack" },
    summary ? runView(summary, playback) : element("div", { class: "panel empty" },
      element("p", {}, "Choose a scenario and start a run. You can then watch it from above, "
        + "see the graphs, and compare it with another driver in the same traffic."),
      element("p", {}, "Computing a run usually takes a few seconds. Parking can take longer."))));
}

function players(recordings, titles, graphs) {
  const charts = graphs.map((graph) =>
    new Chart(graph, recordings[0].step, (step) => { player.pause(); player.show(step); }));
  const player = new Player(recordings, titles,
    (step) => charts.forEach((chart) => chart.mark(step)));
  open.push(player, ...charts);
  return [player, charts];
}

function chartsPanel(graphs, charts, step) {
  const every = Math.round(1 / step), rows = [];
  const count = Math.max(...graphs.flatMap((g) => g.series.map((s) => s.values.length)));
  for (let i = 0; i < count; i += every) {
    rows.push([number(i * step, 0), ...graphs.flatMap((g) => g.series.map((s) =>
      (s.values[i] == null ? "–" : number(s.values[i], 2))))]);
  }
  const titles = graphs.flatMap((g) => g.series.map((s) =>
    `${g.title.split(",")[0]}${g.series.length > 1 ? `, ${s.name}` : ""} (${g.unit})`));
  return element("section", { class: "panel" },
    element("h2", {}, "Graphs"),
    element("p", { class: "muted small" }, "Point at a graph to read values. Click to jump there."),
    element("div", { class: "charts" }, charts.map((chart) => chart.node)),
    element("details", { style: "margin-top:16px" },
      element("summary", {}, "Show the numbers as a table, one row per second"),
      table(["Time (s)", ...titles], rows, 0)));
}

function result(measure) {
  if (measure.value == null) return measure.passed ? "yes" : "no";
  return `${number(measure.value, measure.decimals)} ${measure.unit}`;
}

const limit = (m) => (m.limit == null ? "" : `${m.bound} ${number(m.limit, m.decimals)} ${m.unit}`);

function runTitle(summary) {
  const kind = kindOf(summary.kind);
  return element("div", {},
    element("div", { class: "row" }, element("h1", {}, title(summary.scenario)),
            verdict(summary.passed)),
    element("p", { class: "muted", style: "margin:4px 0 0" }, summary.description,
      ` · ${firstWords(labelOf(kind.drivers, summary.driver))} (${summary.driver})`
      + ` · ${summary.sensors} sensors · seed ${summary.seed}`));
}

function runView(summary, playback) {
  playback.outcome = summary.outcome;
  const [player, charts] = players([playback], [], playback.graphs);
  const others = kindOf(summary.kind).drivers.filter(({ id }) => id !== summary.driver);
  const rival = element("select", { "aria-label": "Other driver" }, options(others));
  const compare = element("button", { type: "button", onclick: () =>
    busy(compare, "Computing…", async () => {
      const other = await startRun({ kind: summary.kind, scenario: summary.scenario,
        driver: rival.value, sensors: summary.sensors, seed: summary.seed });
      location.hash = `#/compare/${summary.id}/${other}`;
    }) }, "Compare");
  const files = `/api/runs/${summary.id}`;
  requestAnimationFrame(() => player.show(0));
  return [
    element("section", { class: "panel" }, runTitle(summary),
            element("div", { style: "margin-top:14px" }, player.node)),
    element("section", { class: "panel" }, element("h2", {}, "Results"),
      table(["Measure", "Result", "Limit", ""], summary.measures.map((m) =>
        [m.label, result(m), limit(m), verdict(m.passed)])),
      element("div", { class: "row", style: "margin-top:16px" },
        element("a", { class: "button", href: `${files}/report.html`, target: "_blank" }, "Open report"),
        element("a", { class: "button", href: `${files}/report.html?download=true` }, "Save report"),
        element("a", { class: "button", href: `${files}/telemetry.csv` }, "Save data (CSV)")),
      element("div", { class: "row", style: "margin-top:16px" },
        element("span", {}, "The same traffic with another driver:"),
        element("div", {}, rival), compare)),
    chartsPanel(playback.graphs, charts, playback.step),
    element("section", { class: "panel" }, element("h2", {}, "Repeat this run in the terminal"),
      element("code", {}, summary.command)),
  ];
}

// --- Compare -------------------------------------------------------------------------------

async function comparePage(...ids) {
  const [summaries, recordings] = await Promise.all([
    Promise.all(ids.map((id) => call(`runs/${id}`))),
    Promise.all(ids.map((id) => call(`runs/${id}/playback`)))]);
  const [a, b] = summaries;
  if (a.kind !== b.kind) throw new Error("Only two runs of the same kind can be compared.");
  recordings.forEach((data, i) => { data.outcome = summaries[i].outcome; });
  const differ = (name) => a[name] !== b[name];
  const names = summaries.map((s, i) => ["driver", "scenario", "sensors", "seed"].filter(differ)
    .map((name) => (name === "seed" ? `seed ${s.seed}` : words(String(s[name])))).join(", ")
    || `run ${i + 1}`);
  const graphs = recordings[0].graphs.flatMap((graph) => {
    const other = recordings[1].graphs.find((g) => g.id === graph.id);
    return other ? [{ ...graph, series: [graph, other].map((g, i) =>
      ({ name: names[i], values: g.series[0].values })) }] : [];
  });
  const [player, charts] = players(recordings, names, graphs);
  const measures = [...new Map(summaries.flatMap((s) => s.measures).map((m) => [m.name, m])).values()];
  const cell = (summary, name) => {
    const m = summary.measures.find((measure) => measure.name === name);
    if (!m) return "–";
    return element("span", { class: m.passed === false ? "failed" : "" },
      `${m.passed === false ? "✕ " : ""}${result(m)}`);
  };
  requestAnimationFrame(() => player.show(0));
  return element("div", { class: "stack" },
    element("section", { class: "panel" },
      element("div", { class: "row spread" }, element("h1", {},
        `${differ("scenario") ? "Two runs" : title(a.scenario)}: ${names[0]} and ${names[1]}`),
        element("div", { class: "row" }, ids.map((id, i) =>
          element("a", { class: "button", href: `#/run/${id}` }, `Only ${names[i]}`)))),
      element("p", { class: "muted" }, differ("scenario") || differ("seed")
        ? "These runs have different traffic or starting positions, so differences between them "
          + "are not only because of the driver."
        : "Both start in the same place and meet the same traffic."),
      player.node),
    element("section", { class: "panel" }, element("h2", {}, "Results"),
      table(["Measure", "Limit", ...names], [
        ["Outcome", "", ...summaries.map((s) => s.outcome)],
        ...measures.map((m) => [m.label, limit(m), cell(a, m.name), cell(b, m.name)]),
        ["Everything together", "", verdict(a.passed), verdict(b.passed)]])),
    chartsPanel(graphs, charts, recordings[0].step));
}

// --- Saved runs ----------------------------------------------------------------------------

async function runsPage() {
  const runs = await call("runs");
  const kind = element("select", {}, element("option", { value: "" }, "All"), options(kinds));
  const outcome = element("select", {}, ["All", "Passed", "Failed"].map((t) => element("option", {}, t)));
  const list = element("div"), picked = new Set();
  const compare = element("button", { type: "button", disabled: true, onclick: () => {
    location.hash = `#/compare/${[...picked].join("/")}`;
  } }, "Compare the two ticked runs");
  const show = () => {
    const shown = runs.filter((run) => (!kind.value || run.kind === kind.value)
      && (outcome.value === "All" || run.passed === (outcome.value === "Passed")));
    list.replaceChildren(shown.length ? table(
      ["", "Date", "Scenario", "Driver", "Sensors", "Seed", "Outcome", "", ""],
      shown.map((run) => {
        const tick = element("input", { type: "checkbox", checked: picked.has(run.id),
          "aria-label": `Compare ${run.scenario}, ${run.driver}, seed ${run.seed}`,
          onchange: () => {
            if (tick.checked) picked.add(run.id); else picked.delete(run.id);
            compare.disabled = picked.size !== 2;
          } });
        return [tick, when(run), title(run.scenario), run.driver, run.sensors, String(run.seed),
                run.outcome, verdict(run.passed),
                element("a", { class: "button", href: `#/run/${run.id}` }, "Watch")];
      })) : element("p", { class: "empty" }, "No saved runs match."));
  };
  kind.addEventListener("change", show);
  outcome.addEventListener("change", show);
  show();
  return element("div", { class: "stack" },
    element("section", { class: "panel" }, element("h1", {}, "Saved runs"),
      element("p", { class: "muted", style: "margin-top:4px" },
        "Runs from this page and from the terminal, newest first. Running the same settings "
        + "again replaces the earlier run."),
      element("div", { class: "row end", style: "margin-bottom:14px;max-width:760px" },
        element("label", {}, "Kind", kind), element("label", {}, "Result", outcome), compare),
      list));
}

// --- Driver tests --------------------------------------------------------------------------

function ticks(name, choices, picked) {
  return element("fieldset", {}, element("legend", {}, name), choices.map(({ id, label }) =>
    element("label", { class: "tick" }, element("input", { type: "checkbox", value: id,
      checked: picked.includes(id) }), element("span", {}, label))));
}

const ticked = (fieldset) => [...fieldset.querySelectorAll("input:checked")].map((box) => box.value);

async function testsPage(id) {
  const [earlier, evaluation] = await Promise.all([call("evaluations"),
                                                   id ? call(`evaluations/${id}`) : null]);
  return element("div", { class: "split" }, testForm(evaluation), element("div", { class: "stack" },
    evaluation ? evaluationView(evaluation) : element("section", { class: "panel" },
      element("h1", {}, "Driver tests"), element("p", { style: "margin-top:8px" },
        "One good run proves little. A test repeats every scenario with many random seeds, for "
        + "each driver you tick, and counts how often every limit was met."),
      element("p", { class: "muted" }, "Lower seeds were used while developing our drivers. Start at "
        + "200 or higher to judge them fairly.")),
    element("section", { class: "panel" }, element("h2", {}, "Earlier tests"),
      earlier.length ? table(["Date", "Kind", "Drivers", "Sensors", "Runs", "Passed", ""],
        earlier.map((e) => {
          const sum = (name) => e.table.reduce((total, row) => total + row[name], 0);
          return [when(e), kindOf(e.kind).label, e.drivers.join(", "), e.sensors,
                  String(sum("runs")), String(sum("passed")),
                  element("a", { class: "button", href: `#/test/${e.id}` }, "Open")];
        })) : element("p", { class: "muted" }, "None yet."))));
}

function testForm(evaluation) {
  const kind = element("select", {}, options(kinds, evaluation?.kind ?? chosen.kind));
  const lists = element("div", { style: "display:grid;gap:14px" });
  const sensors = element("select");
  const count = element("input", { type: "number", min: 1, max: 200, value: evaluation?.seeds ?? 10,
                                   required: true });
  const first = element("input", { type: "number", min: 0, max: 1000000, required: true,
                                   value: evaluation?.first_seed ?? 200 });
  const start = element("button", { class: "main" }, "Start the test");
  const bar = element("progress", { max: 1, value: 0 });
  const stop = element("button", { type: "button" }, "Stop");
  const state = element("div", { hidden: true }, bar,
    element("div", { class: "row spread", style: "margin-top:8px" },
      element("span", { class: "small", role: "status" }), stop));
  let scenarios, drivers;
  const fill = () => {
    const entry = kindOf(kind.value);
    const before = evaluation?.kind === kind.value ? evaluation : null; // offer the same again
    scenarios = ticks("Scenarios", entry.scenarios.map(({ id }) => ({ id, label: title(id) })),
                      before?.scenarios ?? entry.scenarios.map(({ id }) => id));
    drivers = ticks("Drivers", entry.drivers, before?.drivers ?? [entry.drivers[0].id]);
    lists.replaceChildren(scenarios, drivers);
    sensors.replaceChildren(...options(entry.sensors, before?.sensors));
  };
  kind.addEventListener("change", fill);
  fill();
  return element("form", { class: "panel", onsubmit: (event) => {
    event.preventDefault();
    const settings = { kind: kind.value, scenarios: ticked(scenarios), drivers: ticked(drivers),
      sensors: sensors.value, seeds: Number(count.value), first_seed: Number(first.value) };
    if (!settings.scenarios.length || !settings.drivers.length) {
      return complain(new Error("Tick at least one scenario and one driver."));
    }
    const here = visit;
    return busy(start, "Testing…", async () => {
      const job = await call("evaluations", { body: settings });
      const began = Date.now();
      stop.onclick = () => call(`jobs/${job.id}`, { method: "DELETE" }).catch(complain);
      state.hidden = false;
      try {
        const id = await follow(job, ({ done, total }) => {
          bar.max = total;
          bar.value = done;
          const left = done > 3 ? ((Date.now() - began) / done) * (total - done) / 1000 : null;
          state.querySelector("[role=status]").textContent = `${done} of ${total} runs`
            + (left == null ? "" : `, about ${left > 90 ? `${Math.round(left / 60)} min`
                                                        : `${Math.ceil(left)} s`} left`);
        });
        if (visit === here) location.hash = `#/test/${id}`;
      } finally {
        state.hidden = true;
      }
    });
  } },
    element("h2", { style: "margin:0" }, "Test drivers"),
    element("label", {}, "What to test", kind), lists,
    element("label", {}, "Sensors", sensors),
    element("div", { class: "row", style: "align-items:start" },
      element("label", {}, "Runs per scenario", count),
      element("label", {}, "First seed", first)),
    start, state);
}

function evaluationView(evaluation) {
  const kind = kindOf(evaluation.kind), files = `/api/evaluations/${evaluation.id}`;
  const cells = new Map(evaluation.table.map((row) => [`${row.scenario}/${row.driver}`, row]));
  const totals = evaluation.drivers.map((driver) => {
    const rows = evaluation.table.filter((row) => row.driver === driver);
    const sum = (name) => rows.reduce((total, row) => total + row[name], 0);
    return { driver, passed: sum("passed"), runs: sum("runs"), crashes: sum("crashes") };
  });
  const crashed = (count) => (count ? element("span", { class: "failed" }, ` ${count} crashed`) : "");
  const watch = (failure) => {
    const button = element("button", { type: "button", onclick: () =>
      busy(button, "Computing…", async () => {
        const id = await startRun({ kind: evaluation.kind, scenario: failure.scenario,
          driver: failure.driver, sensors: failure.sensors, seed: failure.seed });
        location.hash = `#/run/${id}`;
      }) }, "Watch");
    return button;
  };
  return [
    element("section", { class: "panel" }, element("h1", {}, `Test of ${when(evaluation)}`),
      element("p", { class: "muted", style: "margin-top:4px" }, `${kind.label}, `
        + `${evaluation.sensors} sensors, seeds ${evaluation.first_seed} to `
        + `${evaluation.first_seed + evaluation.seeds - 1}. A run passes when it meets every limit.`),
      element("div", { class: "bars", role: "list", "aria-label": "Share of runs passed" },
        totals.flatMap(({ driver, passed, runs, crashes }) => [
          element("span", { title: labelOf(kind.drivers, driver) }, driver),
          element("div", { class: "bar", role: "listitem", title: `${passed} of ${runs} runs` },
            element("i", { style: `width:${(72 * passed) / runs}%` }),
            element("span", {}, element("b", {}, `${Math.floor((100 * passed) / runs)}%`),
                    crashed(crashes)))])),
      element("div", { class: "row", style: "margin-top:18px" },
        element("a", { class: "button", href: `${files}/report.html`, target: "_blank" }, "Open report"),
        element("a", { class: "button", href: `${files}/report.html?download=true` }, "Save report"),
        element("a", { class: "button", href: `${files}/runs.csv` }, "Save data (CSV)"))),
    element("section", { class: "panel" }, element("h2", {}, "Runs passed, by scenario"),
      table(["Scenario", ...evaluation.drivers], evaluation.scenarios.map((scenario) =>
        [title(scenario), ...evaluation.drivers.map((driver) => {
          const { passed, runs, crashes } = cells.get(`${scenario}/${driver}`);
          return element("span", {}, `${passed} of ${runs}`, crashed(crashes));
        })]))),
    element("section", { class: "panel" },
      element("h2", {}, `Failures (${evaluation.failures.length})`),
      evaluation.failures.length ? element("div", { style: "max-height:420px;overflow:auto" },
        table(["Scenario", "Driver", "Seed", "Outcome", "Limits not met", ""],
          evaluation.failures.map((f) => [title(f.scenario), f.driver, String(f.seed), f.outcome,
            f.missed.join(", "), watch(f)])))
        : element("p", { class: "muted" }, "None. Every run met every limit.")),
  ];
}

// --- Which page ----------------------------------------------------------------------------

const PAGES = { drive: drivePage, run: drivePage, compare: comparePage, runs: runsPage,
                tests: testsPage, test: testsPage };
const MENU = { run: "drive", compare: "runs", test: "tests" };

async function route() {
  const [name, ...rest] = (location.hash.slice(2) || "drive").split("/").map(decodeURIComponent);
  const now = ++visit;
  open.forEach((part) => part.close());
  open = [];
  message.hidden = true;
  for (const link of document.querySelectorAll("nav a")) {
    if (link.hash === `#/${MENU[name] ?? name}`) link.setAttribute("aria-current", "page");
    else link.removeAttribute("aria-current");
  }
  try {
    if (!kinds.length) kinds = await call("catalogue");
    const content = await (PAGES[name] ?? drivePage)(...rest);
    if (now !== visit) return;
    page.replaceChildren(content);
    window.scrollTo(0, 0);
  } catch (error) {
    if (now === visit) complain(error);
  }
}

window.addEventListener("hashchange", route);
route();
