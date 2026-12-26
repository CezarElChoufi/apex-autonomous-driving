// Plays recorded runs back on canvases. Everything drawn comes from the recording.

import { element } from "./page.js";

const COLORS = {
  grass: "#4a6246", asphalt: "#3e4248", building: "#80746a", car: "#6496be", edge: "#e1e1e1",
  divider: "#c9c9c9", stop: "#ffffff", route: "#5ac878", goal: "#ffffff", forwards: "#5ac878",
  backwards: "#f0785a", ours: "#f0c428", others: "#6496be", glass: "#283440", tyre: "#141414",
  believed: "#ff8c28",
};
const WIDTHS = { edge: 0.12, divider: 0.12, stop: 0.4, route: 0.16, goal: 0.08, forwards: 0.09,
                 backwards: 0.09 };
const DASHES = { divider: [3, 6], route: [1.6, 1.6] };

function outline(points, close) {
  const path = new Path2D();
  points.forEach(([x, y], i) => (i ? path.lineTo(x, y) : path.moveTo(x, y)));
  if (close) path.closePath();
  return path;
}

class View {
  constructor(recording, canvas) {
    this.data = recording;
    this.canvas = canvas;
    this.steps = recording.x.length;
    const { areas, lines } = recording.scene;
    this.areas = areas.map((a) => ({ ...a, path: outline(a.points, true) }));
    this.lines = lines.map((l) => ({ ...l, path: outline(l.points, false) }));
  }

  draw(step, showBelieved, zoom) {
    const { data, canvas } = this;
    const i = Math.min(step, this.steps - 1);
    const ratio = window.devicePixelRatio || 1;
    const wide = canvas.clientWidth, high = Math.round(wide * (data.view.follow ? 0.36 : 0.54));
    if (canvas.width !== Math.round(wide * ratio) || canvas.height !== Math.round(high * ratio)) {
      canvas.width = Math.round(wide * ratio);
      canvas.height = Math.round(high * ratio);
      canvas.style.height = `${high}px`;
    }
    const scale = (wide * ratio * zoom) / data.view.metres;
    const pen = canvas.getContext("2d");
    const [x, y] = data.view.follow
      ? [data.x[i] + 0.12 * data.view.metres / zoom * Math.cos(data.heading[i]),
         data.y[i] + 0.12 * data.view.metres / zoom * Math.sin(data.heading[i])]
      : data.view.middle;
    pen.setTransform(1, 0, 0, 1, 0, 0);
    pen.fillStyle = COLORS[data.scene.ground];
    pen.fillRect(0, 0, canvas.width, canvas.height);
    pen.setTransform(scale, 0, 0, -scale, canvas.width / 2 - x * scale,
                     canvas.height / 2 + y * scale);
    for (const area of this.areas) {
      pen.fillStyle = COLORS[area.kind];
      pen.fill(area.path);
    }
    for (const line of this.lines) {
      if (line.plan && line.plan !== data.plan[i]) continue; // an old plan of the parking driver
      pen.strokeStyle = COLORS[line.kind];
      pen.lineWidth = WIDTHS[line.kind];
      pen.setLineDash(DASHES[line.kind] || []);
      pen.stroke(line.path);
    }
    pen.setLineDash([]);
    for (const [, cx, cy, heading] of data.others[i]) this.car(pen, cx, cy, heading, COLORS.others);
    this.car(pen, data.x[i], data.y[i], data.heading[i], COLORS.ours, data.steering[i]);
    if (showBelieved) {
      pen.strokeStyle = COLORS.believed;
      pen.lineWidth = Math.max(0.12, (1.5 * ratio) / scale);
      for (const [, cx, cy, heading] of data.seen[i]) {
        this.placed(pen, cx, cy, heading, () => {
          const [length, width] = data.size;
          pen.strokeRect(-length / 2, -width / 2, length, width);
        });
      }
    }
  }

  placed(pen, x, y, heading, paint) {
    pen.save();
    pen.translate(x, y);
    pen.rotate(heading);
    paint();
    pen.restore();
  }

  car(pen, x, y, heading, color, steering) {
    const [length, width] = this.data.size;
    this.placed(pen, x, y, heading, () => {
      if (steering !== undefined) {
        pen.fillStyle = COLORS.tyre;
        for (const side of [-1, 1]) {
          for (const [along, turned] of [[-0.3 * length, 0], [0.3 * length, steering]]) {
            this.placed(pen, along, side * 0.44 * width, turned,
                        () => pen.fillRect(-0.35, -0.18, 0.7, 0.36));
          }
        }
      }
      pen.fillStyle = color;
      pen.fillRect(-length / 2, -width / 2, length, width);
      pen.fillStyle = COLORS.glass;
      pen.fillRect(0.04 * length, -0.4 * width, 0.15 * length, 0.8 * width);
      pen.fillRect(-0.37 * length, -0.4 * width, 0.1 * length, 0.8 * width);
    });
  }
}

// One or two recordings with shared controls. `onstep(step)` is told about every step shown.
export class Player {
  constructor(recordings, titles, onstep) {
    this.onstep = onstep;
    this.step = 0;
    this.playing = false;
    this.duration = recordings[0].step;
    this.last = Math.max(...recordings.map((r) => r.x.length)) - 1;
    this.believed = element("input", { type: "checkbox", checked: true,
                                       onchange: () => this.draw() });
    this.zoom = element("select", { "aria-label": "Zoom", onchange: () => this.draw() },
      [[0.6, "Wide view"], [1, "Normal view"], [2, "Close-up"]].map(([v, text]) =>
        element("option", { value: v, selected: v === 1 }, text)));
    this.pace = element("select", { "aria-label": "Playback speed" },
      [0.5, 1, 2, 4, 8].map((v) =>
        element("option", { value: v, selected: v === 1 }, `${v}× speed`)));
    this.button = element("button", { type: "button", onclick: () => this.toggle() }, "Play");
    this.slider = element("input", { type: "range", min: 0, max: this.last, value: 0,
      "aria-label": "Moment in the run",
      oninput: () => { this.pause(); this.show(Number(this.slider.value)); } });
    this.panes = recordings.map((data, i) => {
      const canvas = element("canvas", { role: "img",
        "aria-label": `${titles[i] || "The run"}, seen from above` });
      const readout = element("div", { class: "readout live" });
      return { data, readout, view: new View(data, canvas),
               node: element("div", {}, titles[i] && element("h3", {}, titles[i]), canvas, readout) };
    });
    const parking = recordings[0].scene.lines.some((line) => line.kind === "goal");
    const key = (color, text) => element("span", {},
      element("i", { class: "key", style: `background:${color}` }), text);
    this.node = element("div", {},
      element("div", { class: recordings.length > 1 ? "pair" : "" },
              this.panes.map((pane) => pane.node)),
      element("div", { class: "controls" }, this.button, this.slider, this.pace, this.zoom),
      element("div", { class: "readout muted small" }, key(COLORS.ours, "our car"),
        key(COLORS.others, "other cars"), parking && key(COLORS.forwards, "plan, forwards"),
        parking && key(COLORS.backwards, "plan, backwards"),
        element("label", { class: "tick small" }, this.believed, element("span", {},
          element("i", { class: "key outline" }),
          parking ? "where our car believes it is" : "where our car believes the others are"))));
    this.resized = new ResizeObserver(() => this.draw());
    this.panes.forEach((pane) => this.resized.observe(pane.node));
  }

  show(step) {
    this.step = Math.max(0, Math.min(this.last, step));
    this.slider.value = this.step;
    this.draw();
    this.onstep(this.step);
  }

  draw() {
    for (const { data, readout, view } of this.panes) {
      const i = Math.min(this.step, view.steps - 1);
      view.draw(i, this.believed.checked, Number(this.zoom.value));
      const part = (name, value) => element("span", {}, `${name} `, element("b", {}, value));
      readout.replaceChildren(part("Time", `${(i * data.step).toFixed(1)} s`),
        part("Speed", `${(data.speed[i] * 3.6).toFixed(0)} km/h`),
        part("Doing", i === view.steps - 1 ? `finished: ${data.outcome}` : data.reason[i]));
    }
  }

  toggle() {
    if (this.playing) return this.pause();
    if (this.step >= this.last) this.show(0);
    this.playing = true;
    this.button.textContent = "Pause";
    let before = performance.now(), exact = this.step;
    const tick = (now) => {
      if (!this.playing || !this.node.isConnected) return;
      exact += ((now - before) / 1000 / this.duration) * Number(this.pace.value);
      before = now;
      if (Math.floor(exact) > this.step) this.show(Math.floor(exact));
      if (this.step >= this.last) this.pause();
      else requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  pause() {
    this.playing = false;
    this.button.textContent = "Play";
  }

  close() {
    this.pause();
    this.resized.disconnect();
  }
}
