// Line charts over time, with a crosshair that follows the pointer and another for the playback.

import { element } from "./page.js";

const HIGH = 170, LEFT = 44, RIGHT = 8, TOP = 8, BOTTOM = 22;

function shape(tag, attributes, text) {
  const node = document.createElementNS("http://www.w3.org/2000/svg", tag);
  for (const [name, value] of Object.entries(attributes)) node.setAttribute(name, value);
  if (text != null) node.textContent = text;
  return node;
}

function roundStep(range, count) {
  const rough = range / count, power = 10 ** Math.floor(Math.log10(rough));
  return power * [1, 2, 5, 10].find((factor) => factor * power >= rough);
}

function ticks(low, high, count) {
  const step = roundStep(high - low, count), found = [];
  for (let k = Math.ceil(low / step - 1e-9); k * step <= high + 1e-9; k++) found.push(k * step);
  return found.map((value) => Number(value.toFixed(6)));
}

const tidy = (value) => (value == null ? "–" : Number(value.toFixed(2)).toString());

export class Chart {
  // graph: { title, unit, limit, series: [{ name, values }] }; `seek(step)` handles a click.
  constructor(graph, step, seek) {
    Object.assign(this, { graph, step, seek, moment: 0 });
    this.count = Math.max(...graph.series.map((s) => s.values.length));
    const values = graph.series.flatMap((s) => s.values).filter((v) => v != null);
    if (graph.limit != null) values.push(graph.limit);
    let low = Math.min(0, ...values), high = Math.max(0, ...values);
    if (high - low < 0.5) [low, high] = [low - 0.25, high + 0.25];
    this.low = low - (low < 0 ? 0.06 : 0) * (high - low);
    this.high = high + 0.08 * (high - low);
    this.svg = shape("svg", { height: HIGH, tabindex: 0, role: "img",
      "aria-label": `${graph.title}. Use the arrow keys to read values.` });
    this.tip = element("div", { class: "tip", hidden: true });
    this.node = element("div", { class: "chart" },
      element("div", { class: "row spread" },
        element("h3", {}, graph.unit ? `${graph.title} (${graph.unit})` : graph.title),
        element("div", { class: "legend" },
          graph.series.length > 1
            && graph.series.map((s, i) => element("span", {}, this.key(i), s.name)),
          graph.limit != null && element("span", {}, element("i", { class: "key dashed" }),
            `minimum ${tidy(graph.limit)} ${graph.unit}`))),
      this.svg, this.tip);
    this.svg.addEventListener("pointermove", (e) => this.point(this.stepAt(e)));
    this.svg.addEventListener("pointerleave", () => this.point(null));
    this.svg.addEventListener("blur", () => this.point(null));
    this.svg.addEventListener("click", (e) => this.seek(this.stepAt(e)));
    this.svg.addEventListener("keydown", (e) => {
      const way = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
      if (!way) return;
      e.preventDefault();
      const next = (this.pointed ?? this.moment) + way * Math.round(0.5 / this.step);
      this.point(Math.max(0, Math.min(this.count - 1, next)));
    });
    this.resized = new ResizeObserver(() => this.draw());
    this.resized.observe(this.node);
  }

  key(i) {
    return element("i", { class: "key stroke", style: `background:var(--series-${i + 1})` });
  }

  x(step) { return LEFT + (step / Math.max(1, this.count - 1)) * (this.wide - LEFT - RIGHT); }

  y(value) {
    return TOP + ((this.high - value) / (this.high - this.low)) * (HIGH - TOP - BOTTOM);
  }

  stepAt(event) {
    const across = event.clientX - this.svg.getBoundingClientRect().left - LEFT;
    const share = across / (this.wide - LEFT - RIGHT);
    return Math.round(Math.max(0, Math.min(1, share)) * (this.count - 1));
  }

  draw() {
    this.wide = this.node.clientWidth;
    if (!this.wide) return;
    const parts = [], base = HIGH - BOTTOM;
    for (const value of ticks(this.low, this.high, 4)) {
      parts.push(shape("line", { x1: LEFT, x2: this.wide - RIGHT, y1: this.y(value),
        y2: this.y(value), stroke: value === 0 ? "var(--axis)" : "var(--grid)" }));
      parts.push(shape("text", { x: LEFT - 8, y: this.y(value) + 4, "text-anchor": "end" },
        value.toLocaleString("en")));
    }
    const seconds = (this.count - 1) * this.step;
    for (const time of ticks(0, seconds, Math.max(2, Math.floor(this.wide / 90)))) {
      const x = this.x(time / this.step);
      parts.push(shape("text", { x, y: HIGH - 5,
        "text-anchor": x > this.wide - 30 ? "end" : "middle" }, `${time} s`));
    }
    if (this.graph.limit != null) {
      const y = this.y(this.graph.limit);
      parts.push(shape("line", { x1: LEFT, x2: this.wide - RIGHT, y1: y, y2: y,
        stroke: "var(--ink-2)", "stroke-width": 1.5, "stroke-dasharray": "6 4" }));
    }
    [...this.graph.series.entries()].reverse().forEach(([i, { values }]) => {
      let path = "", pen = "M";
      values.forEach((value, step) => {
        if (value == null) { pen = "M"; return; }
        path += `${pen}${this.x(step).toFixed(1)} ${this.y(value).toFixed(1)}`;
        pen = "L";
      });
      parts.push(shape("path", { d: path, fill: "none", stroke: `var(--series-${i + 1})`,
        "stroke-width": 2, "stroke-linejoin": "round", "stroke-linecap": "round" }));
    });
    this.now = shape("line", { y1: TOP, y2: base, stroke: "var(--ink)", "stroke-width": 1 });
    this.hair = shape("line", { y1: TOP, y2: base, stroke: "var(--ink-2)", "stroke-width": 1,
                                visibility: "hidden" });
    this.svg.replaceChildren(...parts, this.now, this.hair);
    this.mark(this.moment);
  }

  mark(step) { // where the playback is
    this.moment = step;
    if (!this.now) return;
    const x = this.x(Math.min(step, this.count - 1));
    this.now.setAttribute("x1", x);
    this.now.setAttribute("x2", x);
  }

  point(step) { // where the pointer is
    this.pointed = step;
    this.tip.hidden = step == null;
    if (!this.hair) return;
    this.hair.setAttribute("visibility", step == null ? "hidden" : "visible");
    if (step == null) return;
    const x = this.x(step);
    this.hair.setAttribute("x1", x);
    this.hair.setAttribute("x2", x);
    this.tip.replaceChildren(element("div", { class: "muted" }, `${(step * this.step).toFixed(1)} s`),
      ...this.graph.series.map((s, i) => element("div", {}, this.key(i),
        element("b", {}, `${tidy(s.values[step])} ${this.graph.unit}`),
        this.graph.series.length > 1 ? ` ${s.name}` : "")));
    const right = x > this.wide / 2;
    this.tip.style.left = right ? "auto" : `${x + 12}px`;
    this.tip.style.right = right ? `${this.wide - x + 12}px` : "auto";
  }

  close() { this.resized.disconnect(); }
}
