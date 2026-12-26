// Small helpers: talking to the server and building pieces of the page.

export async function call(path, options = {}) {
  let response;
  try {
    response = await fetch(`/api/${path}`, options.body
      ? { method: "POST", headers: { "Content-Type": "application/json" }, ...options,
          body: JSON.stringify(options.body) }
      : options);
  } catch {
    throw new Error("The dashboard does not answer. Is it still running in the terminal?");
  }
  const data = await response.json().catch(() => ({}));
  if (!response.ok) {
    const detail = Array.isArray(data.detail)
      ? data.detail.map((d) => `${d.loc?.at(-1)}: ${d.msg}`).join("; ") : data.detail;
    throw new Error(detail || `The server reported a problem (${response.status}).`);
  }
  return data;
}

// element("p", { class: "muted" }, "text", child). Text is always inserted as text, not as HTML.
export function element(tag, attributes = {}, ...children) {
  const node = document.createElement(tag);
  for (const [name, value] of Object.entries(attributes)) {
    if (name.startsWith("on")) node.addEventListener(name.slice(2), value);
    else if (value === true) node.setAttribute(name, "");
    else if (value !== false && value != null) node.setAttribute(name, value);
  }
  node.append(...children.flat().filter((child) => child != null && child !== false));
  return node;
}

export function options(choices, selected) {
  return choices.map(({ id, label }) =>
    element("option", { value: id, selected: id === selected }, label));
}

export function verdict(passed) {
  if (passed == null) return "";
  return element("span", { class: passed ? "passed" : "failed" }, passed ? "✓ Passed" : "✕ Failed");
}

export function table(titles, rows, numbersFrom = Infinity) {
  const align = (i) => (i >= numbersFrom ? { class: "number" } : {});
  return element("div", { class: "scroll" }, element("table", {},
    element("thead", {}, element("tr", {}, titles.map((t, i) => element("th", align(i), t)))),
    element("tbody", {}, rows.map((row) =>
      element("tr", {}, row.map((cell, i) => element("td", align(i), cell)))))));
}

export const number = (value, decimals) => value.toFixed(decimals);
export const when = (item) => item.created.slice(0, 16).replace("T", " ");
export const words = (name) => name.replaceAll("_", " ");
export const title = (name) => name[0].toUpperCase() + words(name.slice(1));
