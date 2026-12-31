// Scientific presentation of a single run. Nothing here invents a number,
// a unit or an uncertainty: every value shown comes from the adapter output.

import { el, clear, fmtNumber, fmtDuration, humanLabel, disclosure, download } from "./dom.js";

const SKIP_KEYS = new Set(["structure", "initial_structure", "depiction_svg"]);
const UNCERTAINTY_SUFFIX = /_(stderr|std|error|uncertainty|sigma)$/;

/* ------------------------------------------------------------------ values */

function isScalarValue(v) {
  return v && typeof v === "object" && !Array.isArray(v) && "value" in v &&
    (typeof v.value === "number" || typeof v.value === "string" || typeof v.value === "boolean");
}

function valueRow(label, display, definition) {
  return el("div.value", {}, [
    el("div.label", { text: label }),
    el("div.v", {}, display),
    definition ? el("div.def", { text: definition }) : null,
  ]);
}

function scalarDisplay(v, unit, stderr) {
  const bits = [el("span", { text: fmtNumber(v) })];
  if (stderr !== null && stderr !== undefined) bits.push(el("span.pm", { text: ` ± ${fmtNumber(stderr)}` }));
  if (unit) bits.push(el("span.unit", { text: unit }));
  return bits;
}

/* Renders one output key. Returns {node, chart} — charts are drawn after the
   node is in the document, because uPlot needs a measured width. */
function renderEntry(key, value, outputs, charts) {
  const label = humanLabel(key);

  if (value && typeof value === "object" && !Array.isArray(value) && Array.isArray(value.value)) {
    const arr = value.value;
    if (arr.every((x) => typeof x === "number")) {
      if (arr.length <= 6) {
        return valueRow(label, [el("span", { text: arr.map(fmtNumber).join(", ") }), value.unit ? el("span.unit", { text: value.unit }) : null].filter(Boolean),
          value.note || value.definition);
      }
      charts.push({ title: value.unit ? `${label} (${value.unit})` : label, x: null, series: [{ label, data: arr }] });
      return null;
    }
  }

  if (isScalarValue(value)) {
    const stderr = value.stderr ?? value.uncertainty ?? value.std ?? null;
    return valueRow(label, scalarDisplay(value.value, value.unit, stderr), value.definition || value.description);
  }

  if (typeof value === "number" || typeof value === "boolean" || typeof value === "string") {
    const sib = outputs[`${key}_stderr`];
    const stderr = typeof sib === "number" ? sib : null;
    if (typeof value === "string" && value.length > 90) {
      return el("div.value", {}, [el("div.label", { text: label }), el("div.v.small", { text: value })]);
    }
    return valueRow(label, scalarDisplay(value, null, stderr));
  }

  if (Array.isArray(value)) {
    if (value.length === 0) return valueRow(label, [el("span", { text: "—" })]);
    const flat = value.every((x) => typeof x === "number");
    if (flat && value.length <= 6) {
      return valueRow(label, [el("span", { text: value.map(fmtNumber).join(", ") })]);
    }
    if (flat) {
      charts.push({ title: label, x: null, series: [{ label, data: value }] });
      return null;
    }
    if (value.every((x) => Array.isArray(x))) return vectorTable(label, value);
    if (value.every((x) => x && typeof x === "object")) return recordTable(label, value);
    return valueRow(label, [el("span", { text: JSON.stringify(value).slice(0, 200) })]);
  }

  if (value && typeof value === "object") {
    // a dict of parallel arrays is a trajectory; a dict of scalars is a group
    const vals = Object.values(value);
    const arrays = vals.filter(Array.isArray);
    if (arrays.length >= 2 && arrays.length === vals.length && arrays[0].length > 3) {
      const keys = Object.keys(value);
      const xKey = keys.find((k) => /time|step/.test(k)) || keys[0];
      const series = keys.filter((k) => k !== xKey).map((k) => ({ label: humanLabel(k), data: value[k] }));
      charts.push({ title: label, x: { label: humanLabel(xKey), data: value[xKey] }, series });
      return null;
    }
    const group = el("div.stack");
    group.append(el("h4", { text: label }));
    const inner = el("div.values");
    for (const [k, v] of Object.entries(value)) {
      if (UNCERTAINTY_SUFFIX.test(k) && (`${k.replace(UNCERTAINTY_SUFFIX, "")}` in value)) continue;
      const node = renderEntry(k, v, value, charts);
      if (node) inner.append(node);
    }
    group.append(inner);
    return group;
  }

  return null;
}

function vectorTable(label, rows) {
  return disclosure(`${label} — ${rows.length} rows`, () => {
    const head = el("tr", {}, [el("th", { text: "#" })].concat(
      rows[0].map((_, i) => el("th", { text: ["x", "y", "z"][i] ?? String(i) }))));
    const body = rows.slice(0, 200).map((r, i) =>
      el("tr", {}, [el("td.n", { text: String(i) })].concat(r.map((v) => el("td.n", { text: fmtNumber(v) })))));
    const wrap = el("div.table-wrap", { style: "max-height:300px" }, [
      el("table.data", {}, [el("thead", {}, head), el("tbody", {}, body)]),
    ]);
    const note = rows.length > 200 ? el("div.hint", { text: `Showing the first 200 of ${rows.length} rows; download for all.` }) : null;
    const dl = el("button.btn.small", {
      text: "Download CSV",
      onclick: () => download(`${label.replace(/\s+/g, "_")}.csv`, rows.map((r) => r.join(",")).join("\n"), "text/csv"),
    });
    return el("div.stack", {}, [wrap, note, dl]);
  });
}

function recordTable(label, rows) {
  const cols = [...new Set(rows.flatMap((r) => Object.keys(r)))];
  return disclosure(`${label} — ${rows.length} entries`, () => {
    const head = el("tr", {}, cols.map((c) => el("th", { text: humanLabel(c) })));
    const body = rows.map((r) =>
      el("tr", {}, cols.map((c) => {
        const v = r[c];
        const num = typeof v === "number";
        return el(num ? "td.n" : "td", { text: v === undefined || v === null ? "—" : num ? fmtNumber(v) : String(v) });
      })));
    return el("div.table-wrap", {}, [el("table.data", {}, [el("thead", {}, head), el("tbody", {}, body)])]);
  });
}

/* ------------------------------------------------------------------ charts */

function drawChart(container, spec) {
  if (typeof uPlot === "undefined") return;
  const n = spec.series[0].data.length;
  const xs = spec.x ? spec.x.data.map(Number) : Array.from({ length: n }, (_, i) => i);
  const colours = ["#15675c", "#8a5a09", "#2f5d8a", "#9d2f24", "#4a4c48"];
  const dark = window.matchMedia("(prefers-color-scheme: dark)").matches;
  const ink = dark ? "#b9bab5" : "#4a4c48";
  const grid = { stroke: dark ? "#32353a" : "#e0e0da", width: 1 };
  const opts = {
    width: Math.max(260, container.clientWidth),
    height: 200,
    padding: [10, 12, 0, 0],
    cursor: { y: false },
    legend: { live: true },
    axes: [
      { label: spec.x ? spec.x.label : "index", stroke: ink, grid, ticks: grid, labelSize: 22, font: "11px ui-monospace, monospace" },
      { stroke: ink, grid, ticks: grid, font: "11px ui-monospace, monospace" },
    ],
    series: [{ label: spec.x ? spec.x.label : "index" }].concat(
      spec.series.map((s, i) => ({ label: s.label, stroke: colours[i % colours.length], width: 1.6, points: { show: n <= 40, size: 4 } }))),
  };
  const data = [xs].concat(spec.series.map((s) => s.data.map(Number)));
  const plot = new uPlot(opts, data, container);
  const ro = new ResizeObserver(() => plot.setSize({ width: Math.max(260, container.clientWidth), height: 200 }));
  ro.observe(container);
}

/* ------------------------------------------------------------------ viewer */

let viewerSeq = 0;

export function structureViewer(structure, { height = 240 } = {}) {
  const data = structure.cif || structure.xyz;
  if (!data || typeof $3Dmol === "undefined") return null;
  const id = `view-${++viewerSeq}`;
  const host = el("div.viewer", { id });
  const style = el("select.btn.small", {}, [
    el("option", { value: "ball", text: "Ball and stick" }),
    el("option", { value: "stick", text: "Stick" }),
    el("option", { value: "sphere", text: "Space filling" }),
  ]);
  const bar = el("div.viewer-bar", {}, [
    el("span", { text: structure.formula || "structure" }),
    structure.n_atoms ? el("span.muted", { text: `· ${structure.n_atoms} atoms` }) : null,
    el("span.spacer"),
    style,
    el("button.btn.small", {
      text: structure.cif ? "CIF" : "XYZ",
      title: "Download this structure",
      onclick: () => download(`${(structure.formula || "structure").replace(/\s+/g, "")}.${structure.cif ? "cif" : "xyz"}`, data),
    }),
  ]);
  const wrap = el("div.viewer-wrap", {}, [host, bar]);

  // 3Dmol measures its container, so build the viewer once the node is laid out.
  requestAnimationFrame(() => {
    let viewer;
    try {
      viewer = $3Dmol.createViewer(host, { backgroundColor: getComputedStyle(document.body).getPropertyValue("--surface-2").trim() || "white" });
      viewer.addModel(data, structure.cif ? "cif" : "xyz");
      if (structure.cif) viewer.addUnitCell(viewer.getModel());
    } catch (e) {
      clear(wrap).append(el("div.hint", { style: "padding:10px", text: `3D view unavailable: ${e.message}` }));
      return;
    }
    const apply = () => {
      const mode = style.value;
      viewer.setStyle({}, mode === "sphere"
        ? { sphere: { scale: 0.75 } }
        : mode === "stick" ? { stick: { radius: 0.13 } }
          : { stick: { radius: 0.1 }, sphere: { scale: 0.26 } });
      viewer.render();
    };
    style.addEventListener("change", apply);
    apply();
    viewer.zoomTo();
    viewer.render();
    new ResizeObserver(() => viewer.resize()).observe(host);
  });
  host.style.height = `${height}px`;
  return wrap;
}

/* ------------------------------------------------------------------ run card */

/* The files a finished job produced, each a plain link to the server's copy. */
export function jobFiles(job) {
  const files = job.files || [];
  if (!files.length) return null;
  const kb = (n) => (n < 1024 ? `${n} B` : `${(n / 1024).toFixed(n < 10240 ? 1 : 0)} kB`);
  return el("div.card", {}, [
    el("div.card-head", {}, [el("h4", { text: "Download your results" }),
      el("span.hint", { text: "Kept on the server for two weeks." })]),
    el("div.card-body", {}, [el("table.data", {}, [el("tbody", {}, files.map((f) => el("tr", {}, [
      el("td", {}, [el("a", { href: `/api/jobs/${job.id}/files/${encodeURIComponent(f.name)}`, download: f.name, text: f.name })]),
      el("td.n", { text: kb(f.bytes) }),
      el("td", { text: f.description || "" }),
    ])))])]),
  ]);
}

export function runCard(run, { compact = false, onAlternative = null } = {}) {
  const head = el("div.result-head", {}, [
    el("h3", { text: run.purpose || run.task_name || run.task }),
    el("span.spacer"),
    run.ok ? el("span.tag.ok", { text: "completed" }) : el("span.tag.bad", { text: "failed" }),
  ]);
  const body = el("div.result-body");
  const card = el("div.result", {}, [head, body]);

  body.append(el("div.kvs", {}, [
    el("span", {}, [el("b", { text: "Model: " }), `${run.model_name || run.model_id}`]),
    run.model_version ? el("span", {}, [el("b", { text: "Version: " }), run.model_version]) : null,
    el("span", {}, [el("b", { text: "Task: " }), run.task_name || run.task]),
    run.timing ? el("span", {}, [el("b", { text: "Compute: " }), fmtDuration(run.timing.compute_s ?? run.timing.total_s)]) : null,
    run.environment ? el("span", {}, [el("b", { text: "Environment: " }), run.environment]) : null,
  ]));

  if (!run.ok) {
    const err = run.error || {};
    body.append(el("div.notice.bad", {}, [
      el("div", {}, [el("b", { text: `${(err.kind || "error").replace(/_/g, " ")}: ` }), err.message || "the model did not return a result"]),
      err.what_to_do ? el("div.small", { style: "margin-top:4px", text: err.what_to_do }) : null,
      err.hint ? el("div.small.muted", { text: err.hint }) : null,
    ]));
    if ((err.alternatives || []).length) {
      body.append(el("div.rowgap", {}, [el("span.hint", { text: "These models run this task here:" })].concat(
        err.alternatives.map((a) => (onAlternative
          ? el("button.btn.small", { text: a.name, onclick: () => onAlternative(a) })
          : el("span.tag", { text: a.name }))))));
    }
    const tech = err.traceback || err.stderr || err.for_administrator || err.technical;
    if (tech) {
      body.append(disclosure("Technical detail (for the administrator)", () => el("pre.log", { text: [err.technical, err.traceback || err.stderr].filter(Boolean).join("\n\n") || tech })));
    }
    return card;
  }

  const outputs = run.outputs || {};
  const charts = [];
  const values = el("div.values");
  const extras = el("div.stack");
  for (const [k, v] of Object.entries(outputs)) {
    if (SKIP_KEYS.has(k)) continue;
    if (UNCERTAINTY_SUFFIX.test(k) && `${k.replace(UNCERTAINTY_SUFFIX, "")}` in outputs) continue;
    const node = renderEntry(k, v, outputs, charts);
    if (!node) continue;
    (node.classList.contains("value") ? values : extras).append(node);
  }

  const left = el("div.stack");
  if (values.childElementCount) left.append(values);
  if (outputs.depiction_svg) {
    left.append(el("img", {
      alt: "2D depiction of the molecule",
      style: "max-width:320px;background:#fff;border:1px solid var(--line);border-radius:4px",
      src: `data:image/svg+xml;base64,${btoa(unescape(encodeURIComponent(outputs.depiction_svg)))}`,
    }));
  }
  if (extras.childElementCount) left.append(extras);

  const view = outputs.structure ? structureViewer(outputs.structure, { height: compact ? 190 : 240 }) : null;
  body.append(el(`div.result-grid${view ? ".with-view" : ""}`, {}, [left, view].filter(Boolean)));

  for (const spec in charts) { /* placeholder to keep lint quiet */ void spec; }
  if (charts.length) {
    const holder = el("div.stack");
    for (const spec of charts) {
      const c = el("div.chart");
      holder.append(el("div.stack", {}, [el("h4", { text: spec.title }), c]));
      requestAnimationFrame(() => drawChart(c, spec));
    }
    body.append(holder);
  }

  if ((run.warnings || []).length) {
    body.append(el("div.notice.warn", {}, [
      el("b", { text: run.warnings.length > 1 ? "Warnings from this run" : "Warning from this run" }),
      el("ul", {}, run.warnings.map((w) => el("li", { text: w }))),
    ]));
  }

  const details = el("div.stack");
  if ((run.model_limitations || []).length) {
    details.append(disclosure("Model limitations", () =>
      el("ul.plain", {}, run.model_limitations.map((l) => el("li", { text: l })))));
  }
  details.append(disclosure("Execution detail", () => {
    const rows = [];
    const add = (k, v) => rows.push(el("tr", {}, [el("th", { text: k }), el("td", { text: v })]));
    add("Run id", run.run_id || "—");
    add("Model", `${run.model_id} ${run.model_version || ""}`);
    add("Task", run.task);
    if (run.started_at) add("Started", run.started_at);
    if (run.timing) add("Timing", `load ${fmtDuration(run.timing.load_s)}, compute ${fmtDuration(run.timing.compute_s)}, total ${fmtDuration(run.timing.total_s)}`);
    if (run.environment) add("Environment", run.environment);
    for (const [k, v] of Object.entries(run.versions || {})) add(`Package: ${k}`, String(v));
    for (const [k, v] of Object.entries(run.input_summary || {})) add(`Input: ${k}`, String(v));
    if (Object.keys(run.params || {}).length) add("Parameters", JSON.stringify(run.params));
    return el("table.data", {}, [el("tbody", {}, rows)]);
  }));
  details.append(disclosure("Raw output (JSON)", () => {
    const text = JSON.stringify(run, null, 2);
    return el("div.stack", {}, [
      el("pre.log", { text }),
      el("button.btn.small", { text: "Download JSON", onclick: () => download(`${run.run_id || "run"}.json`, text, "application/json") }),
    ]);
  }));
  body.append(details);
  return card;
}
