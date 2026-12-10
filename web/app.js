"use strict";
const $ = s => document.querySelector(s);
const el = (t, cls, html) => { const e = document.createElement(t); if (cls) e.className = cls; if (html !== undefined) e.innerHTML = html; return e; };
const esc = s => String(s === null || s === undefined ? "" : s).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const api = async (path, body) => {
  const r = await fetch(path, body ? { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(body) } : {});
  const j = await r.json().catch(() => ({ detail: "bad response" }));
  return { ok: r.ok, status: r.status, data: j };
};
let META = null, EXAMPLES = null, MODELS = [];

/* ---------------------------------------------------------------- bootstrap */
async function boot() {
  META = (await api("/api/meta")).data;
  EXAMPLES = (await api("/api/examples")).data;
  MODELS = (await api("/api/models")).data.models;
  const s = META.stats;
  $("#stats").textContent = `${s.total} models · ${s.working} working${s.partial ? ` · ${s.partial} partial` : ""}${s["catalog-only"] ? ` · ${s["catalog-only"]} catalog-only` : ""} · ${s.tasks_covered} tasks`;
  buildExamples(); buildFilters(); buildRunTab(); buildCompareTab();
  document.querySelectorAll(".tab").forEach(t => t.onclick = () => {
    document.querySelectorAll(".tab").forEach(x => x.classList.remove("active"));
    t.classList.add("active");
    document.querySelectorAll(".view").forEach(v => v.classList.add("hidden"));
    $("#view-" + t.dataset.view).classList.remove("hidden");
  });
  $("#qgo").onclick = runQuery;
  $("#q").addEventListener("keydown", e => { if (e.key === "Enter") runQuery(); });
  $("#modal-close").onclick = () => $("#modal").classList.add("hidden");
  browse();
}

const QEX = ["I want to predict the formation energy of a metal oxide.",
  "Find models that can predict adsorption properties of MOFs.",
  "I have a SMILES string and want to predict molecular solubility.",
  "I want to calculate the energy and forces of a crystal structure.",
  "Relax this crystal structure and compare the volumes.",
  "Is this compound toxic or mutagenic?",
  "Atom-map this reaction.",
  "Run short molecular dynamics on an organic molecule."];
function buildExamples() {
  const box = $("#qexamples");
  QEX.forEach(q => { const b = el("button", "", esc(q)); b.onclick = () => { $("#q").value = q; runQuery(); }; box.appendChild(b); });
}

/* ------------------------------------------------------------------ discover */
async function runQuery() {
  const q = $("#q").value.trim(); if (!q) return;
  $("#qresults").innerHTML = '<p class="muted">searching the registry…</p>';
  const { data } = await api("/api/query", { query: q, limit: 10, only_runnable: $("#qrunnable").checked });
  const intent = $("#qintent"); intent.innerHTML = "";
  if (data.intent && data.intent.evidence.length) {
    const p = el("div", "panel");
    p.appendChild(el("div", "muted", "<b>How the query was interpreted</b>"));
    p.appendChild(el("ul", "why", data.intent.evidence.map(e => `<li>${esc(e)}</li>`).join("")));
    if (data.task) p.appendChild(el("div", "caveat", `<b>Task:</b> ${esc(data.task.name)} — ${esc(data.task.description)}` +
      (data.task.comparison_caveat ? `<br/><b>Comparison caveat:</b> ${esc(data.task.comparison_caveat)}` : "")));
    intent.appendChild(p);
  }
  const out = $("#qresults"); out.innerHTML = "";
  if (data.message) out.appendChild(el("div", "note", esc(data.message)));
  if (!data.recommendations || !data.recommendations.length) {
    if (data.task_options) out.appendChild(el("div", "panel", "<b>Pick a task instead:</b><br/>" +
      data.task_options.map(t => `<span class="badge b-catalog-only">${esc(t.name)}</span>`).join(" ")));
    return;
  }
  const grid = el("div", "cards");
  data.recommendations.forEach(r => grid.appendChild(recCard(r)));
  out.appendChild(grid);
  if (data.comparable_now && data.comparable_now.length > 1) {
    const b = el("button", "primary", `Compare the ${data.comparable_now.length} executable models on this task`);
    b.onclick = () => { gotoCompare(data.task.id, data.comparable_now); };
    out.appendChild(el("div", "panel", "")).appendChild(b);
  }
}

function statusBadge(s) { return `<span class="badge b-${s}">${s}</span>`; }

function recCard(r) {
  const c = el("div", "card");
  c.innerHTML = `<h3>${esc(r.name)} <span class="muted">${esc(r.version)}</span></h3>
    ${statusBadge(r.status)}${r.runnable_here ? '<span class="badge b-working">runnable here</span>' : ""}
    <span class="muted">score ${r.score}</span>
    <ul class="why">${r.why.map(w => `<li>${esc(w)}</li>`).join("")}</ul>
    <div class="muted" style="margin-top:6px"><b>Inputs:</b> ${esc(r.inputs_required.join(", "))}</div>
    <div class="muted"><b>Outputs:</b> ${esc(r.outputs.join("; "))}</div>`;
  if (r.benchmarks.length) {
    c.appendChild(el("div", "muted", "<b>Benchmarks</b>"));
    c.appendChild(el("ul", "why", r.benchmarks.map(b =>
      `<li>${esc(b.metric)} = <b>${esc(b.value)}</b> on ${esc(b.dataset)} — <i>${esc(b.evidence)}</i>` +
      (b.source ? ` [<a href="${esc(b.source)}" target="_blank" rel="noopener">source</a>]` : "") + "</li>").join("")));
  } else {
    c.appendChild(el("div", "muted", "<b>Benchmarks:</b> none recorded with a verified source."));
  }
  if (r.limitations.length) c.appendChild(el("ul", "why", "<b>Limitations</b>" + r.limitations.slice(0, 3).map(l => `<li>${esc(l)}</li>`).join("")));
  if (!r.runnable_here && r.status_detail) c.appendChild(el("div", "note", esc(r.status_detail)));
  const row = el("div", "row"); row.style.marginTop = "8px";
  const d = el("button", "ghost", "details"); d.onclick = () => showModel(r.model_id); row.appendChild(d);
  if (r.runnable_here) { const b = el("button", "ghost", "run this model"); b.onclick = () => gotoRun(r.model_id, r.task); row.appendChild(b); }
  c.appendChild(row);
  return c;
}

/* -------------------------------------------------------------------- browse */
function buildFilters() {
  const f = $("#filters");
  const mk = (id, label, opts) => {
    const d = el("div", "field"); d.innerHTML = `<label>${label}</label>`;
    const s = el("select"); s.id = id;
    s.appendChild(new Option("any", ""));
    opts.forEach(o => s.appendChild(new Option(o.label || o, o.value !== undefined ? o.value : o)));
    s.onchange = browse; d.appendChild(s); f.appendChild(d);
  };
  mk("f-task", "Task", META.tasks.filter(t => t.category !== "Utility").map(t => ({ value: t.id, label: `${t.name} (${t.n_models})` })));
  mk("f-category", "Category", META.categories);
  mk("f-status", "Integration status", Object.keys(META.statuses));
  mk("f-input", "Input format", META.input_types);
  mk("f-domain", "Chemical domain", META.domains);
  mk("f-license", "License", META.licenses);
  const d = el("div", "field"); d.innerHTML = "<label>Free text</label>";
  const i = el("input"); i.type = "text"; i.id = "f-text"; i.placeholder = "name, keyword…";
  i.oninput = () => { clearTimeout(window._t); window._t = setTimeout(browse, 250); };
  d.appendChild(i); f.appendChild(d);
}

async function browse() {
  const p = new URLSearchParams();
  const add = (k, id) => { const v = $("#" + id) && $("#" + id).value; if (v) p.set(k, v); };
  add("task", "f-task"); add("category", "f-category"); add("status", "f-status");
  add("input_type", "f-input"); add("domain", "f-domain"); add("license_type", "f-license"); add("text", "f-text");
  const { data } = await api("/api/models?" + p.toString());
  $("#browse-count").textContent = `${data.count} model${data.count === 1 ? "" : "s"}`;
  const g = $("#browse-results"); g.innerHTML = "";
  data.models.forEach(m => {
    const c = el("div", "card");
    c.innerHTML = `<h3>${esc(m.name)}</h3>${statusBadge(m.status)}
      <span class="muted">${esc(m.category)} · ${esc(m.version)}</span>
      <p class="muted">${esc(m.description.slice(0, 230))}${m.description.length > 230 ? "…" : ""}</p>
      <div class="muted"><b>Tasks:</b> ${esc(m.tasks.join(", "))}</div>
      <div class="muted"><b>Inputs:</b> ${esc(m.inputs.join(", "))} · <b>License:</b> ${esc(m.license || "unspecified")} · ${esc(m.paper_year || "")}</div>`;
    const row = el("div", "row"); row.style.marginTop = "8px";
    const b = el("button", "ghost", "details"); b.onclick = () => showModel(m.id); row.appendChild(b);
    if (m.runnable) { const r = el("button", "ghost", "run"); r.onclick = () => gotoRun(m.id, m.executable_tasks[0]); row.appendChild(r); }
    c.appendChild(row); g.appendChild(c);
  });
}

async function showModel(id) {
  const { data: m } = await api("/api/models/" + id);
  const c = $("#modal-content");
  const bench = (m.benchmarks || []).map(b => `<tr><td>${esc(b.metric)}</td><td><b>${esc(b.value)}</b></td><td>${esc(b.dataset)}</td>
    <td>${esc(b.evidence)}</td><td><a href="${esc(b.source)}" target="_blank" rel="noopener">source</a>${b.note ? "<br/><span class='muted'>" + esc(b.note) + "</span>" : ""}</td></tr>`).join("");
  c.innerHTML = `<h2>${esc(m.name)} <span class="muted">${esc(m.version)}</span></h2>
   ${statusBadge(m.status)} <span class="muted">${esc(m.category)}</span>
   <div class="note ${m.status === "working" ? "ok" : ""}"><b>${esc(m.status)}</b> — ${esc(m.status_description)}${m.status_detail ? "<br/>" + esc(m.status_detail) : ""}</div>
   <p>${esc(m.description)}</p>
   <div class="kv">
     <div>Scientific tasks</div><div>${m.task_details.map(t => esc(t.name) + (t.executable_here ? " <b>(executable here)</b>" : "")).join("<br/>")}</div>
     <div>Paper</div><div><a href="${esc(m.paper.url)}" target="_blank" rel="noopener">${esc(m.paper.title)}</a><br/>${esc(m.paper.authors || "")}<br/>${esc(m.paper.institutions || "")}<br/>${esc(m.paper.venue || "")} (${esc(m.paper.year)})${m.paper.doi ? " · doi:" + esc(m.paper.doi) : ""}</div>
     <div>Code</div><div><a href="${esc(m.code.repo)}" target="_blank" rel="noopener">${esc(m.code.repo)}</a>${m.code.package ? " · package <code>" + esc(m.code.package) + "</code>" : ""}</div>
     <div>License</div><div>${esc(m.license.spdx)}<br/><span class="muted">source: ${esc(m.license.source || "")}${m.license.notes ? " — " + esc(m.license.notes) : ""}</span></div>
     <div>Inputs</div><div>${esc(m.inputs.join(", "))}</div>
     <div>Outputs</div><div>${esc(m.outputs.join("; "))}</div>
     <div>Chemical domain</div><div>${esc(m.domain.join(", "))}</div>
     <div>Elements</div><div>${esc(m.elements)}</div>
     <div>Hardware</div><div>min: ${esc(m.hardware.minimum)}<br/>recommended: ${esc(m.hardware.recommended)}<br/>verified here: ${esc(m.hardware.verified_here)}</div>
     <div>Dependencies</div><div>python ${esc(m.dependencies.python)} · ${esc((m.dependencies.key || []).join(", "))}${m.dependencies.blocker ? "<br/><b>blocker:</b> " + esc(m.dependencies.blocker) : ""}</div>
     <div>Pretrained weights</div><div>${m.weights.pretrained ? "yes" : "no"}${m.weights.download ? " · " + esc(m.weights.download) : ""}${m.weights.training_data ? "<br/><span class='muted'>training data: " + esc(m.weights.training_data) + "</span>" : ""}</div>
     <div>Install</div><div><code>${esc((m.install || {}).command || "n/a")}</code>${(m.install || {}).notes ? "<br/><span class='muted'>" + esc(m.install.notes) + "</span>" : ""}</div>
   </div>
   <h3>Benchmarks</h3>${bench ? `<table><tr><th>Metric</th><th>Value</th><th>Dataset</th><th>Evidence</th><th>Source</th></tr>${bench}</table>`
      : '<p class="muted">No benchmark with a verified source is recorded for this model. ChemistryAI does not invent numbers.</p>'}
   <h3>Limitations</h3><ul class="why">${(m.limitations || []).map(l => `<li>${esc(l)}</li>`).join("")}</ul>
   <h3>Metadata sources</h3><ul class="why">${(m.metadata_sources || []).map(s => `<li><a href="${esc(s.split(" ")[0])}" target="_blank" rel="noopener">${esc(s)}</a></li>`).join("")}</ul>`;
  $("#modal").classList.remove("hidden");
}

/* ----------------------------------------------------------------------- run */
function taskOptions(sel, onlyExecutable) {
  sel.innerHTML = "";
  META.tasks.filter(t => t.category !== "Utility" && (!onlyExecutable || t.n_executable > 0))
    .forEach(t => sel.appendChild(new Option(`${t.name} (${onlyExecutable ? t.n_executable : t.n_models})`, t.id)));
}
function taskById(id) { return META.tasks.find(t => t.id === id); }

function inputForm(container, task, idPrefix) {
  container.innerHTML = "";
  const schema = task.input_schema || {};
  Object.entries(schema).forEach(([key, spec]) => {
    const d = el("div", "field");
    d.innerHTML = `<label>${esc(key)}${spec.required ? " *" : ""} <span class="muted">${esc(spec.description || "")}</span></label>`;
    let input;
    if (spec.type === "text") { input = el("textarea"); input.placeholder = "paste a CIF / XYZ / POSCAR here"; }
    else if (spec.type === "enum") { input = el("select"); input.appendChild(new Option("auto", "")); (spec.enum || []).forEach(o => input.appendChild(new Option(o, o))); }
    else if (spec.type === "boolean") { input = el("select"); ["", "true", "false"].forEach(o => input.appendChild(new Option(o || "default", o))); }
    else { input = el("input"); input.type = "text"; }
    input.id = `${idPrefix}-${key}`; input.dataset.param = spec.param ? "1" : "";
    input.dataset.kind = spec.type;
    d.appendChild(input);
    container.appendChild(d);
  });
  // example shortcuts
  const ex = el("div", "examples");
  if (schema.smiles) Object.entries(EXAMPLES.smiles).forEach(([n, s]) => {
    const b = el("button", "", esc(n)); b.onclick = () => { $(`#${idPrefix}-smiles`).value = s; }; ex.appendChild(b);
  });
  if (schema.structure) Object.entries(EXAMPLES.structures).forEach(([n, s]) => {
    const b = el("button", "", esc(n)); b.onclick = () => {
      $(`#${idPrefix}-structure`).value = s;
      const f = $(`#${idPrefix}-format`); if (f) f.value = n.endsWith(".cif") ? "cif" : "xyz";
    }; ex.appendChild(b);
  });
  if (schema.reaction_smiles) Object.entries(EXAMPLES.reactions).forEach(([n, s]) => {
    const b = el("button", "", esc(n)); b.onclick = () => { $(`#${idPrefix}-reaction_smiles`).value = s; }; ex.appendChild(b);
  });
  if (ex.children.length) { container.appendChild(el("label", "", "examples")); container.appendChild(ex); }
}

function collect(task, idPrefix) {
  const inputs = {}, params = {};
  Object.entries(task.input_schema || {}).forEach(([key, spec]) => {
    const e = $(`#${idPrefix}-${key}`); if (!e) return;
    let v = e.value; if (v === "" || v === null) return;
    if (spec.type === "number") v = parseFloat(v);
    else if (spec.type === "integer") v = parseInt(v, 10);
    else if (spec.type === "boolean") v = v === "true";
    (spec.param ? params : inputs)[key] = v;
  });
  return { inputs, params };
}

function buildRunTab() {
  const ts = $("#run-task"); taskOptions(ts, true);
  ts.onchange = async () => {
    const t = taskById(ts.value);
    const { data } = await api("/api/tasks/" + ts.value);
    const ms = $("#run-model"); ms.innerHTML = "";
    data.models.filter(m => m.runnable && m.executable_tasks.includes(ts.value))
      .forEach(m => ms.appendChild(new Option(`${m.name} — ${m.version}`, m.id)));
    ms.onchange();
    inputForm($("#run-inputs"), t, "run");
  };
  $("#run-model").onchange = async () => {
    const id = $("#run-model").value; if (!id) return;
    const { data: m } = await api("/api/models/" + id);
    $("#run-model-note").innerHTML = `<b>${esc(m.name)}</b> — ${esc(m.description)}<br/>
      <b>Limitations:</b> ${esc((m.limitations || []).join(" "))}`;
  };
  $("#run-go").onclick = doRun;
  ts.onchange();
}

async function doRun() {
  const t = taskById($("#run-task").value);
  const { inputs, params } = collect(t, "run");
  $("#run-spinner").classList.remove("hidden"); $("#run-go").disabled = true;
  $("#run-output").innerHTML = "";
  const { data } = await api("/api/run", { model_id: $("#run-model").value, task: t.id, inputs, params });
  $("#run-spinner").classList.add("hidden"); $("#run-go").disabled = false;
  $("#run-output").appendChild(renderRun(data));
}

function renderRun(r) {
  const p = el("div", "panel");
  if (!r.ok) {
    p.appendChild(el("div", "note err", `<b>${esc((r.error || {}).kind || "error")}</b><br/>${esc((r.error || {}).message || "unknown error")}`));
    return p;
  }
  p.appendChild(el("div", "muted", `<b>${esc(r.model_name)}</b> ${esc(r.model_version)} · task ${esc(r.task)} · run ${esc(r.run_id)} · ${esc(r.started_at)}
     · load ${esc((r.timing || {}).load_s)} s, compute ${esc((r.timing || {}).compute_s)} s
     <br/>package versions: ${esc(Object.entries(r.versions || {}).map(([k, v]) => k + " " + v).join(", "))}`));
  (r.warnings || []).forEach(w => p.appendChild(el("div", "note", esc(w))));
  p.appendChild(renderOutputs(r.outputs));
  const d = el("details"); d.appendChild(el("summary", "muted", "raw JSON"));
  d.appendChild(el("pre", "", esc(JSON.stringify(r, null, 2))));
  p.appendChild(d);
  return p;
}

function renderOutputs(o) {
  const box = el("div");
  if (!o) return box;
  if (o.depiction_svg) { const d = el("div"); d.innerHTML = o.depiction_svg; box.appendChild(d); }
  const rows = [];
  const walk = (obj, prefix) => {
    Object.entries(obj).forEach(([k, v]) => {
      if (k === "depiction_svg" || k === "endpoints") return;
      if (v && typeof v === "object" && !Array.isArray(v) && "value" in v) {
        const val = Array.isArray(v.value) ? (v.value.length > 12 ? `[${v.value.length} values]` : JSON.stringify(v.value.map(x => Array.isArray(x) ? x.map(n => +n.toFixed(4)) : (typeof x === "number" ? +x.toFixed(5) : x)))) :
          (typeof v.value === "number" ? +v.value.toFixed(6) : JSON.stringify(v.value));
        rows.push([prefix + k, val, v.unit || "", v.definition || v.note || ""]);
      } else if (v && typeof v === "object" && !Array.isArray(v)) {
        if (k === "structure" || k === "initial_structure") { rows.push([prefix + k, `${v.formula || ""} · ${v.n_atoms || ""} atoms${v.volume_A3 ? " · V = " + v.volume_A3 + " Å³" : ""}`, "", ""]); return; }
        if (k === "trajectory") return;
        walk(v, prefix + k + ".");
      } else if (!Array.isArray(v)) rows.push([prefix + k, String(v), "", ""]);
      else rows.push([prefix + k, v.length > 12 ? `[${v.length} values]` : JSON.stringify(v), "", ""]);
    });
  };
  walk(o, "");
  if (rows.length) {
    const t = el("table", "", "<tr><th>Quantity</th><th>Value</th><th>Unit</th><th>Definition / note</th></tr>" +
      rows.map(r => `<tr><td>${esc(r[0])}</td><td>${esc(r[1])}</td><td>${esc(r[2])}</td><td class="muted">${esc(r[3])}</td></tr>`).join(""));
    box.appendChild(t);
  }
  if (o.trajectory && o.trajectory.time_fs) box.appendChild(sparkline(o.trajectory.time_fs, o.trajectory.potential_energy_eV, "potential energy (eV) vs time (fs)"));
  if (o.energy_trajectory && Array.isArray(o.energy_trajectory.value) && o.energy_trajectory.value.length > 1)
    box.appendChild(sparkline(o.energy_trajectory.value.map((_, i) => i), o.energy_trajectory.value, "energy (eV) during optimisation"));
  const struct = o.structure || {};
  if (struct.xyz || struct.cif) {
    const d = el("details"); d.appendChild(el("summary", "muted", "output structure"));
    d.appendChild(el("pre", "", esc(struct.cif || struct.xyz)));
    box.appendChild(d);
  }
  if (o.mapped_reaction_smiles) box.appendChild(el("pre", "", esc(o.mapped_reaction_smiles)));
  if (o.endpoints) {
    const t = el("table", "", "<tr><th>Endpoint</th><th>Value</th><th>Unit / meaning</th><th>Type</th></tr>" +
      Object.entries(o.endpoints).map(([k, v]) => `<tr><td>${esc(k)}</td><td>${esc(v.value)}</td><td>${esc(v.unit)}</td><td>${esc(v.type)}</td></tr>`).join(""));
    box.appendChild(el("h4", "", "Endpoints")); box.appendChild(t);
  }
  return box;
}

function sparkline(xs, ys, label) {
  const w = 560, h = 46, pad = 2;
  const mnY = Math.min(...ys), mxY = Math.max(...ys), mnX = Math.min(...xs), mxX = Math.max(...xs);
  const sx = x => pad + (mxX === mnX ? 0 : (x - mnX) / (mxX - mnX)) * (w - 2 * pad);
  const sy = y => h - pad - (mxY === mnY ? 0.5 : (y - mnY) / (mxY - mnY)) * (h - 2 * pad);
  const d = xs.map((x, i) => `${i ? "L" : "M"}${sx(x).toFixed(1)},${sy(ys[i]).toFixed(1)}`).join(" ");
  const box = el("div");
  box.appendChild(el("div", "muted", esc(label) + ` — min ${mnY.toFixed(4)}, max ${mxY.toFixed(4)}`));
  box.innerHTML += `<svg class="sparkline" viewBox="0 0 ${w} ${h}" preserveAspectRatio="none"><path d="${d}" fill="none" stroke="#1d4ed8" stroke-width="1.5"/></svg>`;
  return box;
}

function gotoRun(modelId, task) {
  document.querySelector('.tab[data-view="run"]').click();
  const ts = $("#run-task"); ts.value = task; ts.onchange().then(() => { $("#run-model").value = modelId; $("#run-model").onchange(); });
}

/* ------------------------------------------------------------------- compare */
function buildCompareTab() {
  const ts = $("#cmp-task"); taskOptions(ts, true);
  ts.onchange = async () => {
    const { data } = await api("/api/tasks/" + ts.value);
    const box = $("#cmp-models"); box.innerHTML = "";
    data.models.filter(m => m.runnable && m.executable_tasks.includes(ts.value)).forEach(m => {
      const l = el("label", "", `<input type="checkbox" value="${esc(m.id)}"/> ${esc(m.name)}`);
      box.appendChild(l);
    });
    inputForm($("#cmp-inputs"), taskById(ts.value), "cmp");
  };
  $("#cmp-go").onclick = doCompare;
  ts.onchange();
}

function gotoCompare(task, ids) {
  document.querySelector('.tab[data-view="compare"]').click();
  const ts = $("#cmp-task"); ts.value = task;
  Promise.resolve(ts.onchange()).then(() => {
    document.querySelectorAll("#cmp-models input").forEach(c => { c.checked = ids.includes(c.value); });
  });
}

async function doCompare() {
  const t = taskById($("#cmp-task").value);
  const ids = [...document.querySelectorAll("#cmp-models input:checked")].map(c => c.value);
  if (ids.length < 2) { alert("Select at least two models."); return; }
  const { inputs, params } = collect(t, "cmp");
  $("#cmp-spinner").classList.remove("hidden"); $("#cmp-go").disabled = true; $("#cmp-output").innerHTML = "";
  const { data } = await api("/api/compare", { model_ids: ids, task: t.id, inputs, params });
  $("#cmp-spinner").classList.add("hidden"); $("#cmp-go").disabled = false;
  $("#cmp-output").appendChild(renderCompare(data));
}

function renderCompare(d) {
  const p = el("div", "panel");
  p.appendChild(el("h3", "", `${esc(d.task.name)}`));
  (d.notes || []).forEach(n => p.appendChild(el("div", "caveat", esc(n))));
  (d.failed || []).forEach(f => p.appendChild(el("div", "note err", `<b>${esc(f.model_name)}</b> failed: ${esc((f.error || {}).message)}`)));

  (d.fields || []).forEach(f => {
    const sec = el("div");
    sec.appendChild(el("h4", "", `${esc(f.label)} <span class="muted">(${esc(f.unit)})</span>`));
    if (!f.comparable) {
      sec.appendChild(el("div", "note err", `<b>Not directly comparable.</b> ${esc(f.not_comparable_reason || "Only one model produced this field, or the runs differ in required context: " + f.requires_same.join(", "))}` +
        (f.groups && f.groups.length ? "<br/>groups: " + f.groups.map(g => esc(g.models.join(", ")) + " → " + esc(JSON.stringify(g.context))).join(" | ") : "")));
    }
    if (f.note) sec.appendChild(el("div", "muted", esc(f.note)));
    const fmt = v => Array.isArray(v) ? (v.length > 8 ? `[${v.length} values]` : JSON.stringify(v.map(x => Array.isArray(x) ? x.map(n => +n.toFixed(3)) : (typeof x === "number" ? +x.toFixed(4) : x)))) :
      (typeof v === "number" ? +v.toFixed(6) : JSON.stringify(v));
    sec.appendChild(el("table", "", "<tr><th>Model</th><th>Value</th></tr>" +
      f.values.map(v => `<tr><td>${esc(v.model_name)}</td><td>${esc(fmt(v.value))}</td></tr>`).join("")));
    if (f.spread) sec.appendChild(el("div", "muted",
      `spread: min ${f.spread.min.toFixed(5)}, max ${f.spread.max.toFixed(5)}, range ${f.spread.range.toFixed(5)} ${esc(f.unit)}` +
      (f.spread.stdev !== null && f.spread.stdev !== undefined ? `, stdev ${f.spread.stdev.toFixed(5)}` : "")));
    p.appendChild(sec);
  });

  p.appendChild(el("h4", "", "Model context"));
  p.appendChild(el("table", "", "<tr><th>Model</th><th>Version</th><th>Reference level of theory</th><th>Packages</th><th>Compute (s)</th><th>Benchmarks</th><th>Key limitations</th></tr>" +
    (d.models || []).map(m => `<tr><td>${esc(m.model_name)}</td><td>${esc(m.model_version)}</td><td>${esc(m.reference)}</td>
      <td class="muted">${esc(Object.entries(m.package_versions || {}).map(([k, v]) => k + " " + v).join(", "))}</td>
      <td>${esc((m.timing || {}).compute_s)}</td>
      <td class="muted">${(m.benchmarks || []).map(b => esc(`${b.metric} = ${b.value} (${b.dataset}, ${b.evidence})`)).join("<br/>") || "none recorded"}</td>
      <td class="muted">${(m.limitations || []).slice(0, 2).map(esc).join("<br/>")}</td></tr>`).join("")));

  const det = el("details"); det.appendChild(el("summary", "muted", "full run records (JSON)"));
  det.appendChild(el("pre", "", esc(JSON.stringify(d.runs || d, null, 2))));
  p.appendChild(det);
  return p;
}

boot();
