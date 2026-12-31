// Direct execution view: pick a task, fill in its input contract, run one model or compare several.
//
// The form is generated from the task's input_schema, which the API already publishes, so a new
// task needs no frontend change. Fields marked `param: true` in the schema go into `params`,
// everything else into `inputs` -- the same split the runner and the adapters use.

import { api, ApiError } from "./api.js";
import { el, clear, fmtNumber, fmtDuration, humanLabel } from "./dom.js";
import { runCard, jobFiles } from "./results.js";
import { reproducibilityCard } from "./provenance.js";
import { openModel, queryResult } from "./registry.js";

const PLACEHOLDERS = {
  smiles: "CC(=O)Oc1ccccc1C(=O)O",
  sequence: ">my_sequence\nMKKEIIEELKKLAEEAKKLAEEAKKW",
  reaction_smiles: "CCO.CC(=O)O>>CCOC(C)=O",
};

const LABELS = { image_base64: "Image", counts_csv: "Counts table", sbml: "SBML model", smiles_b: "Second SMILES",
  example_image: "Example image", example_dataset: "Example dataset" };
const niceLabel = (key) => LABELS[key] || humanLabel(key);

function fieldLabel(key, spec, oneOf = []) {
  return el("span", {}, [niceLabel(key), " ",
    spec.required ? el("span.tag.warn", { text: "required" })
      : oneOf.includes(key) ? el("span.tag.warn", { text: oneOf.length > 1 ? "one of these" : "required" })
        : el("span.hint", { text: "optional" })]);
}

/* One control per schema field. Returns { node, read() }. Shared with the workflow builder. */
export function control(key, spec, examples, onValue = () => {}) {
  const type = spec.type;
  if (type === "enum" && Array.isArray(spec.enum)) {
    const sel = el("select", {}, (spec.required ? [] : [el("option", { value: "", text: "(default)" })])
      .concat(spec.enum.map((v) => el("option", { value: v, text: v }))));
    return { node: sel, read: () => (sel.value === "" ? undefined : sel.value) };
  }
  if (type === "boolean") {
    const box = el("input", { type: "checkbox" });
    const wrap = el("label.field", { style: "display:flex;flex-direction:row;align-items:center;gap:6px" }, [box, "yes"]);
    return { node: wrap, read: () => (box.checked ? true : undefined) };
  }
  if (type === "number" || type === "integer") {
    const inp = el("input", { type: "number", step: type === "integer" ? "1" : "any",
                              placeholder: spec.required ? "required" : "default" });
    return { node: inp, read: () => (inp.value === "" ? undefined : Number(inp.value)) };
  }
  if (type === "array" || type === "object") {
    const inp = el("input", { type: "text", placeholder: type === "array" ? "[1, 2, 3]" : '{"k": 1}' });
    return {
      node: inp,
      read: () => {
        if (inp.value.trim() === "") return undefined;
        try { return JSON.parse(inp.value); } catch { throw new Error(`'${key}' must be valid JSON (${type})`); }
      },
    };
  }
  if (type === "image") {
    const file = el("input", { type: "file", accept: "image/png,image/tiff,.tif,.tiff" });
    const note = el("div.hint", { text: "PNG or TIFF; encoded in your browser and sent with the run." });
    let encoded;
    file.addEventListener("change", async () => {
      encoded = undefined;
      const f = file.files && file.files[0];
      if (!f) { note.textContent = "No image selected."; return; }
      note.textContent = `Reading ${f.name}…`;
      const buf = new Uint8Array(await f.arrayBuffer());
      let bin = "";
      for (let i = 0; i < buf.length; i += 0x8000) bin += String.fromCharCode(...buf.subarray(i, i + 0x8000));
      encoded = btoa(bin);
      note.textContent = `${f.name} — ${(f.size / 1024).toFixed(0)} kB ready.`;
    });
    return { node: el("div.stack", {}, [file, note]), read: () => encoded };
  }
  if (type === "string") {
    const inp = el("input", { type: "text", placeholder: spec.description || "" });
    inp.addEventListener("change", () => onValue());
    return { node: inp, read: () => (inp.value.trim() === "" ? undefined : inp.value.trim()) };
  }
  // text, smiles, sequence and anything else: a textarea with optional examples and a file picker
  const big = type === "text" || type === "sequence";
  const area = el("textarea", { rows: big ? 7 : 2, placeholder: PLACEHOLDERS[type] || spec.description || "" });
  const bits = [area];
  area.addEventListener("change", () => onValue());
  if (big) {
    const file = el("input", { type: "file", accept: ".cif,.xyz,.pdb,.msh,.fasta,.fa,.txt,.xml,.sbml,.csv,.poscar,.vasp" });
    file.addEventListener("change", async () => {
      const f = file.files && file.files[0];
      if (f) { area.value = await f.text(); onValue(); }
    });
    bits.push(el("div.rowgap", {}, [el("span.hint", { text: "or load a file:" }), file]));
  }
  let ex = examples && examples[key];
  // a protein-only field is not offered crystal files as examples
  if (ex && /\bPDB\b/.test(spec.description || "") && !/CIF|XYZ|POSCAR/.test(spec.description || "")) {
    ex = Object.fromEntries(Object.entries(ex).filter(([name]) => name.endsWith(".pdb")));
  }
  if (ex && Object.keys(ex).length) {
    bits.push(el("div.rowgap", {}, [el("span.hint", { text: "examples:" })].concat(
      Object.entries(ex).slice(0, 8).map(([name, value]) =>
        el("button.btn.small", { text: name, onclick: () => { area.value = value; onValue(); } })))));
  }
  return { node: el("div.stack", {}, bits), read: () => (area.value.trim() === "" ? undefined : area.value) };
}

export async function loadExamples() {
  try {
    const ex = await api.examples();
    const bio = ex.biological || {};
    const pdb = Object.fromEntries(Object.entries(bio).filter(([k]) => k.endsWith(".pdb")));
    const fasta = Object.fromEntries(Object.entries(bio).filter(([k]) => k.endsWith(".fasta")));
    return {
      structure: { ...(ex.structures || {}), ...pdb },
      receptor: pdb,
      smiles: ex.smiles || {},
      reaction_smiles: ex.reactions || {},
      sequence: fasta,
      sequence_a: fasta,
      sequence_b: fasta,
    };
  } catch { return {}; }
}


const RECENT_KEY = "scicore.recentJobs";
const recentJobs = () => { try { return JSON.parse(localStorage.getItem(RECENT_KEY) || "[]"); } catch { return []; } };
const saveRecent = (list) => { try { localStorage.setItem(RECENT_KEY, JSON.stringify(list.slice(0, 8))); } catch { /* private mode */ } };
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

export async function runView(app) {
  const root = el("div.pad");
  const examples = await loadExamples();
  const preset = app.runPreset || null;      // set by "Run this" in discovery, and by parked-model alternatives
  app.runPreset = null;

  const tasksAll = (app.meta.tasks || []).filter((t) => t.n_executable > 0);
  const taskSel = el("select", {});
  const modelBox = el("div.stack");
  const formHost = el("div");
  const out = el("div");
  const caveat = el("div");
  const suggestOut = el("div");
  const recentBox = el("div");
  let controls = [];
  let current = null;                        // { detail, checks }

  const tasksForDiscipline = () =>
    tasksAll.filter((t) => !app.discipline || t.discipline === app.discipline || (preset && t.id === preset.task));

  function fillTasks() {
    clear(taskSel);
    const list = tasksForDiscipline();
    if (!list.length) {
      taskSel.append(el("option", { value: "", text: "no executable task in this discipline" }));
      return;
    }
    const byCat = new Map();
    for (const t of list) {
      if (!byCat.has(t.category)) byCat.set(t.category, []);
      byCat.get(t.category).push(t);
    }
    for (const [cat, ts] of byCat) {
      const group = el("optgroup", { label: cat });
      for (const t of ts) group.append(el("option", { value: t.id, text: t.name }));
      taskSel.append(group);
    }
  }

  /* ---------------------------------------------------------------- model cards */

  function modelCard(m, runtime, box) {
    const rd = m.readiness || { ready: true };
    const rt = runtime && runtime[m.id];
    const lim = (m.limitations || []).slice(0, 3);
    const notReady = !rd.ready;
    return el("div.card", { style: notReady ? "opacity:.75" : "" }, [
      el("div.card-head", {}, [
        el("label.field", { style: "display:flex;flex-direction:row;align-items:center;gap:8px" }, [box, el("b", { text: m.name })]),
        el("span.spacer", { style: "flex:1" }),
        notReady ? el("span.tag.warn", { text: "not set up on this server" }) : el("span.tag.ok", { text: "ready to run" }),
        el("button.btn.small", { text: "full record", onclick: () => openModel(app, m.id) }),
      ]),
      el("div.card-body", {}, [
        el("div.small", { text: m.description || "" }),
        notReady ? el("div.notice.warn", { style: "margin-top:8px", text: "This model cannot run on this server right now. That is a server setup issue, not a problem with your data. Choose another model, or ask the administrator to finish setting this one up." }) : null,
        el("div.hint", { style: "margin-top:6px" , text: [
          rt ? `Reference run: ${rt.seconds < 1 ? "under a second" : fmtDuration(rt.seconds)} on ${rt.measured_on}; yours will vary with input size.` : null,
          rd.weights === "first_use" ? "The first run on this server downloads the model's trained parameters once; later runs reuse them." : null,
        ].filter(Boolean).join(" ") }),
        lim.length ? el("details.disc", {}, [el("summary", { text: `What to keep in mind (${lim.length})` }),
          el("ul.plain.small", {}, lim.map((l) => el("li", { text: l })))]) : null,
      ].filter(Boolean)),
    ]);
  }

  /* ---------------------------------------------------------------- the task and its form */

  async function onTask(wantModel = null) {
    clear(modelBox).append(el("span.spin"));
    clear(formHost);
    clear(caveat);
    clear(out);
    clear(suggestOut);
    const taskId = taskSel.value;
    if (!taskId) { clear(modelBox); return; }
    let detail;
    try {
      detail = await api.task(taskId);
    } catch (e) {
      clear(modelBox).append(el("div.notice.bad", { text: e.message }));
      return;
    }
    const executable = new Set(detail.executable || []);
    const models = (detail.models || []).filter((m) => executable.has(m.id));
    const ready = models.filter((m) => (m.readiness || { ready: true }).ready);

    clear(modelBox);
    modelBox.append(el("div.hint", { text: !models.length ? "No model here can do this yet."
      : models.length === 1 ? "One model does this task here."
        : `${models.length} models do this task here. Tick two or more to run them side by side and compare.` }));
    const checks = models.map((m) => {
      const box = el("input", { type: "checkbox", value: m.id, style: "width:auto" });
      if (!(m.readiness || { ready: true }).ready) box.disabled = true;
      box.addEventListener("change", syncRunButton);
      return { id: m.id, box, node: modelCard(m, detail.reference_runtime, box) };
    });
    const first = checks.find((c) => c.id === wantModel && !c.box.disabled) || checks.find((c) => !c.box.disabled);
    if (first) first.box.checked = true;
    modelBox.append(el("div.stack", {}, checks.map((c) => c.node)));
    current = { detail, checks };

    // the form
    controls = Object.entries(detail.input_schema || {}).map(([key, spec]) => {
      const status = el("div.small", { style: "min-height:0" });
      const c = control(key, spec, examples, () => checkField(detail.id, key, status));
      return { key, spec, status, ...c };
    });
    const oneOf = detail.provide_one_of || [];
    const requiredKeys = controls.filter((c) => c.spec.required).map((c) => niceLabel(c.key).toLowerCase());
    const fieldNode = ({ key, spec, node, status }) => el("label.field", {}, [
      el("span", {}, [fieldLabel(key, spec, oneOf), el("span.hint", { text: ` — ${spec.description || spec.type}` })]),
      node, status,
    ]);
    const main = controls.filter((c) => c.spec.required || !c.spec.param);
    const settings = controls.filter((c) => !(c.spec.required || !c.spec.param));
    formHost.append(...[
      el("h3", { style: "margin:16px 0 4px", text: "Your input" }),
      el("p.hint", { text: detail.description }),
      requiredKeys.length ? el("p.hint", { text: `You must provide: ${requiredKeys.join(", ")}. Everything else is optional and has a sensible default.` })
        : oneOf.length ? el("p.hint", { text: `${oneOf.length > 1 ? `Provide at least one of: ${oneOf.map((k) => niceLabel(k).toLowerCase()).join(", ")}` : `Provide ${niceLabel(oneOf[0]).toLowerCase()}`}. Everything else is optional and has a sensible default.` }) : null,
      el("div.stack", {}, main.map(fieldNode)),
      settings.length ? el("details.disc", { style: "margin-top:10px" }, [
        el("summary", { text: `Settings (${settings.length}, all optional)` }),
        el("div.stack", { style: "margin-top:8px" }, settings.map(fieldNode)),
      ]) : null,
      el("div.hint", { style: "margin-top:8px", text: `You get back: ${detail.output_description}` }),
    ].filter(Boolean));
    if (detail.comparison_caveat) {
      caveat.append(el("div.notice.warn", { text: detail.comparison_caveat }));
    }
    syncRunButton();
    if (!ready.length && models.length) {
      out.append(el("div.notice.warn", { text: "None of the models for this task are set up on this server at the moment, so there is nothing to run. Ask the administrator, or choose another task." }));
    }
  }

  function selectedModels() {
    return current ? current.checks.filter((c) => c.box.checked && !c.box.disabled).map((c) => c.id) : [];
  }

  function syncRunButton() {
    const n = selectedModels().length;
    runBtn.disabled = n === 0;
    runBtn.textContent = n > 1 ? `Run and compare ${n} models` : "Run";
  }

  // Tell the researcher what a pasted or uploaded file was recognised as, or what is wrong with it,
  // before they press Run. The server does the checking, so the rules are the ones the run will use.
  async function checkField(taskId, key, status) {
    const c = controls.find((x) => x.key === key);
    let v;
    try { v = c.read(); } catch { return; }
    clear(status);
    if (typeof v !== "string" || c.spec.type === "image") return;
    try {
      const res = await api.preflight({ task: taskId, inputs: { [key]: v }, params: {} });
      const problem = res.fields[key];
      const info = res.detected[key];
      if (problem) status.append(el("span.field-error", { style: "color:var(--bad)", text: problem }));
      else if (info) status.append(el("span", { style: "color:var(--ok)", text: `Recognised: ${info.summary}.` }));
    } catch { /* the real submission will report it */ }
  }

  function collect() {
    const inputs = {};
    const params = {};
    for (const { key, spec, read } of controls) {
      const v = read();
      if (v === undefined) continue;
      (spec.param ? params : inputs)[key] = v;
    }
    return { inputs, params };
  }

  function markFields(fields) {
    let first = null;
    for (const c of controls) {
      for (const old of c.status.querySelectorAll(".field-error")) old.remove();
      if (fields[c.key]) {
        c.status.append(el("span.field-error", { style: "color:var(--bad)", text: fields[c.key] }));
        const det = c.status.closest("details");
        if (det) det.open = true;
        first = first || c.status;
      }
    }
    if (first) first.scrollIntoView({ block: "center", behavior: "smooth" });
  }

  /* ---------------------------------------------------------------- submit, follow, show */

  function useAlternative(a) {
    if (!current) return;
    for (const c of current.checks) c.box.checked = c.id === a.id && !c.box.disabled;
    syncRunButton();
    clear(out).append(el("div.notice.info", { text: `Switched to ${a.name}. Press Run to use it.` }));
  }

  function rejected(e) {
    const b = (e instanceof ApiError && e.body) || {};
    if (b.fields) {
      const { _request, ...fields } = b.fields;
      markFields(fields);
      clear(out).append(el("div.notice.bad", {}, [
        el("div", { text: b.message || "Some inputs need attention." }),
        _request ? el("div.small", { text: _request }) : null,
        Object.keys(fields).length ? el("ul", {}, Object.entries(fields).map(([k, m]) => el("li", { text: `${niceLabel(k)}: ${m}` }))) : null,
        el("div.small.muted", { text: "Nothing was run." }),
      ].filter(Boolean)));
      return;
    }
    clear(out).append(el("div.notice.bad", {}, [
      el("div", { text: e.message }),
      b.why ? el("div.small", { style: "margin-top:4px", text: b.why }) : null,
      b.what_to_do ? el("div.small", { style: "margin-top:4px", text: b.what_to_do }) : null,
      (b.alternatives || []).length ? el("div.rowgap", { style: "margin-top:6px" }, [el("span.hint", { text: "These run this task here:" })].concat(
        b.alternatives.map((a) => el("button.btn.small", { text: a.name, onclick: () => useAlternative(a) })))) : null,
      b.for_administrator ? el("details.disc", { style: "margin-top:6px" }, [el("summary", { text: "Technical detail (for the administrator)" }), el("pre.log", { text: b.for_administrator })]) : null,
    ].filter(Boolean)));
  }

  async function execute() {
    const modelIds = selectedModels();
    if (!current || !modelIds.length) { clear(out).append(el("div.notice.warn", { text: "Tick at least one model that is ready to run." })); return; }
    markFields({});
    let payload;
    try { payload = collect(); } catch (e) { clear(out).append(el("div.notice.bad", { text: e.message })); return; }
    clear(out).append(el("span.spin"));
    runBtn.disabled = true;
    try {
      const job = await api.submitJob({ task: current.detail.id, model_ids: modelIds, ...payload });
      saveRecent([{ id: job.id, task: job.task_name, models: job.model_ids, at: Date.now() }, ...recentJobs()]);
      paintRecent();
      await follow(job.id);
    } catch (e) {
      rejected(e);
    } finally {
      syncRunButton();
    }
  }

  // Poll the job and say only what is true: waiting, running for N seconds, or done.
  async function follow(jobId) {
    const line = el("div.rowgap", { style: "align-items:center" });
    clear(out).append(line);
    for (let i = 0; root.isConnected; i++) {
      let job;
      try {
        job = await api.job(jobId);
      } catch (e) {
        clear(out).append(el("div.notice.bad", { text: e instanceof ApiError && e.status === 404
          ? "This job is no longer on the server. Results are kept for two weeks." : e.message }));
        saveRecent(recentJobs().filter((j) => j.id !== jobId));
        paintRecent();
        return;
      }
      if (job.status === "succeeded" || job.status === "failed") { showJob(job); return; }
      clear(line).append(el("span.spin"), el("span", { text: job.status === "queued"
        ? `Waiting in the queue (position ${job.queue_position}, ${Math.round(job.waiting_s)} s so far). The server is running other jobs.`
        : `Running for ${Math.round(job.running_s || 0)} s. This model does not report progress, so no percentage is shown.` +
          (job.kind === "compare" ? " Models run one after another." : "") }));
      await sleep(i < 30 ? 800 : 2000);
    }
  }

  function showJob(job) {
    clear(out);
    const took = job.running_s !== undefined ? `Finished in ${fmtDuration(job.running_s)}` : "Finished";
    const waited = job.waited_s > 1 ? `, after ${fmtDuration(job.waited_s)} in the queue` : "";
    out.append(el("div.hint", { text: `${took}${waited}. Job ${job.id}.` }));
    if (job.kind === "run") out.append(runCard(job.result, { onAlternative: useAlternative }));
    else out.append(comparisonView(app, job.result));
    const files = jobFiles(job);
    if (files) out.append(files);
    out.append(reproducibilityCard(job, { onNewJob: (fresh) => follow(fresh.id) }));
    if (app.refreshSessions) app.refreshSessions();
  }

  function paintRecent() {
    clear(recentBox);
    const list = recentJobs();
    if (!list.length) return;
    recentBox.append(el("hr.sep"), el("h3", { text: "Your recent runs" }),
      el("p.hint", { text: "Kept on the server for two weeks. Open one to see its results and files again." }),
      el("div.stack", {}, list.map((j) => el("div.rowgap", { style: "align-items:center" }, [
        el("button.btn.small", { text: "open", onclick: () => follow(j.id) }),
        el("span", { text: `${j.task} — ${(j.models || []).join(", ")}` }),
        el("span.hint", { text: new Date(j.at).toLocaleString() }),
      ]))));
  }

  /* ---------------------------------------------------------------- discover by objective */

  const objective = el("input", { type: "search", style: "flex:1;min-width:260px",
    placeholder: "Or describe what you want to find out, e.g. “which residues contact each other in my protein?”" });
  async function suggest() {
    if (!objective.value.trim()) return;
    clear(suggestOut).append(el("span.spin"));
    try {
      const res = await api.query(objective.value, { limit: 6, onlyRunnable: false, useLlm: app.useLlm });
      clear(suggestOut).append(queryResult(app, res, {
        onUse: async (r) => {
          const opt = [...taskSel.options].find((o) => o.value === r.task);
          if (!opt) { app.runPreset = { task: r.task, model: r.model_id }; app.go("run"); return; }
          taskSel.value = r.task;
          await onTask(r.model_id);
          taskSel.scrollIntoView({ behavior: "smooth", block: "start" });
        },
      }));
    } catch (e) {
      clear(suggestOut).append(el("div.notice.bad", { text: e.message }));
    }
  }
  objective.addEventListener("keydown", (e) => { if (e.key === "Enter") suggest(); });

  const runBtn = el("button.btn.primary", { text: "Run", onclick: execute });

  fillTasks();
  if (preset && [...taskSel.options].some((o) => o.value === preset.task)) taskSel.value = preset.task;
  taskSel.addEventListener("change", () => onTask());
  root.append(
    el("p.hint", { text: "Choose what you want to compute, give it your data, and press Run. The model runs on the server: there is nothing to install. Tick several models to run them side by side." }),
    el("div.filters", {}, [objective, el("button.btn", { text: "Suggest", onclick: suggest })]),
    suggestOut,
    el("div.filters", { style: "margin-top:12px" }, [el("label.field", {}, ["Task", taskSel])]),
    modelBox,
    formHost,
    caveat,
    el("div.rowgap", { style: "margin:14px 0" }, [runBtn]),
    out,
    recentBox,
  );
  paintRecent();
  await onTask(preset ? preset.model : null);
  return root;
}

/* ------------------------------------------------------------------ comparison */

export function comparisonView(app, res) {
  const bits = [];
  bits.push(el("h3", { text: `${res.task.name} — ${res.models.length} model${res.models.length === 1 ? "" : "s"} succeeded` }));
  if ((res.failed || []).length) {
    bits.push(el("div.notice.bad", {}, [
      el("div", { text: `${res.failed.length} model${res.failed.length === 1 ? "" : "s"} failed:` }),
      el("ul", {}, res.failed.map((f) => el("li", { text: `${f.model_name}: ${(f.error || {}).message || "unknown error"}` }))),
    ]));
  }

  for (const f of res.fields || []) {
    const rows = (f.values || []).map((v) => el("tr", {}, [
      el("td", { text: v.model_name }),
      el("td.n", { text: Array.isArray(v.value) ? `${v.value.length} values` : fmtNumber(v.value) }),
    ]));
    bits.push(el("div.card", {}, [
      el("div.card-head", {}, [
        el("h4", { text: f.label }),
        el("span.tag.mono", { text: f.unit }),
        el("span.spacer", { style: "flex:1" }),
        f.comparable ? el("span.tag.ok", { text: "comparable" })
          : el("span.tag.warn", { text: (f.values || []).length < 2 ? "only one value" : "not comparable" }),
      ]),
      el("div.card-body", {}, [
        el("div.table-wrap", {}, [el("table.data", {}, [
          el("thead", {}, el("tr", {}, ["Model", "Value"].map((h) => el("th", { text: h })))),
          el("tbody", {}, rows),
        ])]),
        f.spread ? el("div.hint", { style: "margin-top:6px",
          text: `Range ${fmtNumber(f.spread.min)} to ${fmtNumber(f.spread.max)} (spread ${fmtNumber(f.spread.range)}), mean ${fmtNumber(f.spread.mean)}.` }) : null,
        f.not_comparable_reason ? el("div.notice.warn", { style: "margin-top:6px", text: f.not_comparable_reason }) : null,
        f.note ? el("div.hint", { style: "margin-top:6px", text: f.note }) : null,
        (f.requires_same || []).length ? el("div.hint", { text: `Comparable only when these match: ${f.requires_same.join(", ")}.` }) : null,
      ]),
    ]));
  }

  if ((res.notes || []).length) {
    bits.push(el("div.notice.warn", {}, [el("ul", {}, res.notes.map((n) => el("li", { text: n })))]));
  }
  if ((res.models || []).length) {
    bits.push(el("div.table-wrap", {}, [el("table.data", {}, [
      el("thead", {}, el("tr", {}, ["Model", "Version", "Load", "Compute"].map((h) => el("th", { text: h })))),
      el("tbody", {}, res.models.map((m) => el("tr.clickable", { onclick: () => openModel(app, m.model_id) }, [
        el("td", { text: m.model_name }),
        el("td.n", { text: m.model_version || "—" }),
        el("td.n", { text: fmtDuration((m.timing || {}).load_s) }),
        el("td.n", { text: fmtDuration((m.timing || {}).compute_s) }),
      ]))),
    ])]));
  }
  for (const r of res.runs || []) {
    bits.push(runCard(r, { compact: true }));
  }
  return el("div.stack", {}, bits);
}
