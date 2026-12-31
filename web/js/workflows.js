// Workflows: connect several models into one piece of work, run it, and read every step.
//
// The builder is deliberately a list of steps rather than a drawing canvas. What a researcher has
// to get right is which output feeds which input, and a list says that in words: each field that
// can be filled from an earlier step gets a dropdown holding only the outputs that are actually
// compatible, with the reason the hand-over is valid written next to it. The refusals are shown
// too, so a connection that cannot be made says why instead of disappearing.
//
// Every form control is the same one the single-model page uses, generated from the task's input
// schema, so a new task needs no change here.

import { api, ApiError } from "./api.js";
import { el, clear, fmtDuration, humanLabel, disclosure } from "./dom.js";
import { runCard } from "./results.js";
import { reproducibilityCard } from "./provenance.js";
import { control, loadExamples } from "./run.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const STATUS_TAG = { succeeded: "ok", reused: "ok", failed: "bad", skipped: "warn" };
const tag = (status) => `span.tag${STATUS_TAG[status] ? "." + STATUS_TAG[status] : ""}`;
const STATUS_WORD = {
  succeeded: "completed", failed: "failed", skipped: "not run", running: "running",
  queued: "waiting", reused: "kept from the earlier run",
};

let GRAPH = null;          // the compatibility graph, fetched once

async function graph() {
  if (!GRAPH) GRAPH = await api.workflowCompatibility();
  return GRAPH;
}

/* ------------------------------------------------------------------ helpers */

/** Which (step, port) pairs in `steps` can fill `field` of `task`. */
function sourcesFor(g, steps, upto, task, fieldName) {
  const sinks = (g.tasks[task] || {}).sinks || [];
  const dests = sinks.filter((s) => s.field === fieldName);
  const out = [];
  for (const prior of steps.slice(0, upto)) {
    if (!prior.task) continue;
    for (const port of (g.tasks[prior.task] || {}).ports || []) {
      for (const dest of dests) {
        const conv = g.converters.find((c) => c.from === port.kind && c.to === dest.kind);
        if (!conv) continue;
        if (dest.periodic === true && port.known && port.known.periodic === false) continue;
        if (dest.periodic === false && port.known && port.known.periodic === true) continue;
        if (dest.needs_backbone && port.kind === "structure.atomic") continue;
        out.push({ step: prior.id, port: port.name, label: `${prior.id} · ${port.label}`,
                   why: conv.why_valid, converter: conv.name, description: port.description });
      }
    }
  }
  return out;
}

/** The refusals worth telling the researcher about for the fields of this task. */
function refusalsFor(g, steps, upto, task) {
  const sinks = (g.tasks[task] || {}).sinks || [];
  const seen = new Set();
  const out = [];
  for (const prior of steps.slice(0, upto)) {
    for (const port of (g.tasks[prior.task] || {}).ports || []) {
      for (const dest of sinks) {
        const key = `${port.kind}>${dest.kind}`;
        if (seen.has(key)) continue;
        const r = g.refusals.find((x) => x.from === port.kind && x.to === dest.kind);
        if (!r) continue;
        seen.add(key);
        out.push({ ...r, from_label: `${prior.id} · ${port.label}`, field: dest.field });
      }
    }
  }
  return out;
}

function stepHead(step, n) {
  return el("div.card-head", {}, [
    el("h4", { text: `Step ${n}${step.id ? ` · ${step.id}` : ""}` }),
    el("span.spacer"),
  ]);
}

/* ------------------------------------------------------------------ the view */

export async function workflowsView(app) {
  const root = el("div.pad");
  const g = await graph();
  const examples = await loadExamples();
  const tasks = (app.meta.tasks || []).filter((t) => t.n_executable > 0);

  const listHost = el("div.stack");
  const buildHost = el("div.stack");
  const runHost = el("div.stack");

  root.append(
    el("p.hint", { text: "A workflow runs several models as one piece of work and hands each step's "
      + "output to the next. A connection is only offered where the data one step produces is what the "
      + "next one needs; everything that is passed on is checked before it is used, and what was done to "
      + "it is recorded with the result." }),
    listHost, buildHost, runHost);

  /* ---------------------------------------------------------------- saved and built-in */
  async function paintList() {
    clear(listHost);
    let res;
    try { res = await api.workflows(); } catch (e) { listHost.append(el("div.notice.bad", { text: e.message })); return; }
    const shown = (res.workflows || []).filter((w) => !app.discipline || w.disciplines.includes(app.discipline));
    listHost.append(el("div.card", {}, [
      el("div.card-head", {}, [el("h4", { text: "Workflows you can run" }),
        el("span.hint", { text: `${shown.length} of ${res.count}` })]),
      el("div.card-body", {}, shown.length ? shown.map((w) => el("div.stack", { style: "margin-bottom:14px" }, [
        el("div.rowgap", { style: "align-items:baseline" }, [
          el("b", { text: w.name }),
          el("span.tag", { text: w.source === "builtin" ? "built in" : "saved here" }),
          w.disciplines.map((d) => el("span.tag", { text: d })),
          el("span.spacer"),
          w.runnable ? el("button.btn.small.primary", { text: "Run", onclick: () => start({ workflow_id: w.id }) })
            : el("span.tag.bad", { text: "cannot run here" }),
          w.source === "saved" ? el("button.btn.small", { text: "Delete", onclick: async () => {
            await api.deleteWorkflow(w.id); paintList();
          } }) : null,
          el("button.btn.small", { text: "Open in the builder", onclick: () => openInBuilder(w) }),
        ].flat().filter(Boolean)),
        el("div.small.muted", { text: w.description || "" }),
        el("div.small", {}, [el("span.muted", { text: "Order: " }),
          (w.order || []).map((lvl, i) => el("span", { text: `${i ? " → " : ""}${lvl.join(" + ")}` }))].flat()),
        w.problems && w.problems.length ? el("div.notice.bad", {}, w.problems.map((p) => el("div.small", { text: p }))) : null,
      ].filter(Boolean))) : [el("div.side-empty", { text: "No workflow for this discipline yet. Build one below." })]),
    ]));
  }

  /* ---------------------------------------------------------------- builder */
  const builder = { name: "", description: "", steps: [] };

  function openInBuilder(w) {
    builder.name = `${w.name} (copy)`;
    builder.description = w.description;
    builder.steps = (w.steps || []).map((s) => ({
      id: s.id, task: s.task, model_id: s.model_id,
      inputs: { ...s.inputs }, params: { ...s.params },
      sources: Object.fromEntries((s.sources || []).map((x) => [x.field, `${x.step}|${x.port}`])),
    }));
    paintBuilder();
    buildHost.scrollIntoView({ behavior: "smooth", block: "start" });
  }

  function addStep() {
    const n = builder.steps.length + 1;
    builder.steps.push({ id: `step${n}`, task: "", model_id: "", inputs: {}, params: {}, sources: {} });
    paintBuilder();
  }

  function definition() {
    return {
      name: builder.name || "Untitled workflow",
      description: builder.description,
      steps: builder.steps.map((s) => ({
        id: s.id, task: s.task, model: s.model_id, inputs: s.inputs, params: s.params,
        sources: Object.fromEntries(Object.entries(s.sources)
          .filter(([, v]) => v)
          .map(([field, v]) => [field, { step: v.split("|")[0], port: v.split("|")[1] }])),
      })),
    };
  }

  function paintBuilder() {
    clear(buildHost);
    const head = el("div.card-head", {}, [el("h4", { text: "Build a workflow" }), el("span.spacer"),
      el("button.btn.small", { text: "Add a step", onclick: addStep })]);
    const body = el("div.card-body.stack");

    const nameInput = el("input", { type: "text", value: builder.name, placeholder: "What this workflow is for" });
    nameInput.addEventListener("input", () => { builder.name = nameInput.value; });
    const descInput = el("textarea", { rows: 2, placeholder: "What a reader should know about it" });
    descInput.value = builder.description || "";
    descInput.addEventListener("input", () => { builder.description = descInput.value; });
    body.append(el("label.field", {}, [el("span", { text: "Name" }), nameInput]),
                el("label.field", {}, [el("span", { text: "Description" }), descInput]));

    builder.steps.forEach((step, i) => body.append(stepCard(step, i)));
    if (!builder.steps.length) body.append(el("div.side-empty", { text: "No steps yet. Add one to begin." }));

    const report = el("div.stack");
    body.append(el("div.rowgap", {}, [
      el("button.btn", { text: "Check the connections", onclick: async () => {
        clear(report).append(el("span.spin"));
        try {
          const v = await api.validateWorkflow(definition());
          clear(report).append(validationCard(v));
        } catch (e) { clear(report).append(el("div.notice.bad", { text: e.message })); }
      } }),
      el("button.btn.primary", { text: "Run this workflow", onclick: () => start({ workflow: definition() }) }),
      el("button.btn", { text: "Save it", onclick: async () => {
        clear(report).append(el("span.spin"));
        try {
          const saved = await api.saveWorkflow(definition());
          clear(report).append(el("div.notice.ok", { text: `Saved as '${saved.id}'. It is in the list above and can be run again at any time.` }));
          paintList();
        } catch (e) { clear(report).append(el("div.notice.bad", { text: e.message })); }
      } }),
    ]), report);

    buildHost.append(el("div.card", {}, [head, body]));
  }

  function stepCard(step, index) {
    const card = el("div.card", { style: "margin-top:10px" }, []);
    const head = stepHead(step, index + 1);
    head.append(el("button.btn.small", { text: "Remove", onclick: () => {
      builder.steps.splice(index, 1);
      // a later step that read from it loses that connection rather than keeping a dangling one
      for (const s of builder.steps) {
        for (const [f, v] of Object.entries(s.sources)) if (v && v.split("|")[0] === step.id) s.sources[f] = "";
      }
      paintBuilder();
    } }));
    const body = el("div.card-body.stack");

    const idInput = el("input", { type: "text", value: step.id, placeholder: "short_name" });
    idInput.addEventListener("change", () => {
      const old = step.id;
      step.id = idInput.value.trim();
      for (const s of builder.steps) {
        for (const [f, v] of Object.entries(s.sources)) {
          if (v && v.split("|")[0] === old) s.sources[f] = `${step.id}|${v.split("|")[1]}`;
        }
      }
      paintBuilder();
    });

    const choices = tasks.filter((t) => !app.discipline || t.discipline === app.discipline);
    const taskSel = el("select", {}, [el("option", { value: "", text: "Choose a task…" })].concat(
      choices.map((t) => el("option", { value: t.id, text: `${t.name} — ${t.discipline}`, selected: t.id === step.task }))));
    taskSel.addEventListener("change", () => {
      step.task = taskSel.value; step.model_id = ""; step.inputs = {}; step.params = {}; step.sources = {};
      paintBuilder();
    });

    body.append(el("div.grid2", {}, [
      el("label.field", {}, [el("span", { text: "Step name (names its result files)" }), idInput]),
      el("label.field", {}, [el("span", { text: "Task" }), taskSel]),
    ]));

    if (!step.task) { card.append(head, body); return card; }

    const models = ((app.meta.tasks || []).find((t) => t.id === step.task) || {});
    const modelSel = el("select", {}, [el("option", { value: "", text: "Choose a model…" })]);
    api.task(step.task).then((detail) => {
      for (const m of detail.models.filter((x) => detail.executable.includes(x.id))) {
        modelSel.append(el("option", { value: m.id, text: `${m.name} ${m.version}`, selected: m.id === step.model_id }));
      }
      clear(fieldsHost).append(fields(detail, step, index));
    }).catch((e) => clear(fieldsHost).append(el("div.notice.bad", { text: e.message })));
    modelSel.addEventListener("change", () => { step.model_id = modelSel.value; });

    const fieldsHost = el("div.stack", {}, [el("span.spin")]);
    body.append(el("label.field", {}, [el("span", { text: `Model (${models.n_executable || 0} execute this task here)` }), modelSel]),
                fieldsHost);
    card.append(head, body);
    return card;
  }

  /** One row per input field: either a connection to an earlier step, or a control to type into. */
  function fields(detail, step, index) {
    const host = el("div.stack");
    const oneOf = detail.provide_one_of || [];
    for (const [key, spec] of Object.entries(detail.input_schema)) {
      if (key === "format") continue;
      const options = spec.param ? [] : sourcesFor(g, builder.steps, index, step.task, key);
      const row = el("div.field");
      row.append(el("span", {}, [humanLabel(key), " ",
        spec.required ? el("span.tag.warn", { text: "required" })
          : oneOf.includes(key) ? el("span.tag.warn", { text: oneOf.length > 1 ? "one of these" : "required" })
            : el("span.hint", { text: "optional" })]));
      if (spec.description) row.append(el("div.small.muted", { text: spec.description }));

      if (options.length) {
        const ctrlWrap = el("div");
        const c = control(key, spec, examples);
        if (step.inputs[key] !== undefined) {
          const node = c.node.querySelector ? (c.node.querySelector("textarea,input,select") || c.node) : c.node;
          if (node && "value" in node) node.value = step.inputs[key];
        }
        ctrlWrap.append(c.node);
        const sel = el("select", {}, [el("option", { value: "", text: "— type it in below —" })].concat(
          options.map((o) => el("option", { value: `${o.step}|${o.port}`, text: `from ${o.label}`,
            selected: step.sources[key] === `${o.step}|${o.port}` }))));
        const why = el("div.small.muted");
        const sync = () => {
          step.sources[key] = sel.value;
          const chosen = options.find((o) => `${o.step}|${o.port}` === sel.value);
          clear(why);
          if (chosen) {
            why.append(el("div", {}, [el("b", { text: `${chosen.converter}. ` }), chosen.why]));
            ctrlWrap.style.display = "none";
          } else {
            ctrlWrap.style.display = "";
          }
        };
        sel.addEventListener("change", sync);
        row.append(sel, why, ctrlWrap);
        step._read = step._read || {};
        step._read[key] = () => (step.sources[key] ? undefined : c.read());
        sync();
      } else {
        const c = control(key, spec, examples);
        const existing = step.inputs[key] !== undefined ? step.inputs[key] : step.params[key];
        if (existing !== undefined) {
          const node = c.node.querySelector ? (c.node.querySelector("textarea,input,select") || c.node) : c.node;
          if (node && "value" in node) node.value = existing;
        }
        row.append(c.node);
        step._read = step._read || {};
        step._read[key] = () => c.read();
      }
      // reading the controls back into the definition happens whenever the definition is built
      host.append(row);
    }

    const refs = refusalsFor(g, builder.steps, index, step.task);
    if (refs.length) {
      host.append(disclosure(`${refs.length} connection${refs.length === 1 ? "" : "s"} that cannot be made here`, () =>
        el("div.stack", {}, refs.map((r) => el("div.notice.warn", {}, [
          el("div.small", {}, [el("b", { text: `${r.from_label} → ${r.field}: ` }), r.why]),
          r.instead ? el("div.small.muted", { text: r.instead }) : null,
        ].filter(Boolean))))));
    }

    // the step keeps its typed values up to date as the researcher moves through the form
    host.addEventListener("change", () => {
      step.inputs = {}; step.params = {};
      for (const [key, read] of Object.entries(step._read || {})) {
        let v;
        try { v = read(); } catch { v = undefined; }
        if (v === undefined) continue;
        (detail.input_schema[key] || {}).param ? (step.params[key] = v) : (step.inputs[key] = v);
      }
    });
    return host;
  }

  function validationCard(v) {
    const rows = v.steps.map((s) => el("div.stack", { style: "margin-bottom:8px" }, [
      el("div.rowgap", {}, [el("b", { text: s.id }), el("span.muted.small", { text: `${s.task_name} · ${s.model_id}` }),
        s.problems.length ? el("span.tag.bad", { text: `${s.problems.length} problem${s.problems.length === 1 ? "" : "s"}` })
          : el("span.tag.ok", { text: "ready" })]),
      ...s.problems.map((p) => el("div.notice.bad.small", { text: p })),
      ...s.links.map((l) => el("div.small.muted", {}, [
        el("b", { text: `${l.field} ← ${l.from_step}.${l.from_port} ` }),
        `(${l.kind_label}, ${l.converter}). ${l.why_valid}`,
        l.checked_at_run_time && l.checked_at_run_time.length
          ? el("div.small", { text: `Checked when it runs: ${l.checked_at_run_time.join("; ")}.` }) : null,
      ].filter(Boolean))),
    ]));
    return el("div.card", {}, [
      el("div.card-head", {}, [el("h4", { text: v.ok ? "Every connection checks out" : "This workflow cannot run yet" }),
        el("span.spacer"), el(`span.tag.${v.ok ? "ok" : "bad"}`, { text: v.ok ? "ready" : "not ready" })]),
      el("div.card-body.stack", {}, [
        ...v.general.map((x) => el("div.notice.bad", { text: x })),
        el("div.small", {}, [el("span.muted", { text: "Order: " }),
          ...(v.order || []).map((lvl, i) => el("span", { text: `${i ? " → " : ""}${lvl.join(" + ")}` }))]),
        v.parallel.length ? el("div.small.muted", { text: `${v.parallel.length} group${v.parallel.length === 1 ? "" : "s"} of steps have no dependency on each other and run together.` }) : null,
        ...rows,
      ].filter(Boolean)),
    ]);
  }

  /* ---------------------------------------------------------------- running */
  async function start(payload) {
    clear(runHost).append(el("div.card", {}, [el("div.card-body", {}, [el("span.spin"), " Queueing the workflow…"])]));
    runHost.scrollIntoView({ behavior: "smooth", block: "start" });
    let job;
    try {
      job = await api.runWorkflow(payload);
    } catch (e) {
      clear(runHost).append(el("div.notice.bad", {}, [
        el("div", { text: e.message }),
        e instanceof ApiError && e.body && e.body.validation ? validationCard(e.body.validation) : null,
        e instanceof ApiError && e.body && e.body.fields
          ? el("div.stack", {}, Object.entries(e.body.fields).map(([k, m]) => el("div.small", { text: `${k}: ${m}` }))) : null,
      ].filter(Boolean)));
      return;
    }
    await follow(job.id);
  }

  async function follow(jobId) {
    for (let i = 0; root.isConnected; i++) {
      let job;
      try { job = await api.job(jobId); } catch (e) {
        clear(runHost).append(el("div.notice.bad", { text: e.message })); return;
      }
      clear(runHost).append(jobCard(job));
      if (job.status === "succeeded" || job.status === "failed") return;
      await sleep(i < 30 ? 1000 : 2500);
    }
  }

  function jobCard(job) {
    const steps = job.steps || [];
    const done = steps.filter((s) => ["succeeded", "reused", "failed", "skipped"].includes(s.status)).length;
    const head = el("div.card-head", {}, [
      el("h4", { text: (job.workflow || {}).name || "Workflow" }),
      el("span.spacer"),
      el("span.hint", { text: `${done} of ${steps.length} steps finished` }),
      el(tag(job.status), { text: STATUS_WORD[job.status] || job.status }),
    ]);
    const body = el("div.card-body.stack");
    if (job.notes && job.notes.length) body.append(...job.notes.map((n) => el("div.notice.ok.small", { text: n })));
    if (job.error) {
      body.append(el("div.notice.bad", {}, [el("div", { text: job.error.message }),
        job.error.what_to_do ? el("div.small.muted", { text: job.error.what_to_do }) : null].filter(Boolean)));
    }
    for (const s of steps) body.append(stepResult(job, s));

    if (job.status === "succeeded" || job.status === "failed") {
      body.append(el("div.rowgap", {}, [
        el("button.btn", { text: "Run it again, keeping the steps that worked", onclick: async () => {
          clear(runHost).append(el("div.card", {}, [el("div.card-body", {}, [el("span.spin"), " Queueing…"])]));
          try {
            const next = await api.rerunWorkflow(job.id);
            await follow(next.id);
          } catch (e) { clear(runHost).append(el("div.notice.bad", { text: e.message })); }
        } }),
        el("a.btn.small", { href: `/api/jobs/${job.id}/files/workflow.json`, download: "workflow.json",
                            text: "Download the run record" }),
      ]));
      body.append(reproducibilityCard(job, { onNewJob: (fresh) => follow(fresh.id) }));
    }
    return el("div.card", {}, [head, body]);
  }

  function stepResult(job, s) {
    const head = el("div.rowgap", { style: "align-items:baseline" }, [
      el("b", { text: s.id }),
      el("span.muted.small", { text: `${s.task_name} · ${s.model_id}` }),
      el("span.spacer"),
      (s.run && s.run.timing) ? el("span.hint", { text: fmtDuration(s.run.timing.total_s) }) : null,
      el(tag(s.status), { text: STATUS_WORD[s.status] || s.status }),
    ].filter(Boolean));
    const bits = [head];
    if (s.note) bits.push(el("div.small.muted", { text: s.note }));
    for (const h of s.hand_overs || []) {
      bits.push(el("div.notice.small", {}, [
        el("div", {}, [el("b", { text: `${h.field} ← ${h.from_step}.${h.from_port} ` }),
          el("span.muted", { text: `(${h.kind_label}${h.units ? `, ${h.units}` : ""})` })]),
        el("div.small", { text: h.what_was_done }),
        ...(h.warnings || []).map((w) => el("div.small.warn", { text: w })),
      ]));
    }
    if (s.error) {
      bits.push(el("div.notice.bad", {}, [el("div.small", { text: s.error.message }),
        s.error.what_to_do ? el("div.small.muted", { text: s.error.what_to_do }) : null].filter(Boolean)));
    }
    if (s.run && s.run.ok) bits.push(disclosure("Results and numbers", () => runCard(s.run, { compact: true })));
    if ((s.files || []).length) {
      bits.push(disclosure(`${s.files.length} file${s.files.length === 1 ? "" : "s"} to download`, () =>
        el("table.data", {}, [el("tbody", {}, s.files.map((f) => el("tr", {}, [
          el("td", {}, [el("a", { href: `/api/jobs/${job.id}/files/${encodeURIComponent(f.name)}`,
                                  download: f.name, text: f.name })]),
          el("td", { text: f.description || "" }),
        ])))])));
    }
    return el("div.stack.wf-step", {}, bits);
  }

  await paintList();
  let seedNotice = "";
  // A model chosen on the evidence of a benchmark arrives here as the first step, already
  // configured, so the comparison and the workflow are one piece of work rather than two.
  try {
    const seed = sessionStorage.getItem("scicore.seedWorkflowStep");
    if (seed) {
      sessionStorage.removeItem("scicore.seedWorkflowStep");
      const s = JSON.parse(seed);
      builder.name = builder.name || "Workflow from a benchmark";
      builder.steps.push({ id: "step1", task: s.task, model_id: s.model_id,
                           inputs: s.inputs || {}, params: s.params || {}, sources: {} });
      seedNotice = `Step 1 is set to ${s.model_id}, the model you picked in the ${s.from_benchmark} `
        + "comparison, with that benchmark's first case as its input. Change the input and add the "
        + "steps that come after it.";
    }
  } catch { /* a blocked sessionStorage is not a reason to fail the page */ }
  paintBuilder();
  if (seedNotice) buildHost.prepend(el("div.notice.ok.small", { text: seedNotice }));
  return root;
}
