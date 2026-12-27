// Direct execution view: pick a task, fill in its input contract, run one model or compare several.
//
// The form is generated from the task's input_schema, which the API already publishes, so a new
// task needs no frontend change. Fields marked `param: true` in the schema go into `params`,
// everything else into `inputs` -- the same split the runner and the adapters use.

import { api } from "./api.js";
import { el, clear, fmtNumber, fmtDuration } from "./dom.js";
import { runCard } from "./results.js";
import { openModel } from "./registry.js";

const PLACEHOLDERS = {
  smiles: "CC(=O)Oc1ccccc1C(=O)O",
  sequence: ">my_sequence\nMKKEIIEELKKLAEEAKKLAEEAKKW",
  reaction_smiles: "CCO.CC(=O)O>>CCOC(C)=O",
};

function fieldLabel(key, spec) {
  return `${key}${spec.required ? " *" : ""}`;
}

/* One control per schema field. Returns { node, read() }. */
function control(key, spec, examples) {
  const type = spec.type;
  if (type === "enum" && Array.isArray(spec.enum)) {
    const sel = el("select", {}, (spec.required ? [] : [el("option", { value: "", text: "(default)" })])
      .concat(spec.enum.map((v) => el("option", { value: v, text: v }))));
    return { node: sel, read: () => (sel.value === "" ? undefined : sel.value) };
  }
  if (type === "boolean") {
    const box = el("input", { type: "checkbox" });
    const wrap = el("label.field", { style: "flex-direction:row;align-items:center;gap:6px" }, [box, "yes"]);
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
  // text, smiles, sequence and anything else: a textarea with optional examples and a file picker
  const big = type === "text" || type === "sequence";
  const area = el("textarea", { rows: big ? 7 : 2, placeholder: PLACEHOLDERS[type] || spec.description || "" });
  const bits = [area];
  if (big) {
    const file = el("input", { type: "file", accept: ".cif,.xyz,.pdb,.msh,.fasta,.fa,.txt,.xml,.sbml,.csv,.poscar,.vasp" });
    file.addEventListener("change", async () => {
      const f = file.files && file.files[0];
      if (f) area.value = await f.text();
    });
    bits.push(el("div.rowgap", {}, [el("span.hint", { text: "or load a file:" }), file]));
  }
  const ex = examples && examples[key];
  if (ex && Object.keys(ex).length) {
    bits.push(el("div.rowgap", {}, [el("span.hint", { text: "examples:" })].concat(
      Object.entries(ex).slice(0, 8).map(([name, value]) =>
        el("button.btn.small", { text: name, onclick: () => { area.value = value; } })))));
  }
  return { node: el("div.stack", {}, bits), read: () => (area.value.trim() === "" ? undefined : area.value) };
}

async function loadExamples() {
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

export async function runView(app) {
  const root = el("div.pad");
  const examples = await loadExamples();

  const tasksAll = (app.meta.tasks || []).filter((t) => t.n_executable > 0);
  const taskSel = el("select", {});
  const modelBox = el("div.stack");
  const formHost = el("div");
  const out = el("div");
  const caveat = el("div");
  let controls = [];

  const tasksForDiscipline = () =>
    tasksAll.filter((t) => !app.discipline || t.discipline === app.discipline);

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
      for (const t of ts) group.append(el("option", { value: t.id, text: `${t.name} (${t.n_executable})` }));
      taskSel.append(group);
    }
  }

  async function onTask() {
    clear(modelBox).append(el("span.spin"));
    clear(formHost);
    clear(caveat);
    clear(out);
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

    clear(modelBox);
    modelBox.append(el("div.hint", { text: models.length === 1
      ? "One model executes this task here."
      : `${models.length} models execute this task here. Tick two or more to compare them.` }));
    const checks = models.map((m) => {
      const box = el("input", { type: "checkbox", value: m.id });
      return { id: m.id, box, node: el("div.card", {}, [
        el("div.card-head", {}, [
          el("label.field", { style: "flex-direction:row;align-items:center;gap:8px" }, [box, el("b", { text: m.name })]),
          el("span.spacer", { style: "flex:1" }),
          el("span.tag.mono", { text: m.environment || "" }),
          el("button.btn.small", { text: "record", onclick: () => openModel(app, m.id) }),
        ]),
        el("div.card-body", {}, [el("div.small", { text: m.description || "" })]),
      ]) };
    });
    if (checks.length) checks[0].box.checked = true;
    modelBox.append(el("div.stack", {}, checks.map((c) => c.node)));

    // the form
    controls = Object.entries(detail.input_schema || {}).map(([key, spec]) => {
      const c = control(key, spec, examples);
      return { key, spec, ...c };
    });
    formHost.append(
      el("h3", { style: "margin:16px 0 4px", text: "Inputs" }),
      el("p.hint", { text: detail.description }),
      el("div.stack", {}, controls.map(({ key, spec, node }) => el("label.field", {}, [
        el("span", {}, [fieldLabel(key, spec), el("span.hint", { text: ` — ${spec.description || spec.type}` })]),
        node,
      ]))),
      el("div.hint", { style: "margin-top:8px", text: `Returns: ${detail.output_description}` }),
    );
    if (detail.comparison_caveat) {
      caveat.append(el("div.notice.warn", { text: detail.comparison_caveat }));
    }

    runBtn.onclick = () => execute(detail, checks.filter((c) => c.box.checked).map((c) => c.id));
  }

  function collect() {
    const inputs = {};
    const params = {};
    for (const { key, spec, read } of controls) {
      const v = read();
      if (v === undefined) {
        if (spec.required) throw new Error(`'${key}' is required.`);
        continue;
      }
      (spec.param ? params : inputs)[key] = v;
    }
    return { inputs, params };
  }

  async function execute(detail, modelIds) {
    clear(out);
    if (!modelIds.length) { out.append(el("div.notice.warn", { text: "Tick at least one model." })); return; }
    let payload;
    try {
      payload = collect();
    } catch (e) {
      out.append(el("div.notice.bad", { text: e.message }));
      return;
    }
    out.append(el("div.rowgap", {}, [el("span.spin"),
      el("span.hint", { text: `Running ${modelIds.length} model${modelIds.length === 1 ? "" : "s"}. Training-based models can take minutes.` })]));
    try {
      if (modelIds.length === 1) {
        const res = await api.run({ model_id: modelIds[0], task: detail.id, ...payload });
        clear(out).append(runCard(res));
      } else {
        const res = await api.compare({ model_ids: modelIds, task: detail.id, ...payload });
        clear(out).append(comparisonView(app, res));
      }
      if (app.refreshSessions) app.refreshSessions();
    } catch (e) {
      clear(out).append(el("div.notice.bad", { text: e.message }));
    }
  }

  const runBtn = el("button.btn.primary", { text: "Run" });

  fillTasks();
  taskSel.addEventListener("change", onTask);
  root.append(
    el("p.hint", { text: "Run a model directly on your own input, or tick several models to run them side by side. Only models that actually execute in this deployment are listed." }),
    el("div.filters", {}, [el("label.field", {}, ["Task", taskSel])]),
    modelBox,
    formHost,
    caveat,
    el("div.rowgap", { style: "margin:14px 0" }, [runBtn]),
    out,
  );
  await onTask();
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
