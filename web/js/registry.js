// Registry browser, task browser, model-search view, job history, audit report.

import { api } from "./api.js";
import { el, clear, fmtNumber, fmtDuration, timeAgo, disclosure, download } from "./dom.js";
import { runCard } from "./results.js";

/* ------------------------------------------------------------------ model card */

function statusTag(m) {
  if (m.runnable) return el("span.tag.ok", { text: "runs in this deployment" });
  return el("span.tag.warn", { text: "not runnable here" });
}

function weightsTag(m) {
  return m.pretrained
    ? el("span.tag", { text: "pretrained weights" })
    : el("span.tag", { text: m.is_tool ? "deterministic tool" : "no pretrained weights" });
}

export function modelCard(app, m) {
  const tasks = m.task_names && m.task_names.length ? m.task_names : m.tasks;
  const card = el("div.card.mcard", {}, [
    el("div.card-head", {}, [
      el("div", {}, [
        el("h3", { text: m.name }),
        el("div.ver", { text: m.version || "" }),
      ]),
      el("span.spacer", { style: "flex:1" }),
      m.discipline ? el("span.tag", { text: m.discipline }) : null,
      statusTag(m),
    ].filter(Boolean)),
    el("div.card-body", {}, [
      el("div.desc", { text: m.description || "" }),
      el("dl", {}, [
        el("dt", { text: "Does" }), el("dd", { text: tasks.join(", ") }),
        el("dt", { text: "Takes" }), el("dd", { text: (m.inputs || []).join(", ") || "—" }),
        el("dt", { text: "Returns" }), el("dd", { text: (m.outputs || []).join(", ") || "—" }),
        el("dt", { text: "Scope" }), el("dd", { text: scopeText(m.scope) }),
      ]),
      el("div.rowgap", { style: "margin-top:9px" }, [
        weightsTag(m),
        m.license ? el("span.tag", { text: m.license }) : null,
        m.audit && m.audit.checks_total
          ? el("span.tag.ok", { text: `audit ${m.audit.checks_passed}/${m.audit.checks_total}` })
          : null,
        m.environment ? el("span.tag.mono", { text: m.environment }) : null,
      ].filter(Boolean)),
      (m.limitations || []).length
        ? disclosure(`Limitations (${m.limitations.length})`, () =>
          el("ul.plain.small", {}, m.limitations.map((l) => el("li", { text: l }))))
        : null,
    ]),
    el("div.card-foot", {}, [
      el("button.btn.small", { text: "Full record", onclick: () => openModel(app, m.id) }),
    ]),
  ]);
  return card;
}

function scopeText(scope) {
  if (!scope || !Object.keys(scope).length) return "—";
  const bits = [];
  if (scope.systems) bits.push(scope.systems.join(", "));
  if (scope.elements && scope.elements !== "all") {
    bits.push(Array.isArray(scope.elements) ? `${scope.elements.length} elements` : String(scope.elements));
  } else if (scope.elements === "all") bits.push("all elements");
  if (scope.max_atoms) bits.push(`≤ ${scope.max_atoms} atoms here`);
  return bits.join(" · ");
}

/* ------------------------------------------------------------------ drawer */

export async function openModel(app, modelId) {
  const root = document.getElementById("drawer-root");
  clear(root);
  const body = el("div.drawer-body", {}, [el("span.spin")]);
  const close = () => clear(root);
  const drawer = el("div.drawer", { role: "dialog", "aria-label": "Model record" }, [
    el("div.drawer-head", {}, [
      el("h2", { text: modelId }),
      el("span.spacer"),
      el("button.icon-btn", { text: "✕", "aria-label": "Close", onclick: close }),
    ]),
    body,
  ]);
  root.append(el("div.scrim", { onclick: close }), drawer);
  document.addEventListener("keydown", function esc(e) {
    if (e.key === "Escape") { close(); document.removeEventListener("keydown", esc); }
  });

  let m;
  try {
    m = await api.model(modelId);
  } catch (e) {
    clear(body).append(el("div.notice.bad", { text: e.message }));
    return;
  }
  drawer.querySelector("h2").textContent = m.name;
  clear(body);

  const section = (title, node) => node ? el("section", {}, [el("h4", { text: title }), node]) : null;
  const list = (items) => el("ul.plain", {}, items.map((i) => el("li", { text: i })));

  body.append(el("div.rowgap", { style: "margin-bottom:14px" }, [
    el("span.tag.mono", { text: m.version || "" }),
    m.runnable ? el("span.tag.ok", { text: "runs here" }) : el("span.tag.warn", { text: "not runnable here" }),
    el("span.tag", { text: m.category }),
    m.weights && m.weights.pretrained ? el("span.tag", { text: "pretrained weights" }) : null,
    (m.license || {}).spdx ? el("span.tag", { text: m.license.spdx }) : null,
  ].filter(Boolean)));

  body.append(el("p", { text: m.description || "" }));
  if (m.status_detail) body.append(el("div.notice.info", { text: m.status_detail }));

  body.append(section("Tasks", el("div.stack", {}, (m.task_details || []).map((t) =>
    el("div.card", {}, [
      el("div.card-head", {}, [
        el("h4", { text: t.name }),
        el("span.tag.mono", { text: t.id }),
        t.executable_here ? el("span.tag.ok", { text: "executable" }) : el("span.tag.warn", { text: "declared, not executable here" }),
      ]),
      el("div.card-body", {}, [
        el("table.data", {}, [el("tbody", {}, Object.entries(t.input_schema || {}).map(([k, v]) =>
          el("tr", {}, [
            el("th", { text: k }),
            el("td", {}, [
              el("div", { text: v.description || v.type }),
              el("div.hint", { text: `${v.type}${v.required ? " · required" : " · optional"}${v.enum ? ` · one of ${v.enum.join(", ")}` : ""}` }),
            ]),
          ])))]),
      ]),
    ])))));

  if ((m.inputs || []).length) body.append(section("Accepted inputs", list(m.inputs)));
  if ((m.outputs || []).length) body.append(section("Outputs", list(m.outputs)));
  if (m.scope) body.append(section("Scope in this deployment", el("div.small", { text: scopeText(m.scope) })));

  if ((m.benchmarks || []).length) {
    body.append(section("Benchmarks (as published)", el("div.table-wrap", {}, [
      el("table.data", {}, [
        el("thead", {}, el("tr", {}, ["Metric", "Value", "Dataset", "Evidence"].map((h) => el("th", { text: h })))),
        el("tbody", {}, m.benchmarks.map((b) => el("tr", {}, [
          el("td", {}, [el("div", { text: b.metric }), b.note ? el("div.hint", { text: b.note }) : null]),
          el("td.n", { text: fmtNumber(b.value) }),
          el("td", { text: b.dataset || "—" }),
          el("td", {}, [b.source ? el("a", { href: b.source, target: "_blank", rel: "noopener", text: b.evidence || "source" }) : el("span", { text: b.evidence || "—" })]),
        ]))),
      ]),
    ])));
  }

  if ((m.limitations || []).length) body.append(section("Limitations", list(m.limitations)));

  if (m.audit && m.audit.checks) {
    body.append(section(`Audit in this deployment — ${m.audit.checks_passed}/${m.audit.checks_total} checks passed`,
      el("div.table-wrap", {}, [
        el("table.data", {}, [
          el("thead", {}, el("tr", {}, ["Check", "Result", "Reference"].map((h) => el("th", { text: h })))),
          el("tbody", {}, m.audit.checks.map((c) => el("tr", {}, [
            el("td", { text: c.name || c.check }),
            el("td", {}, [c.passed ? el("span.tag.ok", { text: "pass" }) : el("span.tag.bad", { text: "fail" }),
              c.detail ? el("div.hint", { text: c.detail }) : null]),
            el("td.hint", { text: c.reference || "—" }),
          ]))),
        ]),
      ])));
  }

  const paper = m.paper || {};
  body.append(section("Provenance", el("table.data", {}, [el("tbody", {}, [
    paper.title ? el("tr", {}, [el("th", { text: "Paper" }), el("td", {}, [
      paper.url ? el("a", { href: paper.url, target: "_blank", rel: "noopener", text: paper.title }) : el("span", { text: paper.title }),
      el("div.hint", { text: [paper.authors, paper.venue, paper.year].filter(Boolean).join(" · ") }),
    ])]) : null,
    (m.code || {}).repo ? el("tr", {}, [el("th", { text: "Code" }), el("td", {}, [el("a", { href: m.code.repo, target: "_blank", rel: "noopener", text: m.code.repo })])]) : null,
    (m.weights || {}).source ? el("tr", {}, [el("th", { text: "Weights" }), el("td", { text: `${m.weights.source}${m.weights.sha256 ? ` (sha256 ${String(m.weights.sha256).slice(0, 12)}…)` : ""}` })]) : null,
    (m.license || {}).source ? el("tr", {}, [el("th", { text: "Licence" }), el("td", { text: `${m.license.spdx || "—"} — ${m.license.source}` })]) : null,
    (m.execution || {}).env ? el("tr", {}, [el("th", { text: "Environment" }), el("td.n", { text: m.execution.env })]) : null,
  ].filter(Boolean))])));

  body.append(disclosure("Registry record (YAML source, as JSON)", () => {
    const text = JSON.stringify(m, null, 2);
    return el("div.stack", {}, [el("pre.log", { text }),
      el("button.btn.small", { text: "Download", onclick: () => download(`${m.id}.json`, text, "application/json") })]);
  }));
}

/* ------------------------------------------------------------------ models view */

export function modelsView(app) {
  const root = el("div.pad");
  const results = el("div");
  const summary = el("div.hint", { style: "margin-bottom:10px" });

  const text = el("input", { type: "search", placeholder: "name, description, task…", style: "min-width:220px" });
  const visibleTasks = (app.meta.tasks || []).filter((t) => !app.discipline || t.discipline === app.discipline);
  const visibleCategories = app.discipline
    ? [...new Set(visibleTasks.map((t) => t.category))].sort()
    : (app.meta.categories || []);
  const task = el("select", {}, [el("option", { value: "", text: "Any task" })].concat(
    visibleTasks.map((t) => el("option", { value: t.id, text: t.name }))));
  const cat = el("select", {}, [el("option", { value: "", text: "Any category" })].concat(
    visibleCategories.map((c) => el("option", { value: c, text: c }))));
  const runnable = el("select", {}, [
    el("option", { value: "", text: "All models" }),
    el("option", { value: "true", text: "Runnable here" }),
  ]);
  const view = el("select", {}, [
    el("option", { value: "cards", text: "Cards" }),
    el("option", { value: "table", text: "Table" }),
  ]);

  const load = async () => {
    clear(results).append(el("span.spin"));
    try {
      const res = await api.models({ text: text.value, task: task.value, category: cat.value,
                                     runnable: runnable.value, discipline: app.discipline });
      summary.textContent = `${res.count} model${res.count === 1 ? "" : "s"} shown.`;
      clear(results);
      if (!res.count) { results.append(el("div.notice", { text: "No model in the registry matches those filters." })); return; }
      if (view.value === "table") results.append(modelTable(app, res.models));
      else results.append(el("div.grid-cards", {}, res.models.map((m) => modelCard(app, m))));
    } catch (e) {
      clear(results).append(el("div.notice.bad", { text: e.message }));
    }
  };

  let t;
  text.addEventListener("input", () => { clearTimeout(t); t = setTimeout(load, 180); });
  for (const s of [task, cat, runnable, view]) s.addEventListener("change", load);

  root.append(
    el("div.filters", {}, [
      el("label.field", {}, ["Search", text]),
      el("label.field", {}, ["Task", task]),
      el("label.field", {}, ["Category", cat]),
      el("label.field", {}, ["Availability", runnable]),
      el("label.field", {}, ["Layout", view]),
    ]),
    summary,
    results,
  );
  const parked = (app.meta.pending_models || []).filter((p) => !app.discipline || p.discipline === app.discipline);
  if (parked.length) {
    root.append(el("hr.sep"), el("h2", { text: "Known models this deployment cannot run" }),
      el("p.hint", { text: "These are real, published models. They are listed so that a search can tell you they exist, but they are not in the active registry and cannot be selected for a calculation here." }),
      el("div.grid-cards", {}, parked.map((p) => el("div.card.mcard", {}, [
        el("div.card-head", {}, [el("h3", { text: p.name }), el("span.spacer", { style: "flex:1" }), el("span.tag.warn", { text: "unavailable" })]),
        el("div.card-body", {}, [
          el("div.desc", { text: p.why || "" }),
          el("dl", {}, [el("dt", { text: "Would do" }), el("dd", { text: (p.tasks || []).join(", ") || "—" })]),
          (p.alternatives || []).length ? el("div.rowgap", { style: "margin-top:8px" }, [el("span.hint", { text: "You can run instead:" })].concat(
            p.alternatives.map((a) => el("button.btn.small", { text: a.name, title: a.task_name,
              onclick: () => { app.runPreset = { task: a.task, model: a.id }; app.go("run"); } })))) : null,
          el("div.rowgap", { style: "margin-top:8px" }, [
            (p.paper || {}).url ? el("a.tag", { href: p.paper.url, target: "_blank", rel: "noopener", text: "paper" }) : null,
            (p.code || {}).repo ? el("a.tag", { href: p.code.repo, target: "_blank", rel: "noopener", text: "code" }) : null,
          ].filter(Boolean)),
        ]),
      ]))));
  }
  load();
  return root;
}

function modelTable(app, models) {
  return el("div.table-wrap", {}, [el("table.data", {}, [
    el("thead", {}, el("tr", {}, ["Model", "Version", "Category", "Tasks", "Runs here", "Weights", "Audit"].map((h) => el("th", { text: h })))),
    el("tbody", {}, models.map((m) => el("tr.clickable", { onclick: () => openModel(app, m.id) }, [
      el("td", {}, [el("div", { text: m.name }), el("div.hint", { text: m.id })]),
      el("td.n", { text: m.version || "—" }),
      el("td", { text: m.category }),
      el("td", { text: (m.task_names || m.tasks).join(", ") }),
      el("td", {}, [m.runnable ? el("span.tag.ok", { text: "yes" }) : el("span.tag.warn", { text: "no" })]),
      el("td", { text: m.pretrained ? "pretrained" : m.is_tool ? "tool" : "—" }),
      el("td.n", { text: m.audit && m.audit.checks_total ? `${m.audit.checks_passed}/${m.audit.checks_total}` : "—" }),
    ]))),
  ])]);
}

/* ------------------------------------------------------------------ tasks view */

export function tasksView(app) {
  const root = el("div.pad");
  root.append(el("p.hint", {
    text: "A task is a scientific calculation with a fixed input and output contract. Models are only comparable within a task, and only when the caveat below is satisfied.",
  }));
  const byCat = new Map();
  for (const t of (app.meta.tasks || []).filter((t) => !app.discipline || t.discipline === app.discipline)) {
    if (!byCat.has(t.category)) byCat.set(t.category, []);
    byCat.get(t.category).push(t);
  }
  for (const [cat, tasks] of byCat) {
    root.append(el("h2", { style: "margin:18px 0 8px", text: cat }));
    root.append(el("div.stack", {}, tasks.map((t) => el("div.card", {}, [
      el("div.card-head", {}, [
        el("h3", { text: t.name }),
        el("span.tag.mono", { text: t.id }),
        el("span.spacer", { style: "flex:1" }),
        t.n_executable
          ? el("span.tag.ok", { text: `${t.n_executable} model${t.n_executable === 1 ? "" : "s"} run this` })
          : el("span.tag.warn", { text: "no model runs this here" }),
      ]),
      el("div.card-body", {}, [
        el("div.small", { text: t.description }),
        el("div.hint", { style: "margin-top:6px", text: `Returns: ${t.output_description}` }),
        t.comparison_caveat ? el("div.notice.warn", { style: "margin-top:8px", text: t.comparison_caveat }) : null,
        disclosure("Input contract", () => el("table.data", {}, [el("tbody", {},
          Object.entries(t.input_schema || {}).map(([k, v]) => el("tr", {}, [
            el("th", { text: k }),
            el("td", {}, [el("div", { text: v.description || v.type }),
              el("div.hint", { text: `${v.type}${v.required ? " · required" : " · optional"}${v.enum ? ` · one of ${v.enum.join(", ")}` : ""}` })]),
          ])))])),
        el("button.btn.small", { style: "margin-top:8px", text: "Show models", onclick: () => app.go("models", { task: t.id }) }),
      ]),
    ]))));
  }
  return root;
}

/* ------------------------------------------------------------------ discover view */

export function discoverView(app) {
  const root = el("div.pad");
  const input = el("input", {
    type: "search", style: "flex:1;min-width:280px",
    placeholder: "e.g. which model predicts the stability of a MOF after removing linkers?",
  });
  const onlyRunnable = el("input", { type: "checkbox" });
  const out = el("div");
  const go = async () => {
    if (!input.value.trim()) return;
    clear(out).append(el("span.spin"));
    try {
      const res = await api.query(input.value, { limit: 8, onlyRunnable: onlyRunnable.checked, useLlm: app.useLlm });
      clear(out).append(queryResult(app, res, {
        onUse: (r) => { app.runPreset = { task: r.task, model: r.model_id }; app.go("run"); },
      }));
    } catch (e) {
      clear(out).append(el("div.notice.bad", { text: e.message }));
    }
  };
  input.addEventListener("keydown", (e) => { if (e.key === "Enter") go(); });

  root.append(
    el("p.hint", { text: "Free-text model discovery over the verified registry. It reads the scientific objective, not just keywords, and tells you where nothing here can do the job." }),
    el("div.filters", {}, [
      input,
      el("button.btn.primary", { text: "Search", onclick: go }),
      el("label.field", { style: "flex-direction:row;align-items:center;gap:6px" }, [onlyRunnable, "Runnable here only"]),
    ]),
    out,
  );
  return root;
}

export function queryResult(app, res, { onUse = null } = {}) {
  const bits = [];
  const concepts = (res.intent && res.intent.concepts) || [];
  bits.push(el("div.rowgap", {}, [
    el("span.hint", { text: "Objective read as:" }),
    ...concepts.map((c) => el("span.tag", { text: c.label || c.id })),
    res.task ? el("span.tag.accent", { text: res.task.name }) : null,
  ].filter(Boolean)));
  if ((res.intent && res.intent.evidence || []).length) {
    bits.push(el("div.hint", { text: res.intent.evidence.join(" · ") }));
  }
  if (res.message) bits.push(el("div.notice.info", { text: res.message }));
  for (const g of res.gaps || []) {
    bits.push(el("div.notice.warn", {}, [
      el("div", {}, [el("b", { text: `${g.label}: ` }), g.reason]),
      g.partial_coverage ? el("div.small", { text: g.partial_coverage }) : null,
      g.alternatives ? el("div.small", { text: `Closest available here: ${g.alternatives}` }) : null,
      (g.known_models_not_available || []).length
        ? el("div.small.muted", { text: `Published but unavailable here: ${g.known_models_not_available.map((m) => m.name || m.id).join(", ")}.` })
        : null,
    ]));
  }
  for (const r of res.recommendations || []) {
    bits.push(el("div.card", {}, [
      el("div.card-head", {}, [
        el("h3", {}, [el("a", { href: "#", onclick: (e) => { e.preventDefault(); openModel(app, r.model_id); }, text: r.name })]),
        el("span.tag", { text: r.role_description || r.role }),
        el("span.spacer", { style: "flex:1" }),
        r.runnable_here ? el("span.tag.ok", { text: "runs here" }) : el("span.tag.warn", { text: "not runnable here" }),
        r.runnable_here && onUse ? el("button.btn.primary.small", { text: "Run this", onclick: () => onUse(r) }) : null,
      ].filter(Boolean)),
      el("div.card-body", {}, [
        el("div.small", { text: r.accomplishes || "" }),
        el("div.hint", { style: "margin-top:6px", text: `For: ${r.task_name}. Needs: ${(r.inputs_required || []).join(", ") || "—"}. Returns: ${(r.outputs || []).join(", ") || r.output_description || "—"}.` }),
        !r.runnable_here ? runInstead(res, r, onUse) : null,
        (r.why || []).length ? disclosure("Why this was selected", () => el("ul.plain.small", {}, r.why.map((w) => el("li", { text: w })))) : null,
        (r.caveats || []).length ? el("div.notice.warn", { style: "margin-top:8px" }, [el("ul", {}, r.caveats.map((c) => el("li", { text: c })))]) : null,
        (r.limitations || []).length ? disclosure(`Limitations (${r.limitations.length})`, () => el("ul.plain.small", {}, r.limitations.map((l) => el("li", { text: l })))) : null,
      ]),
    ]));
  }
  if (!(res.recommendations || []).length) {
    bits.push(el("div.notice", { text: "No model in the verified registry matches that objective." }));
  }
  if ((res.comparable_now || []).length > 1) {
    bits.push(el("div.notice.info", { text: `Directly comparable on this task right now: ${res.comparable_now.join(", ")}.` }));
  }
  return el("div.stack", {}, bits);
}

// A model that cannot run here is never offered a Run button; say what can do the same job.
function runInstead(res, r, onUse) {
  const alts = (res.recommendations || []).filter((x) => x.runnable_here && x.task === r.task && x.model_id !== r.model_id);
  if (!alts.length) return el("div.notice.warn", { style: "margin-top:8px", text: "This model cannot run on this server, and no executable model here does the same job." });
  return el("div.rowgap", { style: "margin-top:8px" }, [el("span.hint", { text: "Cannot run here. These can, for the same task:" })].concat(
    alts.map((a) => (onUse ? el("button.btn.small", { text: a.name, onclick: () => onUse(a) }) : el("span.tag", { text: a.name })))));
}

/* ------------------------------------------------------------------ jobs view */

export function jobsView(app) {
  const root = el("div.pad");
  const runs = ((app.session && app.session.runs) || []).slice().reverse();
  if (!runs.length) {
    root.append(el("div.notice", { text: "No calculation has run in this session yet. Ask for one in the workspace." }));
    return root;
  }
  root.append(el("p.hint", { text: `${runs.length} calculation${runs.length === 1 ? "" : "s"} in this session, newest first. Every entry is a real execution record.` }));
  root.append(el("div.stack", {}, runs.map((r) => runCard(r, { compact: true }))));
  return root;
}

/* ------------------------------------------------------------------ audit view */

export async function auditView(app) {
  const root = el("div.pad", {}, [el("span.spin")]);
  let data;
  try {
    data = await api.audit();
  } catch (e) {
    return clear(root).append(el("div.notice.bad", { text: `The audit report is not available: ${e.message}` })), root;
  }
  clear(root);
  const models = data.models || [];
  const total = models.reduce((a, m) => a + (m.checks || []).length, 0);
  const passed = models.reduce((a, m) => a + (m.checks || []).filter((c) => c.passed).length, 0);
  root.append(
    el("p.hint", { text: data.note || "Every model in the registry was executed here and checked against published reference values." }),
    el("div.rowgap", { style: "margin:10px 0 16px" }, [
      el("span.tag", { text: `${models.length} models audited` }),
      el(passed === total ? "span.tag.ok" : "span.tag.warn", { text: `${passed}/${total} checks passed` }),
      data.generated ? el("span.tag", { text: `run ${data.generated}` }) : null,
      data.machine ? el("span.tag.mono", { text: String(data.machine).slice(0, 60) }) : null,
    ].filter(Boolean)),
    el("div.stack", {}, models.map((m) => {
      const p = (m.checks || []).filter((c) => c.passed).length;
      const n = (m.checks || []).length;
      return el("div.card", {}, [
        el("div.card-head", {}, [
          el("h3", {}, [el("a", { href: "#", onclick: (e) => { e.preventDefault(); openModel(app, m.model_id || m.id); }, text: m.name || m.model_id })]),
          m.verdict ? el("span.tag.accent", { text: m.verdict }) : null,
          el("span.spacer", { style: "flex:1" }),
          el(p === n ? "span.tag.ok" : "span.tag.bad", { text: `${p}/${n} checks` }),
        ].filter(Boolean)),
        el("div.card-body", {}, [
          m.weights_evidence
            ? el("div.kvs", {}, Object.entries(m.weights_evidence).map(([k, v]) =>
              el("span", {}, [el("b", { text: `${k}: ` }), String(v)])))
            : null,
          m.package_versions
            ? el("div.kvs", {}, Object.entries(m.package_versions).map(([k, v]) =>
              el("span", {}, [el("b", { text: `${k} ` }), String(v)])))
            : null,
          disclosure(`Checks (${n})`, () => el("div.table-wrap", {}, [el("table.data", {}, [
            el("thead", {}, el("tr", {}, ["Task", "Check", "Result", "Observed", "Reference"].map((h) => el("th", { text: h })))),
            el("tbody", {}, (m.checks || []).map((c) => el("tr", {}, [
              el("td.hint", { text: c.task || "—" }),
              el("td", { text: c.name || c.check }),
              el("td", {}, [c.passed ? el("span.tag.ok", { text: "pass" }) : el("span.tag.bad", { text: "fail" })]),
              el("td.n", { text: c.detail === undefined || c.detail === "" ? "—" : typeof c.detail === "number" ? fmtNumber(c.detail) : String(c.detail).slice(0, 160) }),
              el("td.hint", { text: c.reference || "—" }),
            ]))),
          ])])),
          m.timing_s
            ? el("div.hint", { text: `Execution time per task: ${Object.entries(m.timing_s).map(([k, v]) => `${k} ${fmtDuration(v)}`).join(", ")}` })
            : null,
        ]),
      ]);
    })),
  );
  return root;
}

export { timeAgo };
