// The conversational workspace: the main interface.

import { api } from "./api.js";
import { el, clear, markdownLite, timeAgo, disclosure } from "./dom.js";
import { runCard } from "./results.js";
import { openModel } from "./registry.js";

const EXAMPLES = [
  { d: "chemistry", k: "Materials", q: "What is the formation energy of this crystal?" },
  { d: "chemistry", k: "Porous materials", q: "How much CO2 does IRMOF-1 adsorb at 298 K and 1 bar?" },
  { d: "chemistry", k: "Geometry", q: "Relax this structure and report the lattice constant" },
  { d: "chemistry", k: "Pharmaceutical", q: "Is this molecule likely to be mutagenic, and how soluble is it?" },
  { d: "chemistry", k: "Screening", q: "Screen these SMILES for drug-likeness" },
  { d: "chemistry", k: "Defects", q: "Remove one organic linker from this MOF, then recompute its pore descriptors" },
  { d: "physics", k: "PDEs", q: "Solve the Poisson equation on the unit square and tell me the error" },
  { d: "physics", k: "Electromagnetism", q: "What are the cutoff frequencies of a rectangular waveguide?" },
  { d: "physics", k: "Structural mechanics", q: "Compute the stress and displacement of a cantilever beam under load" },
  { d: "physics", k: "Astrophysics", q: "Run an N-body integration of the inner solar system" },
  { d: "physics", k: "Cosmology", q: "What is the luminosity distance at redshift 1?" },
  { d: "physics", k: "Operator learning", q: "Train a neural operator on the antiderivative operator" },
  { d: "biology", k: "Sequences", q: "Find the open reading frames in this DNA sequence" },
  { d: "biology", k: "Alignment", q: "Align these two protein sequences and report the identity" },
  { d: "biology", k: "Protein design", q: "Design sequences for this protein backbone" },
  { d: "biology", k: "Systems biology", q: "Simulate this SBML kinetic model and find its steady state" },
  { d: "biology", k: "Imaging", q: "Segment the cell nuclei in this microscopy image" },
  { d: "biology", k: "Transcriptomics", q: "Cluster the cells in this single-cell RNA-seq count matrix" },
];

// With a discipline chosen, show that discipline's prompts; with none, show two from each so the
// workspace reads as one place for all three rather than a chemistry page with extras.
function exampleSet(discipline) {
  if (discipline) return EXAMPLES.filter((e) => e.d === discipline);
  return ["chemistry", "physics", "biology"].flatMap((d) => EXAMPLES.filter((e) => e.d === d).slice(0, 2));
}

export function chatView(app) {
  const scroll = el("div.chat-scroll");
  const inner = el("div.chat-inner");
  scroll.append(inner);

  const composer = buildComposer(app, () => inner, () => scroll);
  const root = el("div.chat", {}, [scroll, composer.node]);

  app.chat = {
    root, scroll, inner, composer,
    reset() { clear(inner); composer.clearFiles(); },
    scrollToEnd() { requestAnimationFrame(() => { scroll.scrollTop = scroll.scrollHeight; }); },
  };

  renderSession(app);
  return root;
}

/* ------------------------------------------------------------------ render */

export function renderSession(app) {
  const { inner } = app.chat;
  clear(inner);
  const session = app.session;
  const messages = (session && session.messages) || [];
  if (!messages.length) {
    inner.append(welcome(app));
  } else {
    for (const m of messages) {
      if (m.role === "user") inner.append(userTurn(m.text));
      else inner.append(agentTurn(app, m.blocks || []));
    }
  }
  app.chat.composer.refreshFiles();
  app.chat.scrollToEnd();
}

function welcome(app) {
  const assistant = app.meta && app.meta.assistant;
  const stats = (app.meta && app.meta.stats) || {};
  const box = el("div.welcome", {}, [
    el("h1", { text: "What would you like to compute?" }),
    el("p.lede", {
      text: "Describe the calculation in your own words. SciCore works out which of its verified models "
        + "applies, asks for anything missing, runs the real model and reports the numbers with their units.",
    }),
    el("div.rowgap", { style: "margin-bottom:18px" }, [
      el("span.tag", { text: `${stats.models ?? "—"} verified models` }),
      el("span.tag", { text: `${stats.tools ?? 0} structure tools` }),
      el("span.tag", { text: `${(app.meta && app.meta.tasks || []).length} tasks` }),
      assistant && assistant.available
        ? el("span.tag.accent", { text: `conversational planning: ${assistant.model}` })
        : el("span.tag.warn", { text: "conversational planning off (no ANTHROPIC_API_KEY)" }),
    ]),
    el("div.examples", {}, exampleSet(app.discipline).map((e) =>
      el("button.example", {
        onclick: () => { app.chat.composer.setText(e.q); app.chat.composer.focus(); },
      }, [el("span.k", { text: e.k }), el("span.q", { text: e.q })]))),
  ]);
  if (!assistant || !assistant.available) {
    box.append(el("div.notice.info", { style: "margin-top:18px" }, [
      el("div", { text: assistant ? assistant.without_key : "" }),
    ]));
  }
  return box;
}

function userTurn(text) {
  return el("div.turn.user", {}, [el("div.bubble", { text })]);
}

function agentTurn(app, blocks) {
  const wrap = el("div.turn.agent");
  for (const b of blocks) {
    const node = renderBlock(app, b);
    if (node) wrap.append(node);
  }
  return wrap;
}

export function renderBlock(app, b) {
  switch (b.type) {
    case "intent": return intentBlock(app, b);
    case "plan": return planBlock(app, b);
    case "question": return questionBlock(app, b);
    case "results": return resultsBlock(b);
    case "interpretation":
    case "message": return textBlock(b);
    case "notice":
      return el(`div.notice.${b.level === "warning" ? "warn" : b.level === "error" ? "bad" : "info"}`, { text: b.text });
    default: return null;
  }
}

function textBlock(b) {
  const node = el("div.agent-text", { html: markdownLite(b.text) });
  const bits = [node];
  for (const u of b.unsupported || []) bits.push(el("div.notice.warn", { text: u }));
  if (b.note) bits.push(el("div.hint", { text: b.note }));
  if (b.source === "llm" && (b.grounding || []).length) {
    bits.push(el("div.hint", { text: `Written from the recorded output of: ${b.grounding.filter(Boolean).join(", ")}.` }));
  }
  return el("div.stack", {}, bits);
}

function intentBlock(app, b) {
  const concepts = (b.intent && b.intent.concepts) || [];
  if (!concepts.length && !(b.gaps || []).length) return null;
  const bits = [];
  if (concepts.length) {
    bits.push(el("div.rowgap", {}, [
      el("span.hint", { text: "Reading this as:" }),
      ...concepts.map((c) => el("span.tag", { text: c.label || c.id })),
      b.task ? el("span.tag.accent", { text: b.task.name }) : null,
    ].filter(Boolean)));
  }
  for (const g of b.gaps || []) {
    bits.push(el("div.notice.warn", {}, [
      el("div", {}, [el("b", { text: `${g.label}: ` }), g.reason]),
      g.partial_coverage ? el("div.small", { text: g.partial_coverage }) : null,
      g.alternatives ? el("div.small", { text: `Closest available here: ${g.alternatives}` }) : null,
      (g.known_models_not_available || []).length
        ? el("div.small.muted", { text: `Known models that cannot run in this deployment: ${g.known_models_not_available.map((m) => m.name || m.id).join(", ")}.` })
        : null,
    ]));
  }
  if ((b.models_considered || []).length) {
    bits.push(disclosure(`Models considered (${b.models_considered.length})`, () =>
      el("div.stack", {}, b.models_considered.map((r) => consideredRow(app, r)))));
  }
  return el("div.stack", {}, bits);
}

function consideredRow(app, r) {
  return el("div.card", {}, [
    el("div.card-head", {}, [
      el("h4", {}, [el("a", { href: "#", onclick: (e) => { e.preventDefault(); openModel(app, r.model_id); }, text: r.name })]),
      el("span.tag", { text: r.role_description || r.role }),
      r.runnable_here ? el("span.tag.ok", { text: "runs here" }) : el("span.tag.warn", { text: "not runnable here" }),
    ]),
    el("div.card-body", {}, [
      el("div.small", { text: r.accomplishes || "" }),
      (r.why || []).length ? el("ul.plain.small.muted", {}, r.why.slice(0, 4).map((w) => el("li", { text: w }))) : null,
      (r.caveats || []).length ? el("div.hint", { text: `Caveat: ${r.caveats[0]}` }) : null,
    ]),
  ]);
}

function planBlock(app, b) {
  const steps = b.steps || [];
  const head = el("div.plan-head", {}, [
    el("span", { text: b.state === "running" ? "Running this plan" : b.state === "blocked" ? "Plan — waiting on information" : b.state === "awaiting_confirmation" ? "Plan — waiting for your go-ahead" : "Plan" }),
    el("span.spacer"),
    el("span.muted", { text: `${steps.length} step${steps.length === 1 ? "" : "s"}` }),
  ]);
  const body = steps.map((s) => stepRow(app, s, b.state));
  const bits = [el("div.plan", {}, [head, ...body])];
  if (b.summary) bits.unshift(el("div.agent-text", { html: markdownLite(b.summary) }));
  for (const u of b.unsupported || []) bits.push(el("div.notice.warn", { text: u }));

  if (b.state === "awaiting_confirmation") {
    bits.push(el("div.rowgap", {}, [
      el("button.btn.primary", { text: "Run it", onclick: (e) => { e.target.closest(".stack").querySelectorAll("button").forEach((x) => (x.disabled = true)); send(app, "yes", { confirm: true }); } }),
      el("button.btn", { text: "Cancel", onclick: (e) => { e.target.closest(".stack").querySelectorAll("button").forEach((x) => (x.disabled = true)); send(app, "no", { confirm: false }); } }),
      b.confirm_reason ? el("span.hint", { text: b.confirm_reason }) : null,
    ].filter(Boolean)));
  }
  return el("div.stack", {}, bits);
}

function stepRow(app, s, state) {
  const cls = s.status === "ok" ? "done" : s.status === "failed" ? "failed" : state === "running" ? "running" : "";
  return el(`div.step${cls ? "." + cls : ""}`, {}, [
    el("div.step-mark", { text: String(s.index) }),
    el("div.step-body", {}, [
      el("div.step-title", {}, [
        el("span", { text: s.purpose || s.task_name }),
        s.model_name
          ? el("a.tag", { href: "#", onclick: (e) => { e.preventDefault(); openModel(app, s.model_id); }, text: s.model_name })
          : el("span.tag.warn", { text: "no model chosen" }),
        s.expensive ? el("span.tag.warn", { text: "CPU-intensive" }) : null,
      ].filter(Boolean)),
      el("div.step-meta", {}, [
        el("span", {}, [el("span.k", { text: "task " }), s.task]),
        s.input_source ? el("span", {}, [el("span.k", { text: " · input " }), s.input_source]) : null,
        Object.keys(s.params || {}).length
          ? el("span", {}, [el("span.k", { text: " · " }), Object.entries(s.params).map(([k, v]) => `${k}=${v}`).join(", ")])
          : null,
      ].filter(Boolean)),
      (s.notes || []).length ? el("div.step-meta.muted", { text: s.notes.join(" ") }) : null,
    ]),
  ]);
}

function questionBlock(app, b) {
  const items = (b.questions || []).map((q) => {
    const opts = el("div.q-opts", {}, (q.options || []).map((o) =>
      el("button.btn.small", { text: String(o), onclick: () => app.chat.composer.appendText(`${q.parameter}: ${o}`) })));
    return el("div.q-item", {}, [
      el("div.q-text", { text: q.question }),
      (q.options || []).length ? opts : null,
      q.parameter === "input" ? el("button.btn.small", { text: "Attach a file", onclick: () => app.chat.composer.pickFile() }) : null,
    ].filter(Boolean));
  });
  return el("div.question", {}, [
    el("h4", { text: items.length > 1 ? "I need a few details before running anything" : "I need one detail before running anything" }),
    ...items,
  ]);
}

function resultsBlock(b) {
  return el("div.stack", {}, (b.runs || []).map((r) => runCard(r)));
}

/* ------------------------------------------------------------------ sending */

export async function send(app, text, opts = {}) {
  const message = (text ?? "").trim();
  if (!message || app.sending) return;
  app.sending = true;
  const { inner } = app.chat;
  if (inner.querySelector(".welcome")) clear(inner);
  inner.append(userTurn(message));
  const pending = el("div.turn.agent", {}, [
    el("div.rowgap", {}, [el("span.spin"), el("span.hint", { text: "Working — this runs the real model, which can take a while." })]),
  ]);
  inner.append(pending);
  app.chat.scrollToEnd();
  app.chat.composer.setBusy(true);

  try {
    const res = await api.chat(app.sessionId, message, { confirm: opts.confirm, useLlm: app.useLlm });
    app.sessionId = res.session_id;
    pending.replaceWith(agentTurn(app, res.blocks || []));
    app.refreshSessions();
  } catch (e) {
    pending.replaceWith(el("div.turn.agent", {}, [
      el("div.notice.bad", {}, [el("b", { text: "The request failed. " }), e.message]),
    ]));
  } finally {
    app.sending = false;
    app.chat.composer.setBusy(false);
    app.chat.scrollToEnd();
  }
}

/* ------------------------------------------------------------------ composer */

function buildComposer(app) {
  const ta = el("textarea", {
    rows: 1,
    placeholder: "Describe the calculation — or attach a structure and ask about it",
    "aria-label": "Message",
  });
  const fileInput = el("input", { type: "file", multiple: true, style: "display:none", accept: ".cif,.xyz,.extxyz,.poscar,.vasp,.pdb,.smi,.txt,.mol,.sdf,CONTCAR,POSCAR" });
  const chips = el("div.file-chips");
  const note = el("div.composer-note");
  const sendBtn = el("button.btn.primary", { text: "Send" });

  const box = el("div.composer-box", {}, [
    chips,
    ta,
    el("div.composer-row", {}, [
      el("button.btn.small", { text: "Attach", title: "CIF, XYZ, POSCAR, PDB or SMILES", onclick: () => fileInput.click() }),
      el("button.btn.small", { text: "Paste structure", onclick: () => pasteStructure(app) }),
      el("span.spacer"),
      el("span.hint", { text: "Enter sends · Shift+Enter for a new line" }),
      sendBtn,
    ]),
  ]);
  const node = el("div.composer", {}, [el("div.composer-inner", {}, [box, note, fileInput])]);

  const autosize = () => { ta.style.height = "auto"; ta.style.height = `${Math.min(ta.scrollHeight, 200)}px`; };
  ta.addEventListener("input", autosize);
  ta.addEventListener("keydown", (e) => {
    if (e.key === "Enter" && !e.shiftKey && !e.isComposing) { e.preventDefault(); doSend(); }
  });
  sendBtn.addEventListener("click", doSend);
  fileInput.addEventListener("change", () => uploadFiles(app, [...fileInput.files], api_ui));

  // drag and drop anywhere over the workspace
  const stop = (e) => { e.preventDefault(); e.stopPropagation(); };
  for (const ev of ["dragenter", "dragover", "dragleave", "drop"]) node.addEventListener(ev, stop);
  node.addEventListener("drop", (e) => uploadFiles(app, [...(e.dataTransfer.files || [])], api_ui));

  function doSend() {
    const t = ta.value;
    ta.value = "";
    autosize();
    send(app, t);
  }

  const api_ui = {
    node,
    focus: () => ta.focus(),
    setText(t) { ta.value = t; autosize(); },
    appendText(t) { ta.value = ta.value ? `${ta.value.replace(/\s*$/, "")}, ${t}` : t; autosize(); ta.focus(); },
    pickFile: () => fileInput.click(),
    setBusy(on) { sendBtn.disabled = on; sendBtn.textContent = on ? "Running…" : "Send"; },
    clearFiles() { clear(chips); },
    refreshFiles() {
      clear(chips);
      for (const u of (app.session && app.session.uploads) || []) {
        chips.append(el("span.chip", {}, [
          el("span", { text: u.name }),
          el("span.muted", { text: u.summary && u.summary.formula ? ` ${u.summary.formula}` : ` ${u.format}` }),
        ]));
      }
      note.textContent = chips.childElementCount
        ? "Attached structures stay available for the rest of this session; just refer to them in your message."
        : "";
    },
    setNote(t) { note.textContent = t; },
  };
  return api_ui;
}

async function uploadFiles(app, files, ui) {
  if (!files.length) return;
  if (!app.sessionId) {
    const s = await api.newSession();
    app.sessionId = s.id;
  }
  for (const f of files) {
    ui.setNote(`Uploading ${f.name}…`);
    try {
      const res = await api.upload(app.sessionId, f);
      app.session = app.session || { uploads: [] };
      app.session.uploads = (app.session.uploads || []).filter((u) => u.name !== res.upload.name).concat(res.upload);
      ui.refreshFiles();
      app.chat.inner.append(uploadCard(res.upload));
      app.chat.scrollToEnd();
    } catch (e) {
      ui.setNote("");
      app.chat.inner.append(el("div.turn.agent", {}, [el("div.notice.bad", { text: `${f.name}: ${e.message}` })]));
    }
  }
  ui.setNote("");
  app.refreshSessions();
}

function uploadCard(up) {
  const s = up.summary || {};
  const rows = [
    s.formula ? ["Composition", s.formula] : null,
    s.n_atoms ? ["Atoms in the cell", String(s.n_atoms)] : null,
    s.kind ? ["Looks like", s.kind] : null,
    s.cell_lengths_angles ? ["Cell (a, b, c / α, β, γ)", s.cell_lengths_angles.map((x) => Number(x).toFixed(3)).join(", ")] : null,
    s.density_g_cm3 ? ["Density", `${Number(s.density_g_cm3).toFixed(4)} g/cm³`] : null,
    s.canonical_smiles ? ["Canonical SMILES", s.canonical_smiles] : null,
  ].filter(Boolean);
  const bits = [
    el("div.card-head", {}, [el("h4", { text: up.name }), el("span.tag.mono", { text: up.format })]),
    el("div.card-body", {}, [
      el("table.data", {}, [el("tbody", {}, rows.map(([k, v]) => el("tr", {}, [el("th", { text: k }), el("td", { text: v })])))]),
      (s.warnings || []).length ? el("div.notice.warn", {}, [el("ul", {}, s.warnings.map((w) => el("li", { text: w })))]) : null,
    ]),
  ];
  return el("div.turn.agent", {}, [el("div.card", {}, bits)]);
}

async function pasteStructure(app) {
  const text = window.prompt("Paste a structure (CIF, XYZ, POSCAR or PDB) or a SMILES string:");
  if (!text || !text.trim()) return;
  const name = window.prompt("Name for this input:", text.includes("\n") ? "pasted.cif" : "pasted.smi");
  if (!name) return;
  if (!app.sessionId) app.sessionId = (await api.newSession()).id;
  try {
    const res = await api.paste(app.sessionId, name, text);
    app.session = app.session || { uploads: [] };
    app.session.uploads = (app.session.uploads || []).concat(res.upload);
    app.chat.composer.refreshFiles();
    app.chat.inner.append(uploadCard(res.upload));
    app.chat.scrollToEnd();
    app.refreshSessions();
  } catch (e) {
    app.chat.inner.append(el("div.turn.agent", {}, [el("div.notice.bad", { text: e.message })]));
  }
}

export function sessionLabel(s) {
  return `${s.title || "Untitled"} · ${s.n_runs || 0} run${s.n_runs === 1 ? "" : "s"} · ${timeAgo(s.updated)}`;
}
