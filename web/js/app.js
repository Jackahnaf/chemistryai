// Application shell: navigation, session list, status bar.

import { api } from "./api.js";
import { el, clear, timeAgo } from "./dom.js";
import { chatView, renderSession } from "./chat.js";
import { modelsView, tasksView, discoverView, jobsView, auditView } from "./registry.js";
import { runView } from "./run.js";
import { workflowsView } from "./workflows.js";
import { benchmarksView } from "./benchmarks.js";

const VIEWS = [
  { id: "workspace", label: "Workspace", hint: "Describe a calculation in plain language" },
  { id: "discover", label: "Find a model", hint: "Free-text search over the verified registry" },
  { id: "models", label: "Model registry", hint: "Every model, what it does and its limitations" },
  { id: "run", label: "Run a model", hint: "Fill in a task's inputs and execute, or compare models side by side" },
  { id: "workflows", label: "Workflows", hint: "Connect several models into one piece of work and run it" },
  { id: "benchmarks", label: "Benchmarks", hint: "Run several models on the same problem and measure what each produced" },
  { id: "tasks", label: "Tasks", hint: "The calculations this deployment supports" },
  { id: "jobs", label: "This session's runs", hint: "Execution records for the current session" },
  { id: "audit", label: "Audit report", hint: "What was verified, and against which reference" },
];

const app = {
  meta: null,
  health: null,
  sessionId: null,
  session: null,
  sessions: [],
  view: "workspace",
  discipline: "",          // "" = all disciplines; otherwise chemistry | physics | biology
  useLlm: undefined,
  sending: false,
  go,
  refreshSessions,
  setDiscipline,
};

const viewHost = document.getElementById("view");
const titleEl = document.getElementById("view-title");
const subEl = document.getElementById("view-sub");
const actionsEl = document.getElementById("view-actions");

/* ------------------------------------------------------------------ nav */

const DISCIPLINE_LABELS = { chemistry: "Chemistry", physics: "Physics", biology: "Biology" };

function buildDisciplineBar() {
  const bar = clear(document.getElementById("discipline-bar"));
  const entries = [{ id: "", label: "All disciplines", description: "Every task and model in the registry." }]
    .concat((app.meta.disciplines || []).map((x) => ({
      id: x.id, label: DISCIPLINE_LABELS[x.id] || x.id, description: x.description, stats: x.stats || {},
    })));
  for (const e of entries) {
    const n = e.stats ? e.stats.models : null;
    bar.append(el("button.pill", {
      dataset: { discipline: e.id },
      title: e.description || "",
      "aria-current": app.discipline === e.id ? "true" : "false",
      onclick: () => setDiscipline(e.id),
    }, [e.label, n !== null && n !== undefined ? el("span.count", { text: String(n) }) : null].filter(Boolean)));
  }
}

function markDisciplineBar() {
  for (const b of document.querySelectorAll("#discipline-bar button")) {
    b.setAttribute("aria-current", b.dataset.discipline === app.discipline ? "true" : "false");
  }
}

async function setDiscipline(id) {
  if (app.discipline === id) return;
  app.discipline = id;
  markDisciplineBar();
  markNav();
  // The workspace keeps the conversation, but its starting prompts are per-discipline, so
  // re-render it when nothing has been asked yet.
  if (app.view !== "workspace") await go(app.view);
  else if (app.chat && !(app.session && (app.session.messages || []).length)) renderSession(app);
}

function buildNav() {
  const nav = clear(document.getElementById("nav"));
  for (const v of VIEWS) {
    nav.append(el("button", {
      text: v.label,
      dataset: { view: v.id },
      onclick: () => go(v.id),
    }));
  }
  markNav();
}

function markNav() {
  for (const b of document.querySelectorAll("#nav button")) {
    b.setAttribute("aria-current", b.dataset.view === app.view ? "true" : "false");
  }
  const d = app.discipline;
  const stats = (app.meta && app.meta.stats) || {};
  const byDiscipline = (stats.by_discipline || {})[d];
  const counts = {
    models: app.meta ? (d ? (byDiscipline ? byDiscipline.models : 0) : stats.models + stats.tools) : null,
    tasks: app.meta ? (app.meta.tasks || []).filter((t) => !d || t.discipline === d).length : null,
    jobs: app.session ? (app.session.runs || []).length : null,
  };
  for (const b of document.querySelectorAll("#nav button")) {
    const c = counts[b.dataset.view];
    const existing = b.querySelector(".count");
    if (existing) existing.remove();
    if (c !== null && c !== undefined) b.append(el("span.count", { text: String(c) }));
  }
}

async function go(viewId, opts = {}) {
  app.view = viewId;
  const v = VIEWS.find((x) => x.id === viewId) || VIEWS[0];
  titleEl.textContent = v.label;
  subEl.textContent = v.hint;
  clear(actionsEl);
  markNav();
  document.body.classList.remove("nav-open");
  if (location.hash.slice(1) !== viewId) history.replaceState(null, "", `#${viewId}`);

  clear(viewHost);
  if (viewId === "workspace") {
    viewHost.append(chatView(app));
    actionsEl.append(el("button.btn.small", { text: "New session", onclick: newSession }));
    app.chat.composer.focus();
    return;
  }
  const node = viewId === "models" ? modelsView(app)
    : viewId === "tasks" ? tasksView(app)
      : viewId === "discover" ? discoverView(app)
        : viewId === "run" ? await runView(app)
          : viewId === "workflows" ? await workflowsView(app)
            : viewId === "benchmarks" ? await benchmarksView(app)
            : viewId === "jobs" ? jobsView(app)
              : viewId === "audit" ? await auditView(app)
                : el("div.pad", { text: "Unknown view." });
  viewHost.append(node);
  if (viewId === "models" && opts.task) {
    const sel = viewHost.querySelectorAll("select")[0];
    if (sel) { sel.value = opts.task; sel.dispatchEvent(new Event("change")); }
  }
}

/* ------------------------------------------------------------------ sessions */

async function refreshSessions() {
  try {
    const res = await api.sessions();
    app.sessions = res.sessions || [];
  } catch { /* the list is not essential */ }
  if (app.sessionId) {
    try { app.session = await api.session(app.sessionId); } catch { /* deleted elsewhere */ }
  }
  renderSessions();
  markNav();
}

function renderSessions() {
  const list = clear(document.getElementById("session-list"));
  document.getElementById("session-count").textContent = app.sessions.length ? String(app.sessions.length) : "";
  if (!app.sessions.length) {
    list.append(el("div.side-empty", { text: "Nothing yet. Your conversations and their results appear here." }));
    return;
  }
  for (const s of app.sessions) {
    list.append(el("button.session-item", {
      "aria-current": s.id === app.sessionId ? "true" : "false",
      onclick: () => openSession(s.id),
    }, [
      el("span.t", { text: s.title || "Untitled session" }),
      el("span.m", { text: `${s.n_runs || 0} run${s.n_runs === 1 ? "" : "s"} · ${timeAgo(s.updated)}` }),
    ]));
  }
}

async function openSession(id) {
  app.sessionId = id;
  app.session = await api.session(id);
  renderSessions();
  markNav();
  if (app.view !== "workspace") await go("workspace");
  else renderSession(app);
}

async function newSession() {
  const s = await api.newSession();
  app.sessionId = s.id;
  app.session = s;
  await refreshSessions();
  if (app.view !== "workspace") await go("workspace");
  else renderSession(app);
}

/* ------------------------------------------------------------------ status */

function renderStatus() {
  const foot = clear(document.getElementById("status-foot"));
  const h = app.health || {};
  const a = h.assistant || {};
  const stats = (app.meta && app.meta.stats) || {};
  foot.append(
    el("div.row", {}, [
      el("span.dot.ok"),
      el("span", { text: `${stats.models ?? "—"} models · ${stats.tools ?? 0} tools · ${stats.pending ?? 0} unavailable` }),
    ]),
    el("div.row", { title: a.available ? `Planning and interpretation use ${a.model}.` : (a.without_key || "") }, [
      el(`span.dot.${a.available ? "ok" : "off"}`),
      el("span", { text: a.available ? `assistant: ${a.model}` : "assistant off (no API key)" }),
    ]),
    el("div.row", {}, [
      el("span.dot.off"),
      el("span", { text: `${Object.values(h.environments || {}).filter(Boolean).length} model environments installed` }),
    ]),
  );
  document.getElementById("brand-version").textContent = app.meta ? `v${app.meta.version}` : "";
}

/* ------------------------------------------------------------------ boot */

async function boot() {
  document.getElementById("menu-btn").addEventListener("click", () => document.body.classList.toggle("nav-open"));
  document.getElementById("new-session").addEventListener("click", newSession);
  window.addEventListener("hashchange", () => {
    const id = location.hash.slice(1);
    if (id && id !== app.view && VIEWS.some((v) => v.id === id)) go(id);
  });

  try {
    [app.meta, app.health] = await Promise.all([api.meta(), api.health()]);
  } catch (e) {
    document.getElementById("view").append(el("div.pad", {}, [
      el("div.notice.bad", {}, [el("b", { text: "The SciCore server is not responding. " }), e.message]),
      el("p.hint", { text: "Start it with: .venv/bin/uvicorn chemistryai.api:app --port 8000" }),
    ]));
    return;
  }
  buildNav();
  buildDisciplineBar();
  renderStatus();

  try {
    const res = await api.sessions();
    app.sessions = res.sessions || [];
    if (app.sessions.length) {
      app.sessionId = app.sessions[0].id;
      app.session = await api.session(app.sessionId);
    }
  } catch { /* first run */ }
  renderSessions();

  const start = location.hash.slice(1);
  await go(VIEWS.some((v) => v.id === start) ? start : "workspace");
}

boot();
