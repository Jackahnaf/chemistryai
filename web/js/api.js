// The only place that talks to the backend.

/* An HTTP error that keeps the server's body, so a form can show which field is wrong. */
export class ApiError extends Error {
  constructor(message, status, body) {
    super(message);
    this.status = status;
    this.body = body;
  }
}

async function req(path, opts = {}) {
  let res;
  try {
    res = await fetch(path, opts);
  } catch (e) {
    throw new Error(`Could not reach the SciCore server (${e.message}). Is it still running?`);
  }
  const text = await res.text();
  let body = null;
  try { body = text ? JSON.parse(text) : null; } catch { /* non-JSON error page */ }
  if (!res.ok) {
    const detail = (body && (body.detail || body.message)) || text.slice(0, 300) || res.statusText;
    throw new ApiError(typeof detail === "string" ? detail : JSON.stringify(detail), res.status, body);
  }
  return body;
}

const json = (path, payload) =>
  req(path, { method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload) });

export const api = {
  health: () => req("/api/health"),
  meta: () => req("/api/meta"),
  models: (params = {}) => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (v !== "" && v !== null && v !== undefined) q.set(k, v);
    return req(`/api/models${q.toString() ? "?" + q : ""}`);
  },
  model: (id) => req(`/api/models/${encodeURIComponent(id)}`),
  task: (id) => req(`/api/tasks/${encodeURIComponent(id)}`),
  examples: () => req("/api/examples"),
  audit: () => req("/api/audit"),
  query: (query, opts = {}) => json("/api/query", { query, limit: opts.limit ?? 8, only_runnable: !!opts.onlyRunnable, use_llm: opts.useLlm }),
  chat: (sessionId, message, opts = {}) => json("/api/chat", { session_id: sessionId, message, confirm: opts.confirm, use_llm: opts.useLlm }),
  sessions: () => req("/api/sessions"),
  session: (id) => req(`/api/sessions/${encodeURIComponent(id)}`),
  newSession: () => req("/api/sessions", { method: "POST" }),
  deleteSession: (id) => req(`/api/sessions/${encodeURIComponent(id)}`, { method: "DELETE" }),
  upload: (sessionId, file) => {
    const fd = new FormData();
    fd.append("file", file, file.name);
    return req(`/api/sessions/${encodeURIComponent(sessionId)}/upload`, { method: "POST", body: fd });
  },
  paste: (sessionId, name, text) => {
    const fd = new FormData();
    fd.append("name", name);
    fd.append("text", text);
    return req(`/api/sessions/${encodeURIComponent(sessionId)}/paste`, { method: "POST", body: fd });
  },
  readiness: () => req("/api/readiness"),
  preflight: (payload) => json("/api/preflight", payload),
  submitJob: (payload) => json("/api/jobs", payload),
  job: (id) => req(`/api/jobs/${encodeURIComponent(id)}`),
  run: (payload) => json("/api/run", payload),
  benchmarks: () => req("/api/benchmarks"),
  benchmark: (id) => req(`/api/benchmarks/${encodeURIComponent(id)}`),
  metricCatalogue: () => req("/api/benchmarks/metrics"),
  runBenchmark: (payload) => json("/api/benchmarks/run", payload),
  workflows: () => req("/api/workflows"),
  workflowCompatibility: (params = {}) => {
    const q = new URLSearchParams();
    for (const [k, v] of Object.entries(params)) if (v) q.set(k, v);
    return req(`/api/workflows/compatibility${q.toString() ? "?" + q : ""}`);
  },
  validateWorkflow: (workflow) => json("/api/workflows/validate", { workflow }),
  saveWorkflow: (workflow) => json("/api/workflows", { workflow }),
  deleteWorkflow: (id) => req(`/api/workflows/${encodeURIComponent(id)}`, { method: "DELETE" }),
  runWorkflow: (payload) => json("/api/workflows/run", payload),
  rerunWorkflow: (jobId, overrides = {}) => json(`/api/jobs/${encodeURIComponent(jobId)}/rerun`, { overrides }),
  provenance: (jobId) => req(`/api/jobs/${encodeURIComponent(jobId)}/provenance`),
  reproducibility: (jobId) => req(`/api/jobs/${encodeURIComponent(jobId)}/reproducibility`),
  reproduceJob: (jobId, acknowledge = false) =>
    json(`/api/jobs/${encodeURIComponent(jobId)}/reproduce`, { acknowledge_differences: !!acknowledge }),
  compare: (payload) => json("/api/compare", payload),
};
