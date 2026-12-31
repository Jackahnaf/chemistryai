// Benchmarks: run several models on the same scientific problem and read what came out.
//
// The page keeps three kinds of number visibly apart, because conflating them is the usual way a
// comparison misleads: accuracy against a reference that does not come from any model here,
// difference between two models, and what the run cost. There is no overall score and no ranking,
// and every metric carries what it measures and when it means anything.
//
// The last thing on the page is the bridge to the other feature: once a researcher can see which
// model is closest to the reference on their kind of problem, one button carries that model into
// the workflow builder as the first step.

import { api, ApiError } from "./api.js";
import { reproducibilityCard } from "./provenance.js";
import { el, clear, fmtDuration, disclosure } from "./dom.js";

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const FAMILY_TAG = { accuracy: "ok", difference: "", resource: "" };

/** Numbers here span machine precision to tens of degrees, so a fixed format would hide one end. */
function fmtValue(v, digits = 4) {
  if (v === null || v === undefined) return "—";
  if (typeof v === "string") return v;
  if (typeof v !== "number") return JSON.stringify(v);
  if (v === 0) return "0";
  const a = Math.abs(v);
  if (a < 1e-3 || a >= 1e6) return v.toExponential(2);
  return Number(v.toPrecision(digits)).toString();
}

function shortSeries(v) {
  if (!Array.isArray(v)) return fmtValue(v);
  const head = v.slice(0, 3).map((x) => fmtValue(x, 4)).join(", ");
  return v.length > 3 ? `[${head}, … ] (${v.length} values)` : `[${head}]`;
}

export async function benchmarksView(app) {
  const root = el("div.pad");
  const listHost = el("div.stack");
  const runHost = el("div.stack");
  root.append(
    el("p.hint", { text: "A benchmark runs several models on the same scientific problem and measures "
      + "what each one produced against a reference that does not come from any of them. Accuracy, the "
      + "difference between two models and what a run cost are reported separately and never added "
      + "together: there is no overall score, because a model that is better on one quantity can be "
      + "worse on another." }),
    listHost, runHost);

  let catalogue;
  try {
    catalogue = await api.benchmarks();
  } catch (e) {
    listHost.append(el("div.notice.bad", { text: e.message }));
    return root;
  }

  const shown = catalogue.benchmarks.filter((b) => !app.discipline || b.discipline === app.discipline);
  clear(listHost).append(el("div.card", {}, [
    el("div.card-head", {}, [el("h4", { text: "Benchmarks" }),
      el("span.hint", { text: `${shown.length} of ${catalogue.count}` })]),
    el("div.card-body.stack", {}, shown.length
      ? shown.map((b) => benchmarkCard(b, catalogue))
      : [el("div.side-empty", { text: "No benchmark for this discipline yet." })]),
  ]));

  function benchmarkCard(b, cat) {
    // start with two models that can actually run here, so the first click is not a refusal
    const envs = (app.health || {}).environments || {};
    const ready = (m) => envs[m.environment] !== false;
    const order = b.eligible_models.filter(ready).concat(b.eligible_models.filter((m) => !ready(m)));
    const chosen = new Set(order.slice(0, 2).map((m) => m.id));
    const list = el("div.rowgap");
    for (const m of b.eligible_models) {
      const box = el("input", { type: "checkbox", checked: chosen.has(m.id), disabled: !ready(m) });
      box.addEventListener("change", () => (box.checked ? chosen.add(m.id) : chosen.delete(m.id)));
      list.append(el("label.rowgap", { style: "align-items:center;gap:5px",
        title: `${m.name} ${m.version} · environment ${m.environment}` },
        [box, el("span", { text: `${m.name} ${m.version}` }),
         ready(m) ? null : el("span.tag.warn", { text: "environment not installed" })].filter(Boolean)));
    }
    const refTag = b.reference_kind === "none"
      ? el("span.tag.warn", { text: "no ground truth" })
      : el("span.tag.ok", { text: b.reference_kind.replace("_", " ") });

    return el("div.stack", { style: "margin-bottom:16px" }, [
      el("div.rowgap", { style: "align-items:baseline" }, [
        el("b", { text: b.name }), el("span.tag", { text: b.discipline }), refTag,
        el("span.muted.small", { text: `${b.cases.length} case${b.cases.length === 1 ? "" : "s"} · ${b.task_name}` }),
      ]),
      el("div.small.muted", { text: b.description }),
      el("div.small", {}, [el("b", { text: "Reference: " }), cat.reference_kinds[b.reference_kind]]),
      b.no_ground_truth_reason ? el("div.notice.warn.small", { text: b.no_ground_truth_reason }) : null,
      el("div.small", {}, [el("b", { text: "Source: " }), b.source.citation || "—",
        b.source.url ? el("a", { href: b.source.url, target: "_blank", rel: "noopener", text: " link" }) : null,
        el("span.muted", { text: ` · licence ${(b.license || {}).spdx || "unspecified"}` })].filter(Boolean)),
      el("div.small", {}, [el("span.muted", { text: "Models that execute this task here: " })]),
      list,
      el("div.rowgap", {}, [
        el("button.btn.small.primary", { text: "Run the comparison", onclick: () =>
          start(b, [...chosen]) }),
        b.limitations.length ? disclosure(`${b.limitations.length} limitations of this benchmark`, () =>
          el("ul.small", {}, b.limitations.map((x) => el("li", { text: x })))) : null,
      ].filter(Boolean)),
    ].filter(Boolean));
  }

  /* ------------------------------------------------------------------ running */
  async function start(bench, modelIds) {
    clear(runHost).append(el("div.card", {}, [el("div.card-body", {}, [el("span.spin"), " Queueing…"])]));
    runHost.scrollIntoView({ behavior: "smooth", block: "start" });
    let job;
    try {
      job = await api.runBenchmark({ benchmark_id: bench.id, model_ids: modelIds });
    } catch (e) {
      clear(runHost).append(el("div.notice.bad", { text: e instanceof ApiError && e.body
        ? (e.body.message || e.message) : e.message }));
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
      clear(runHost).append(progressOrReport(job));
      if (job.status === "succeeded" || job.status === "failed") return;
      await sleep(i < 30 ? 1000 : 2500);
    }
  }

  function progressOrReport(job) {
    const steps = job.steps || [];
    const done = steps.filter((s) => ["succeeded", "reused", "failed", "skipped"].includes(s.status)).length;
    if (job.status === "queued" || job.status === "running") {
      return el("div.card", {}, [el("div.card-body.rowgap", { style: "align-items:center" }, [
        el("span.spin"),
        el("span", { text: `${done} of ${steps.length} runs finished. Each model runs every case; models in `
          + "different environments run at the same time." }),
      ])]);
    }
    const report = ((job.result || {}).benchmark) || {};
    if (!report.ok) {
      return el("div.card", {}, [el("div.card-body", {}, [
        el("div.notice.bad", { text: report.message || "The runs finished but no report was produced." }),
      ])]);
    }
    return reportCard(job, report);
  }

  function reportCard(job, r) {
    const b = r.benchmark;
    const body = el("div.card-body.stack");

    body.append(el("div.notice.small", {}, [
      el("div", {}, [el("b", { text: "Reference: " }), b.reference_kind_description]),
      el("div.small.muted", { text: b.source.citation || "" }),
    ]));

    // models and what they cost
    body.append(el("h4", { text: "Models compared" }));
    body.append(el("table.data", {}, [
      el("thead", {}, [el("tr", {}, ["Model", "Version", "Environment", "Cases run", "Total time", "Fitted against"]
        .map((h) => el("th", { text: h })))]),
      el("tbody", {}, r.models.map((m) => el("tr", {}, [
        el("td", { text: m.name }), el("td", { text: m.version }), el("td", { text: m.environment || "—" }),
        el("td.n", { text: `${m.cases_completed}/${m.cases_attempted}` }),
        el("td.n", { text: m.runtime_s.total === null ? "—" : fmtDuration(m.runtime_s.total) }),
        el("td", { text: m.reference_level }),
      ]))),
    ]));
    body.append(el("div.small.muted", { text: r.models[0] ? r.models[0].runtime_s.note : "" }));

    // the summary, when the metrics can honestly be averaged
    if (r.summary.length) {
      body.append(el("h4", { text: "Mean absolute error over the cases" }));
      body.append(el("table.data", {}, [
        el("thead", {}, [el("tr", {}, ["Model", "Unit", "Cases", "Mean absolute error", "Worst case"]
          .map((h) => el("th", { text: h })))]),
        el("tbody", {}, r.summary.map((s) => el("tr", {}, [
          el("td", { text: s.model_id }), el("td", { text: s.unit || "—" }),
          el("td.n", { text: String(s.cases_with_a_reference) }),
          el("td.n", { text: fmtValue(s.mean_absolute_error) }),
          el("td.n", { text: fmtValue(s.worst_case_absolute_error) }),
        ]))),
      ]));
    }
    body.append(el("div.small.muted", { text: r.summary_note }));

    for (const c of r.cases) body.append(caseCard(job, c, r));

    body.append(el("div.card", {}, [
      el("div.card-head", {}, [el("h4", { text: "What these numbers do and do not say" })]),
      el("div.card-body", {}, [el("ul.small", {}, r.notes.map((n) => el("li", { text: n })))]),
    ]));

    body.append(el("div.rowgap", {}, [
      el("a.btn.small", { href: `/api/jobs/${job.id}/files/benchmark.json`, download: "benchmark.json",
                          text: "Download the comparison record" }),
      el("a.btn.small", { href: `/api/jobs/${job.id}/files/workflow.json`, download: "workflow.json",
                          text: "Download the run record" }),
      el("button.btn.small", { text: "Run it again", onclick: async () => {
        clear(runHost).append(el("div.card", {}, [el("div.card-body", {}, [el("span.spin"), " Queueing…"])]));
        try { await follow((await api.rerunWorkflow(job.id)).id); }
        catch (e) { clear(runHost).append(el("div.notice.bad", { text: e.message })); }
      } }),
    ]));

    body.append(reproducibilityCard(job, { onNewJob: (fresh) => follow(fresh.id) }));

    // the bridge to workflows
    body.append(useInWorkflow(b, r));

    return el("div.card", {}, [
      el("div.card-head", {}, [el("h4", { text: b.name }), el("span.spacer"),
        el(`span.tag.${job.status === "succeeded" ? "ok" : "bad"}`,
           { text: job.status === "succeeded" ? "completed" : "some runs failed" })]),
      body,
    ]);
  }

  function caseCard(job, c, r) {
    const rows = [];
    rows.push(el("div.rowgap", { style: "align-items:baseline" }, [
      el("b", { text: c.case }), el("span.muted.small", { text: c.description }),
      el("span.spacer"),
      c.inputs_identical_across_models
        ? el("span.tag.ok", { title: `Input checksum ${String(c.input_digest).slice(0, 12)}`,
                              text: "same input for every model" })
        : el("span.tag.bad", { text: "inputs differ" }),
      c.settings_identical_across_models === false
        ? el("span.tag.warn", {
            title: Object.entries(c.settings_per_model || {})
              .map(([m, p]) => `${m}: ${JSON.stringify(p)}`).join("\n"),
            text: "solver settings differ",
          })
        : null,
    ].filter(Boolean)));
    if (c.note) rows.push(el("div.small.muted", { text: c.note }));

    rows.push(el("table.data", {}, [
      el("thead", {}, [el("tr", {}, [`${c.quantity}${c.unit ? ` (${c.unit})` : ""}`, "Model", "Value", "Time"]
        .map((h) => el("th", { text: h })))]),
      el("tbody", {}, (c.reference ? [el("tr", {}, [
        el("td", { text: "reference" }),
        el("td", { text: c.reference.kind.replace("_", " ") }),
        el("td.n", { text: shortSeries(c.reference.value) }),
        el("td", { text: "—" }),
      ])] : []).concat(c.predictions.map((p) => el("tr", {}, [
        el("td", { text: "prediction" }), el("td", { text: p.model_id }),
        el("td.n", { text: shortSeries(p.value) }),
        el("td.n", { text: p.runtime_s === null || p.runtime_s === undefined ? "—" : fmtDuration(p.runtime_s) }),
      ])))),
    ]));

    for (const group of [["accuracy", c.accuracy], ["difference", c.differences]]) {
      const [family, entries] = group;
      if (!entries.length) continue;
      rows.push(el("div.small", {}, [el("b", { text: family === "accuracy"
        ? "Accuracy against the reference" : "Difference between the models" })]));
      for (const row of entries) {
        const who = row.model_id || (row.models || []).join(" vs ");
        rows.push(el("div.rowgap.small", { style: "align-items:baseline" },
          [el("span.muted", { text: `${who}: ` })].concat(row.results.map((res) => res.ok
            ? el(`span.tag${FAMILY_TAG[res.family] ? "." + FAMILY_TAG[res.family] : ""}`,
                 { title: `${res.measures} Meaningful when: ${res.meaningful_when}`,
                   text: res.value !== undefined
                     ? `${res.label} ${fmtValue(res.value)}${res.unit ? " " + res.unit : ""}`
                     : Object.entries(res.values).filter(([k]) => ["precision", "recall", "f1"].includes(k))
                         .map(([k, v]) => `${k} ${fmtValue(v)}`).join(" · ") })
            : el("span.tag.warn", { title: res.reason, text: `${res.label}: not computed` })))));
      }
    }
    for (const p of c.problems) {
      rows.push(el("div.notice.bad.small", { text: `${p.model_id ? p.model_id + ": " : ""}${p.message}` }));
    }
    if (c.field_comparison) {
      rows.push(disclosure("The task's own comparable fields, side by side", () => fieldTable(c.field_comparison)));
    }
    rows.push(el("div.small.muted", {}, [el("span", { text: "Downloads: " })].concat(
      c.predictions.map((p) => el("a", { href: `/api/jobs/${job.id}/files/${p.step}__result.json`,
                                         download: `${p.step}__result.json`, text: ` ${p.model_id} ` })))));
    return el("div.stack.wf-step", {}, rows);
  }

  function fieldTable(fc) {
    return el("div.stack", {}, (fc.fields || []).map((f) => el("div.stack", {}, [
      el("div.rowgap", {}, [el("b", { text: `${f.label} (${f.unit})` }),
        f.comparable ? el("span.tag.ok", { text: "comparable" }) : el("span.tag.warn", { text: "not comparable" })]),
      f.not_comparable_reason ? el("div.small.warn", { text: f.not_comparable_reason }) : null,
      f.note ? el("div.small.muted", { text: f.note }) : null,
      el("table.data", {}, [el("tbody", {}, f.values.map((v) => el("tr", {}, [
        el("td", { text: v.model_name }), el("td.n", { text: shortSeries(v.value) })])))]),
    ].filter(Boolean))).concat((fc.notes || []).map((n) => el("div.small.muted", { text: n }))));
  }

  /** Carry the chosen model straight into the workflow builder as a first step. */
  function useInWorkflow(b, r) {
    const sel = el("select", {}, r.models.map((m) => el("option", { value: m.id, text: `${m.name} ${m.version}` })));
    return el("div.card", {}, [
      el("div.card-head", {}, [el("h4", { text: "Use one of these models in a workflow" })]),
      el("div.card-body.stack", {}, [
        el("div.small.muted", { text: `Opens the workflow builder with a ${b.task_name} step already set to the `
          + "model you pick here, so the model you chose on the evidence is the one that does the work." }),
        el("div.rowgap", { style: "align-items:center" }, [
          sel,
          el("button.btn.small.primary", { text: "Open the builder with this model", onclick: () => {
            sessionStorage.setItem("scicore.seedWorkflowStep", JSON.stringify({
              task: b.task, model_id: sel.value,
              inputs: (b.cases[0] || {}).inputs || {}, params: (b.cases[0] || {}).params || {},
              from_benchmark: b.id,
            }));
            app.go("workflows");
          } }),
        ]),
      ]),
    ]);
  }

  return root;
}
