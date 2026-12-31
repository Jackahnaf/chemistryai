// The provenance panel: what a run was, and the button that runs it again.
//
// One card, used by the run page, the workflow page and the comparison page, so "Reproduce" means
// the same thing and shows the same evidence wherever a result appears. The panel never says a run
// can be repeated exactly without asking the server, and never starts a reproduction that would
// quietly use a different model, checkpoint or configuration.
import { api } from "./api.js";
import { clear, el } from "./dom.js";

const short = (s, n = 16) => (typeof s === "string" && s.length > n ? `${s.slice(0, n)}…` : s || "—");
const val = (entry) =>
  entry && typeof entry === "object" && "unavailable" in entry
    ? (entry.unavailable ? `unavailable — ${entry.unavailable}` : String(entry.value))
    : String(entry ?? "—");

/** The differences the server found, written out so the researcher decides with them in front of them. */
function differenceList(rows, kind) {
  return el("table.data", {}, [
    el("thead", {}, [el("tr", {}, ["What", "Recorded", "Now", "Why it matters"].map((h) => el("th", { text: h })))]),
    el("tbody", {}, rows.map((d) => el("tr", {}, [
      el("td", {}, [el("span.tag." + (kind === "blocking" ? "bad" : "warn"), { text: kind === "blocking" ? "blocks" : "changed" }),
                    el("span", { text: ` ${d.what}` })]),
      el("td.n", { text: String(d.recorded ?? "—") }),
      el("td.n", { text: String(d.now ?? "—") }),
      el("td.small", { text: d.why || "" }),
    ]))),
  ]);
}

function manifestTable(man) {
  const hw = man.machine.hardware;
  const rows = [
    ["Manifest version", man.manifest_version],
    ["Machine", `${val(hw.platform)} · ${val(hw.cpu_count)} cores · ${val(hw.memory_gb)} GB`],
    ["Accelerator", val(hw.gpu)],
    ["Python", `${val(man.machine.interpreter.python)} (${val(man.machine.interpreter.implementation)})`],
    ["Compute backend", man.machine.settings.backend],
  ];
  if (man.lineage && man.lineage.reproduction_of) rows.push(["Reproduction of", man.lineage.reproduction_of]);
  if (man.lineage && man.lineage.reused_results_from) rows.push(["Reused results from", man.lineage.reused_results_from]);

  const runs = (man.runs || []).map((r) => {
    const m = r.model || {};
    const w = m.weights || {};
    const inputs = Object.entries(r.inputs.checksums || {});
    return el("div.stack.wf-step", {}, [
      el("div.rowgap", { style: "align-items:baseline" }, [
        el("b", { text: r.step ? `${r.step} — ${m.name || m.model_id}` : (m.name || m.model_id) }),
        el("span.muted.small", { text: r.task_name || r.task || "" }),
        el("span.spacer"),
        el("span.tag" + ((r.step_status || r.status) === "succeeded" || (r.step_status || r.status) === "reused" ? ".ok" : ".bad"),
           { text: r.step_status || r.status }),
      ]),
      el("table.data", {}, [el("tbody", {}, [
        ["Model version", m.available === false ? "no longer in the registry" : m.version],
        ["Adapter", m.adapter ? `${m.adapter}${Object.keys(m.adapter_config || {}).length
          ? " " + JSON.stringify(m.adapter_config) : ""}` : "—"],
        ["Environment", m.environment || "—"],
        ["Checkpoint", w.state === "on_disk"
          ? `${w.local_path} · sha256 ${short(w.identifier)}${w.matches_record === false ? " — does not match the model record" : ""}`
          : (w.note || w.state || "—")],
        ["Parameters", Object.keys(r.params || {}).length ? JSON.stringify(r.params) : "none"],
        ["Outputs", r.outputs.sha256 ? `sha256 ${short(r.outputs.sha256)} over ${r.outputs.keys.length} fields` : "—"],
      ].map(([k, v]) => el("tr", {}, [el("td", { text: k }), el("td.n", { text: String(v ?? "—") })])))]),
      inputs.length ? el("div.small", {}, [el("b", { text: "Input checksums" })]) : null,
      inputs.length ? el("table.data", {}, [el("tbody", {}, inputs.map(([k, v]) => el("tr", {}, [
        el("td", { text: k }), el("td.n", { text: `sha256 ${short(v.sha256, 24)}` }), el("td.n", { text: `${v.bytes} B` }),
      ])))]) : null,
      (r.hand_overs || []).length ? el("div.small.muted", {}, [el("b", { text: "Taken from earlier steps: " }),
        el("span", { text: r.hand_overs.map((h) => `${h.from_step} → ${h.field} (${h.what_was_done})`).join("; ") })]) : null,
      Object.keys(r.software.reported_by_the_run || {}).length
        ? el("div.small.muted", { text: "Software: " + Object.entries(r.software.reported_by_the_run)
            .map(([k, v]) => {
              const now = (r.software.installed_now_in_that_environment || {})[k];
              return now && now !== v ? `${k} ${v} (now ${now})` : `${k} ${v}`;
            }).join(", ") })
        : null,
    ].filter(Boolean));
  });

  return el("div.stack", {}, [
    el("table.data", {}, [el("tbody", {}, rows.map(([k, v]) =>
      el("tr", {}, [el("td", { text: k }), el("td.n", { text: String(v ?? "—") })])))]),
    ...runs,
    el("div.small.muted", { text: man.secrets }),
  ]);
}

/**
 * The card that goes under a finished job.
 * `onNewJob(job)` is called with the new job when a reproduction starts, so the page that owns the
 * view can follow it; without it the card polls and reports the outcome itself.
 */
export function reproducibilityCard(job, { onNewJob = null } = {}) {
  const body = el("div.card-body.stack");
  const card = el("div.card", {}, [
    el("div.card-head", {}, [el("h4", { text: "Provenance and reproduction" }),
      el("span.hint", { text: `Job ${job.id}` })]),
    body,
  ]);
  body.append(el("div.hint", { text: "Loading what was recorded for this run…" }));

  (async () => {
    let state, man;
    try {
      [state, man] = await Promise.all([api.reproducibility(job.id), api.provenance(job.id)]);
    } catch (e) {
      clear(body).append(el("div.notice.bad", { text: `The provenance record could not be read: ${e.message}` }));
      return;
    }
    paint(state, man);
  })();

  function paint(state, man) {
    clear(body);
    const tone = state.exact_conditions ? "ok" : state.can_reproduce ? "warn" : "bad";
    body.append(el(`div.notice.${tone}`, { text: state.message }));

    if (job.reproduction) {
      const r = job.reproduction;
      const verdict = r.outputs_identical === true
        ? "Every output field is byte-for-byte identical to the run this reproduces."
        : r.outputs_identical === false
          ? "The outputs are not identical to the run this reproduces."
          : "This run reproduces an earlier one; its outputs have not been compared.";
      body.append(el(`div.notice.${r.outputs_identical === true ? "ok" : "warn"}.small`, {}, [
        el("div", { text: verdict }),
        ...Object.entries(r.how_far_apart || {}).map(([which, how]) => el("div.small.muted", {
          text: `${which}: largest difference ${how.largest_absolute_difference.toPrecision(3)} `
              + `(${how.largest_relative_difference.toPrecision(3)} relative) over `
              + `${how.numeric_fields_compared} numbers. ${how.reading}`,
        })),
      ]));
    }

    if (state.blocking.length) body.append(el("div.small", {}, [el("b", { text: "What stands in the way" })]),
                                           differenceList(state.blocking, "blocking"));
    if (state.changed.length) body.append(el("div.small", {}, [el("b", { text: "What has changed since this ran" })]),
                                          differenceList(state.changed, "changed"));

    const ack = el("input", { type: "checkbox" });
    const run = el("button.btn.small.primary", { text: "Reproduce this run", disabled: !state.can_reproduce });
    const status = el("span.small.muted");
    run.addEventListener("click", async () => {
      if (state.changed.length && !ack.checked) {
        status.textContent = "Confirm the differences first: they will be recorded with the new run.";
        return;
      }
      run.disabled = true;
      status.textContent = "Starting…";
      try {
        const fresh = await api.reproduceJob(job.id, state.changed.length > 0);
        status.textContent = `Started as job ${fresh.id}.`;
        if (onNewJob) onNewJob(fresh);
        else follow(fresh);
      } catch (e) {
        run.disabled = false;
        status.textContent = "";
        body.append(el("div.notice.bad.small", { text: e.message }));
      }
    });

    body.append(el("div.rowgap", { style: "align-items:center" }, [
      run,
      state.changed.length
        ? el("label.rowgap.small", { style: "align-items:center;gap:5px" },
             [ack, el("span", { text: "I have read the differences above and want to run it anyway" })])
        : null,
      status,
    ].filter(Boolean)));

    body.append(el("div.rowgap.small", {}, [
      el("a", { href: `/api/jobs/${job.id}/files/provenance.json`, download: "provenance.json",
                text: "Download the manifest (JSON)" }),
      el("a", { href: `/api/jobs/${job.id}/files/reproducibility.md`, download: "reproducibility.md",
                text: "Download the report (Markdown)" }),
    ]));

    const details = el("div");
    const toggle = el("button.btn.small", { text: "Show what was recorded" });
    let open = false;
    toggle.addEventListener("click", () => {
      open = !open;
      toggle.textContent = open ? "Hide what was recorded" : "Show what was recorded";
      clear(details);
      if (open) details.append(manifestTable(man));
    });
    body.append(toggle, details);
  }

  async function follow(fresh) {
    const line = el("div.small.muted", { text: `Reproduction ${fresh.id}: ${fresh.status}…` });
    body.append(line);
    let v = fresh;
    for (let i = 0; i < 600 && (v.status === "queued" || v.status === "running"); i++) {
      await new Promise((r) => setTimeout(r, i < 20 ? 800 : 2000));
      try { v = await api.job(fresh.id); } catch { break; }
      line.textContent = `Reproduction ${fresh.id}: ${v.status}…`;
    }
    const r = v.reproduction || {};
    line.textContent = `Reproduction ${fresh.id} ${v.status}.`;
    body.append(el(`div.notice.${r.outputs_identical === true ? "ok" : "warn"}.small`, {
      text: r.outputs_identical === true
        ? "Every output field came out byte-for-byte identical to this run."
        : r.outputs_identical === false
          ? "The outputs are not identical to this run. Open the new run's manifest to see which fields differ."
          : "The new run finished; its outputs could not be compared with this one.",
    }));
  }

  return card;
}
