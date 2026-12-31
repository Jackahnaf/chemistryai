"""What a run was, written down well enough that someone can run it again.

Every job the job manager finishes gets two files beside its results: a versioned machine-readable
manifest (`provenance.json`) and a readable report (`reproducibility.md`). Both are built from what
actually happened — the model record as it was loaded, the checkpoint bytes on disk, the package
versions the worker reported, the inputs after preparation — never from what should have happened.

Three rules shape this module:

* **Captured, not assumed.** A value that cannot be read is recorded as `null` with a stated reason
  rather than guessed. `"unavailable"` is an honest answer; a plausible-looking wrong one is not.
* **No secrets.** Nothing here reads credentials. Environment variables are recorded by name only,
  from a short allowlist of this project's own settings, and never by value except for the compute
  backend, which is a single word naming code in this repository.
* **Reproduction is a claim that has to be earned.** Rerunning with the same configuration is not
  the same as producing the same bytes. The manifest says which conditions matched; only a
  comparison of the outputs themselves can say that the result came out identical, and that
  comparison is recorded separately, after the fact.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import platform
import re
import sys

from .registry import get_registry
from .runner import env_python
from .tasks import TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MANIFEST_VERSION = "1.0"

#: Settings of this project whose *names* are recorded when set. Values are never recorded, because
#: a deployment may point these at paths that are not ours to publish. The one exception is the
#: backend, whose value names a class in chemistryai/runner.py.
SETTINGS = ("CHEMISTRYAI_JOBS", "CHEMISTRYAI_CACHE", "CHEMISTRYAI_MAX_JOBS", "CHEMISTRYAI_MAX_QUEUE",
            "CHEMISTRYAI_JOB_TTL_DAYS", "CHEMISTRYAI_TIMEOUT", "CHEMISTRYAI_BACKEND")

_DIST = re.compile(r"^(?P<name>.+?)-(?P<version>[^-]+)\.dist-info$")


def _unavailable(reason: str) -> dict:
    return {"value": None, "unavailable": reason}


def _known(value) -> dict:
    return {"value": value, "unavailable": None}


# --------------------------------------------------------------------------- checksums


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "surrogatepass")).hexdigest()


def sha256_file(path: str) -> str | None:
    h = hashlib.sha256()
    try:
        with open(path, "rb") as fh:
            for chunk in iter(lambda: fh.read(1 << 20), b""):
                h.update(chunk)
    except OSError:
        return None
    return h.hexdigest()


def canonical(value) -> str:
    """One text form of a value, so two of them can be compared by checksum."""
    if isinstance(value, str):
        return value
    return json.dumps(value, sort_keys=True, separators=(",", ":"), default=str)


def digest(value) -> dict:
    """The checksum of one input, with enough about it to recognise what was hashed."""
    text = canonical(value)
    out = {"sha256": sha256_text(text), "bytes": len(text.encode("utf-8", "surrogatepass")),
           "type": type(value).__name__}
    if isinstance(value, str):
        out["lines"] = value.count("\n") + 1 if value else 0
        head = value.strip().splitlines()[0][:80] if value.strip() else ""
        if head:
            out["first_line"] = head
    elif isinstance(value, (int, float, bool)) or value is None:
        out["value"] = value
    return out


def digests(mapping: dict | None) -> dict:
    return {k: digest(v) for k, v in sorted((mapping or {}).items())}


def combined(mapping: dict | None) -> str:
    """One checksum over a whole input set, for comparing two runs at a glance."""
    return sha256_text(canonical({k: canonical(v) for k, v in sorted((mapping or {}).items())}))


# --------------------------------------------------------------------------- the machine


def hardware() -> dict:
    """What the run had available. Anything that cannot be read says so."""
    out = {
        "platform": _known(platform.platform()),
        "machine": _known(platform.machine()),
        "processor": _known(platform.processor() or None) if platform.processor()
                     else _unavailable("the platform does not report a processor name"),
        "cpu_count": _known(os.cpu_count()),
    }
    try:
        out["cpu_count_available_to_this_process"] = _known(len(os.sched_getaffinity(0)))
    except AttributeError:
        out["cpu_count_available_to_this_process"] = _unavailable("not reported on this platform")
    try:
        pages, size = os.sysconf("SC_PHYS_PAGES"), os.sysconf("SC_PAGE_SIZE")
        out["memory_gb"] = _known(round(pages * size / 1e9, 1))
    except (ValueError, OSError, AttributeError):
        out["memory_gb"] = _unavailable("not reported on this platform")
    out["gpu"] = _unavailable("this deployment runs on CPU and does not query for accelerators")
    return out


def interpreter() -> dict:
    return {"python": _known(platform.python_version()), "implementation": _known(platform.python_implementation()),
            "executable_is_the_server": _known(os.path.basename(sys.executable))}


def settings() -> dict:
    """Which of this project's settings were set. Names only, with the one documented exception."""
    out = {"set": sorted(k for k in SETTINGS if os.environ.get(k)),
           "note": "Names only. No value is recorded except the compute backend, which names code in this repository."}
    out["backend"] = os.environ.get("CHEMISTRYAI_BACKEND", "local")
    return out


def environment_packages(env: str) -> dict:
    """Package versions installed in a model environment, read from its dist-info directories.

    This is what is installed *now*, which is how a later reproduction can be compared with what a
    run reported at the time without executing anything.
    """
    if not env:
        return {}
    base = os.path.join(ROOT, "envs", env, "lib")
    try:
        pyvers = [d for d in os.listdir(base) if d.startswith("python")]
    except OSError:
        return {}
    found: dict[str, str] = {}
    for py in pyvers:
        site = os.path.join(base, py, "site-packages")
        try:
            entries = os.listdir(site)
        except OSError:
            continue
        for name in entries:
            m = _DIST.match(name)
            if m:
                found[m.group("name").replace("_", "-").lower()] = m.group("version")
    return found


# --------------------------------------------------------------------------- the model


def weights_record(model) -> dict:
    """The checkpoint this run used, identified by its bytes where they are on disk.

    A record that declares a sha256 is checked against the file, so a silently swapped checkpoint is
    visible rather than assumed away.
    """
    w = dict(model.weights or {})
    out = {"pretrained": bool(w.get("pretrained")), "source": w.get("source"),
           "declared_sha256": w.get("sha256"), "local_path": w.get("local_path"),
           "training_data": w.get("training_data")}
    local = w.get("local_path")
    if not w.get("pretrained"):
        out.update(state="no_learned_parameters", identifier=None,
                   note="This model has no learned parameters: its behaviour comes from its algorithm and its version.")
        return out
    if not local:
        out.update(state="bundled_or_downloaded", identifier=None,
                   note=("The checkpoint ships inside the package or is fetched by the model's own library, so its "
                         "identity is the package version recorded with this run."
                         if w.get("bundled_with_package") else
                         "The model's library downloads and caches this checkpoint itself; it is identified here by "
                         "the package version and the source URL, not by a checksum taken here."))
        return out
    path = os.path.join(ROOT, local)
    if os.path.isfile(path):
        actual = sha256_file(path)
        out.update(state="on_disk", identifier=actual, bytes=os.path.getsize(path))
    elif os.path.isdir(path):
        parts = []
        for dirpath, _, names in os.walk(path):
            for n in sorted(names):
                full = os.path.join(dirpath, n)
                parts.append(f"{os.path.relpath(full, path)}:{sha256_file(full)}")
        out.update(state="on_disk", identifier=sha256_text("\n".join(sorted(parts))), files=len(parts),
                   note="A directory of files: the identifier is a checksum over every file's name and contents.")
    else:
        out.update(state="missing", identifier=None,
                   note=f"Nothing is at {local} on this server, so the checkpoint could not be identified.")
        return out
    declared = w.get("sha256")
    if declared and out.get("identifier") and declared != out["identifier"]:
        out["matches_record"] = False
        out["note"] = ("The file on disk does not have the checksum the model record declares. The run used the file "
                       "that is there; this is recorded rather than corrected.")
    elif declared:
        out["matches_record"] = True
    return out


def model_record(model_id: str) -> dict:
    """Who computed the result: the model, its adapter, its configuration and its checkpoint."""
    try:
        model = get_registry().get(model_id)
    except KeyError:
        return {"model_id": model_id, "available": False,
                "unavailable": "this model is no longer in the registry of this deployment"}
    ex = model.execution or {}
    return {"model_id": model.id, "available": True, "name": model.name, "version": model.version,
            "adapter": ex.get("adapter"), "adapter_config": ex.get("config") or {},
            "environment": ex.get("env", ""), "status": model.status,
            "tasks": list(ex.get("tasks") or []), "license": (model.license or {}).get("spdx"),
            "weights": weights_record(model)}


# --------------------------------------------------------------------------- one run


def run_record(run: dict, *, preparation: list[str] | None = None, hand_overs: list[dict] | None = None) -> dict:
    """Everything about one model execution that a second attempt would need."""
    run = run or {}
    model = model_record(run.get("model_id", ""))
    env = model.get("environment", "")
    reported = run.get("versions") or {}
    return {
        "run_id": run.get("run_id"),
        "task": run.get("task"),
        "task_name": TASKS[run["task"]].name if run.get("task") in TASKS else None,
        "status": "succeeded" if run.get("ok") else "failed",
        "error": (run.get("error") or {}).get("kind") if not run.get("ok") else None,
        "started_at": run.get("started_at"),
        "timing": run.get("timing") or {},
        "model": model,
        "inputs": {"checksums": digests(run.get("inputs")), "combined_sha256": combined(run.get("inputs"))},
        "params": run.get("params") or {},
        "params_sha256": combined(run.get("params")),
        "preparation": list(preparation or []),
        "hand_overs": [{"field": h.get("field"), "from_step": h.get("from_step"), "from_port": h.get("from_port"),
                        "kind": h.get("kind"), "units": h.get("units"), "what_was_done": h.get("what_was_done")}
                       for h in (hand_overs or [])],
        "software": {"reported_by_the_run": reported,
                     "installed_now_in_that_environment": {k: environment_packages(env).get(k.replace("_", "-").lower())
                                                           for k in reported} if reported else {},
                     "environment": env,
                     "environment_installed": os.path.exists(env_python(env)) if env else None},
        "outputs": {"sha256": sha256_text(canonical(run.get("outputs"))) if run.get("outputs") is not None else None,
                    "keys": sorted((run.get("outputs") or {}).keys())},
        "warnings": list(run.get("warnings") or []),
    }


# --------------------------------------------------------------------------- the manifest


def manifest(job: dict) -> dict:
    """The provenance of a whole job: a single run, a comparison, or a workflow."""
    kind = job.get("kind")
    out = {
        "manifest_version": MANIFEST_VERSION,
        "job": {"id": job.get("id"), "kind": kind, "status": job.get("status"),
                "task": job.get("task") or None, "task_name": job.get("task_name"),
                "submitted_at": job.get("submitted_at"), "started_at": job.get("started_at"),
                "finished_at": job.get("finished_at")},
        "lineage": {"reproduction_of": (job.get("reproduction") or {}).get("of"),
                    "reused_results_from": job.get("reused_from"),
                    "benchmark": (job.get("benchmark") or {}).get("benchmark_id")},
        "machine": {"hardware": hardware(), "interpreter": interpreter(), "settings": settings()},
        "preparation": list(job.get("notes") or []),
        "runs": [],
        "secrets": "No credentials, tokens or environment variable values are recorded in this file.",
    }
    if kind == "workflow":
        out["workflow"] = {"definition": job.get("workflow"), "order": job.get("order"),
                           "definition_sha256": sha256_text(canonical(job.get("workflow")))}
        for sid, st in (job.get("steps") or {}).items():
            rec = run_record(st.get("run") or {}, hand_overs=st.get("hand_overs"))
            rec["step"] = sid
            rec["step_status"] = st.get("status")
            if st.get("status") == "reused":
                rec["reused_from"] = st.get("reused_from")
            if not (st.get("run") or {}).get("model_id"):
                rec["model"] = model_record(st.get("model_id", ""))
                rec["task"] = st.get("task")
            out["runs"].append(rec)
    elif kind == "compare":
        for r in (job.get("result") or {}).get("runs", []):
            out["runs"].append(run_record(r, preparation=job.get("notes")))
    else:
        out["runs"].append(run_record(job.get("result") or {}, preparation=job.get("notes")))
    out["inputs_sha256"] = combined(job.get("inputs")) if kind != "workflow" else out["workflow"]["definition_sha256"]
    if job.get("reproduction"):
        out["reproduction"] = job["reproduction"]
    return out


# --------------------------------------------------------------------------- the readable report


def _val(entry) -> str:
    if isinstance(entry, dict) and "unavailable" in entry:
        return str(entry["value"]) if entry.get("unavailable") is None else f"unavailable — {entry['unavailable']}"
    return str(entry)


def report(man: dict) -> str:
    """The same manifest as something a person reads, and can put beside a paper."""
    job, machine = man["job"], man["machine"]
    L = [f"# Reproducibility report — {job.get('task_name') or job.get('kind')}", "",
         f"Job `{job['id']}` · {job['kind']} · finished {job.get('finished_at') or 'not finished'} · "
         f"status **{job.get('status')}**",
         f"Manifest version {man['manifest_version']}. Every value below was read from the run, the model record or "
         f"this machine. Anything that could not be read says so.", ""]
    lin = man.get("lineage") or {}
    if lin.get("reproduction_of"):
        L += [f"This run is a reproduction of job `{lin['reproduction_of']}`.", ""]
    if lin.get("reused_results_from"):
        L += [f"Some steps were kept from job `{lin['reused_results_from']}` rather than computed again.", ""]

    L += ["## The machine", "",
          f"- Platform: {_val(machine['hardware']['platform'])}",
          f"- Processor: {_val(machine['hardware']['processor'])} · "
          f"{_val(machine['hardware']['cpu_count'])} cores · {_val(machine['hardware']['memory_gb'])} GB memory",
          f"- Accelerator: {_val(machine['hardware']['gpu'])}",
          f"- Python: {_val(machine['interpreter']['python'])} ({_val(machine['interpreter']['implementation'])})",
          f"- Compute backend: {machine['settings']['backend']}", ""]
    if man.get("preparation"):
        L += ["## What was done to the inputs before anything ran", ""] + \
             [f"- {n}" for n in man["preparation"]] + [""]

    for rec in man["runs"]:
        head = f"## {rec.get('step') + ' — ' if rec.get('step') else ''}{(rec['model'].get('name') or rec['model']['model_id'])}"
        L += [head, "", f"- Task: {rec.get('task_name') or rec.get('task')}",
              f"- Status: {rec.get('step_status') or rec['status']}"]
        m = rec["model"]
        if not m.get("available"):
            L += [f"- Model: `{m['model_id']}` — {m['unavailable']}", ""]
        else:
            L += [f"- Model version: {m['version']}",
                  f"- Adapter: `{m['adapter']}`" + (f" with config `{json.dumps(m['adapter_config'], sort_keys=True)}`"
                                                    if m["adapter_config"] else ""),
                  f"- Environment: `{m['environment']}`"]
            w = m["weights"]
            if w["state"] == "on_disk":
                L.append(f"- Checkpoint: `{w['local_path']}`, sha256 `{w['identifier']}`"
                         + ("" if w.get("matches_record", True) else " — **this does not match the model record**"))
            else:
                L.append(f"- Checkpoint: {w.get('note') or w['state']}")
            if w.get("training_data"):
                L.append(f"- Trained on: {w['training_data']}")
        if rec["inputs"]["checksums"]:
            L += ["- Inputs:"] + [f"    - `{k}` sha256 `{v['sha256']}` ({v['bytes']} bytes)"
                                  for k, v in rec["inputs"]["checksums"].items()]
        if rec["params"]:
            L.append(f"- Parameters: `{json.dumps(rec['params'], sort_keys=True)}`")
        for h in rec["hand_overs"]:
            L.append(f"- Taken from step `{h['from_step']}` into `{h['field']}`: {h['what_was_done']}")
        sw = rec["software"]
        if sw["reported_by_the_run"]:
            L += ["- Software the run reported:"] + \
                 [f"    - {k} {v}" + ("" if sw["installed_now_in_that_environment"].get(k) in (v, None)
                                      else f" (installed now: {sw['installed_now_in_that_environment'][k]})")
                  for k, v in sorted(sw["reported_by_the_run"].items())]
        if rec["outputs"]["sha256"]:
            L.append(f"- Outputs: sha256 `{rec['outputs']['sha256']}` over {len(rec['outputs']['keys'])} fields")
        for warn in rec["warnings"]:
            L.append(f"- Warning from the model: {warn}")
        L.append("")

    rep = man.get("reproduction")
    if rep:
        L += ["## How this compares with the run it reproduces", ""]
        if rep.get("outputs_identical") is True:
            L.append("Every output field came out byte-for-byte identical to the original run, compared after both "
                     "had finished.")
        elif rep.get("outputs_identical") is False:
            L.append("The outputs are **not** identical to the original run.")
            for which, how in (rep.get("how_far_apart") or {}).items():
                L.append(f"- `{which}`: largest difference {how['largest_absolute_difference']:.3g} "
                         f"({how['largest_relative_difference']:.3g} relative) over "
                         f"{how['numeric_fields_compared']} numbers"
                         + (f", at `{how['largest_difference_in']}`" if how.get("largest_difference_in") else "")
                         + f". {how['reading']}")
            if not rep.get("how_far_apart"):
                L.append("The differing fields are listed in `provenance.json`.")
        else:
            L.append("The outputs have not been compared with the original run.")
        for d in rep.get("differences", []):
            L.append(f"- {d['what']}: recorded {d['recorded']}, now {d['now']}")
        L.append("")

    L += ["## What this report does and does not claim", "",
          "- It records the configuration that was used, read from the run itself.",
          "- Running the same configuration again is not a guarantee of the same numbers. Models that sample, "
          "train or use threaded arithmetic can differ between runs on the same machine.",
          "- Bit-for-bit reproducibility is only ever claimed where the outputs of two runs were actually compared, "
          "and then it is stated as the result of that comparison.", ""]
    return "\n".join(L)


# --------------------------------------------------------------------------- can this be run again


def differences(man: dict) -> dict:
    """What stands between this manifest and running the same thing again on this server now.

    `blocking` entries mean the run cannot be repeated at all. `changed` entries mean it can be
    repeated but not under the recorded conditions, which the researcher is told before anything
    starts rather than after.
    """
    blocking, changed = [], []
    for rec in man.get("runs", []):
        where = f"step '{rec['step']}'" if rec.get("step") else (rec["model"].get("name") or rec["model"]["model_id"])
        m = rec["model"]
        mid = m["model_id"]
        if not m.get("available"):
            blocking.append({"what": f"{where}: the model is gone",
                             "recorded": mid, "now": "not in the registry",
                             "why": "This deployment no longer has that model, and no other model will be put in its "
                                    "place."})
            continue
        current = model_record(mid)
        if not current.get("available"):
            blocking.append({"what": f"{where}: the model is gone",
                             "recorded": f"{m.get('name') or mid} {m.get('version')}", "now": "not in the registry",
                             "why": "This deployment no longer has the model that produced this result, and no other "
                                    "model will be put in its place."})
            continue
        if current["version"] != m["version"]:
            blocking.append({"what": f"{where}: the model version changed",
                             "recorded": m["version"], "now": current["version"],
                             "why": "A different version is a different model. It will not be substituted silently; "
                                    "run it deliberately if that is what you want."})
        if current["adapter"] != m["adapter"] or current["adapter_config"] != m["adapter_config"]:
            blocking.append({"what": f"{where}: the adapter or its configuration changed",
                             "recorded": f"{m['adapter']} {json.dumps(m['adapter_config'], sort_keys=True)}",
                             "now": f"{current['adapter']} {json.dumps(current['adapter_config'], sort_keys=True)}",
                             "why": "The code path that produced the recorded result is not the one that would run now."})
        if not current["weights"].get("state") == "missing" and m["weights"].get("identifier") \
                and current["weights"].get("identifier") \
                and current["weights"]["identifier"] != m["weights"]["identifier"]:
            blocking.append({"what": f"{where}: the checkpoint on disk changed",
                             "recorded": m["weights"]["identifier"][:16], "now": current["weights"]["identifier"][:16],
                             "why": "These are different learned parameters. Nothing will be substituted for them."})
        if current["weights"].get("state") == "missing":
            blocking.append({"what": f"{where}: the checkpoint is missing",
                             "recorded": m["weights"].get("local_path"), "now": "not on this server",
                             "why": "The administrator fetches it with scripts/fetch_weights.sh."})
        env = current.get("environment", "")
        if env and not os.path.exists(env_python(env)):
            blocking.append({"what": f"{where}: the environment is not installed",
                             "recorded": env, "now": "missing",
                             "why": "scripts/setup_envs.sh builds it."})
            continue
        installed = environment_packages(env)
        for pkg, version in sorted((rec["software"]["reported_by_the_run"] or {}).items()):
            now = installed.get(pkg.replace("_", "-").lower())
            if now and version and now != version:
                changed.append({"what": f"{where}: {pkg} was updated",
                                "recorded": version, "now": now,
                                "why": "The run can go ahead, but it is not running against the software the recorded "
                                       "result came from."})
    machine = man.get("machine", {}).get("hardware", {})
    now_hw = hardware()
    for key, label in (("platform", "the machine"), ("cpu_count", "the core count")):
        was, is_ = (machine.get(key) or {}).get("value"), now_hw[key]["value"]
        if was is not None and is_ is not None and was != is_:
            changed.append({"what": f"{label} is different", "recorded": str(was), "now": str(is_),
                            "why": "Different hardware can change timings, and for some solvers the last digits of a "
                                   "result."})
    return {"can_reproduce": not blocking, "exact_conditions": not blocking and not changed,
            "blocking": blocking, "changed": changed}


def compare_outputs(original: dict, repeat: dict) -> dict:
    """Did the second run produce the same thing? Answered by comparing, never by assuming."""
    def by_key(man):
        out = {}
        for rec in man.get("runs", []):
            key = rec.get("step") or rec["model"]["model_id"]
            out[key] = rec["outputs"]["sha256"]
        return out

    a, b = by_key(original), by_key(repeat)
    same = [k for k in a if k in b and a[k] is not None and a[k] == b[k]]
    differ = [{"which": k, "original_sha256": a[k], "repeat_sha256": b.get(k)}
              for k in a if k in b and a[k] != b.get(k)]
    missing = sorted(set(a) - set(b)) + sorted(set(b) - set(a))
    return {"compared": sorted(set(a) & set(b)), "identical": sorted(same), "differing": differ,
            "not_in_both": missing,
            "outputs_identical": bool(a) and not differ and not missing,
            "note": ("Every output field is byte-for-byte identical." if a and not differ and not missing else
                     "The outputs differ. This is a measurement, not a failure: a model that samples or trains will "
                     "differ between runs unless its seed and its arithmetic are fixed.")}


def _numbers(value, path="", into=None) -> dict:
    """Every number inside a result, by where it sits, so two results can be compared field by field."""
    into = {} if into is None else into
    if isinstance(value, bool):
        pass
    elif isinstance(value, (int, float)):
        into[path] = float(value)
    elif isinstance(value, dict):
        for k, v in value.items():
            _numbers(v, f"{path}.{k}" if path else str(k), into)
    elif isinstance(value, (list, tuple)):
        for i, v in enumerate(value):
            _numbers(v, f"{path}[{i}]", into)
    return into


def how_far_apart(original: dict | None, repeat: dict | None) -> dict:
    """How much two results that are not identical actually differ.

    Without this, a last-digit difference from threaded arithmetic and a genuinely different answer
    look the same. Neither is called reproducible here; the researcher is told which one it is.
    """
    a, b = _numbers(original or {}), _numbers(repeat or {})
    shared = sorted(set(a) & set(b))
    worst_abs, worst_rel, where = 0.0, 0.0, None
    for key in shared:
        d = abs(a[key] - b[key])
        scale = max(abs(a[key]), abs(b[key]), 1e-300)
        if d > worst_abs:
            worst_abs, where = d, key
        worst_rel = max(worst_rel, d / scale)
    out = {"numeric_fields_compared": len(shared), "largest_absolute_difference": worst_abs,
           "largest_relative_difference": worst_rel, "largest_difference_in": where,
           "fields_only_on_one_side": sorted(set(a) ^ set(b))}
    parts = f"one part in 10^{int(-math.log10(worst_rel))}" if worst_rel > 0 else None
    if worst_abs == 0 and not out["fields_only_on_one_side"]:
        out["reading"] = ("Every number is equal; the difference is somewhere else in the result, such as text or "
                          "ordering.")
    elif worst_rel < 1e-12:
        out["reading"] = (f"The numbers agree to about {parts}. That is floating-point arithmetic reordering itself "
                          "between runs, not a different answer, but it is still not bit-for-bit identical and is "
                          "not reported as such.")
    elif worst_rel < 1e-6:
        out["reading"] = (f"The numbers agree to about {parts}. Larger than arithmetic noise, and worth knowing "
                          "about: an iterative solver that stops on a tolerance will land here.")
    else:
        out["reading"] = (f"The results genuinely differ, by about {worst_rel * 100:.3g}% at the widest point. "
                          "Look at the model's own notes on sampling, seeds and convergence.")
    return out


def write(job_dir: str, job: dict) -> tuple[dict, list[dict]]:
    """Write both files for a finished job and return (manifest, file entries)."""
    man = manifest(job)
    os.makedirs(job_dir, exist_ok=True)
    out = []
    for name, text, description in (
        ("provenance.json", json.dumps(man, indent=1, default=str),
         "Everything recorded about this execution: model, adapter, checkpoint, input checksums, parameters, "
         "software versions, machine and timings. Machine-readable, versioned."),
        ("reproducibility.md", report(man),
         "The same record as a readable report, for keeping beside a paper or a notebook."),
    ):
        path = os.path.join(job_dir, name)
        with open(path, "w") as fh:
            fh.write(text)
        out.append({"name": name, "bytes": os.path.getsize(path), "description": description})
    return man, out
