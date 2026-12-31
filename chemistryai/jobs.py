"""Run a model without holding the browser's connection open, and keep the result.

A researcher submits once, sees the job queued, running and finished with real timestamps, and
comes back to the same result and downloadable files later, including after a server restart.
Execution itself is the existing runner; this adds only what a website needs around it:

  - input checking and normalisation before anything is queued (inputs.py),
  - a bounded queue so a busy server says "busy" instead of piling up work,
  - a record on disk (var/jobs/<id>/) holding the run, its files and its timings,
  - researcher-facing wording for failures (guidance.py).

Status is only what is true: queued, running, succeeded or failed. There is no percentage because
the models do not report one, and showing an invented one would be exactly the kind of fabricated
progress this product refuses to show.
"""
from __future__ import annotations

import json
import os
import re
import shutil
import threading
import time
import uuid
from concurrent.futures import ThreadPoolExecutor

from . import dataflow
from . import inputs as inputs_mod
from . import provenance as prov
from . import workflows as wf_mod
from .comparison import compare
from .guidance import alternatives_for, explain_error
from .outputs import write_files
from .registry import get_registry
from .runner import DEFAULT_TIMEOUT, ExecutionError, get_runner
from .tasks import TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
JOB_ID = re.compile(r"[0-9a-f]{12}")
MAX_COMPARE = 6


class JobRejected(Exception):
    """The submission cannot become a job. `status` is the HTTP status, `detail` the JSON body."""

    def __init__(self, status: int, detail: dict):
        self.status, self.detail = status, detail
        super().__init__(detail.get("message", ""))


def _now() -> float:
    return time.time()


def _iso(t: float | None) -> str | None:
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(t)) if t else None


class JobManager:
    def __init__(self, root: str | None = None, max_running: int | None = None,
                 max_queued: int | None = None, ttl_days: float | None = None, runner=None):
        self.root = root or os.environ.get("CHEMISTRYAI_JOBS") or os.path.join(ROOT, "var", "jobs")
        self.max_running = max_running or int(os.environ.get("CHEMISTRYAI_MAX_JOBS", "4"))
        self.max_queued = max_queued if max_queued is not None else int(os.environ.get("CHEMISTRYAI_MAX_QUEUE", "32"))
        self.ttl_days = ttl_days if ttl_days is not None else float(os.environ.get("CHEMISTRYAI_JOB_TTL_DAYS", "14"))
        self._runner = runner
        self._lock = threading.Lock()
        self._jobs: dict[str, dict] = {}
        self._pool = ThreadPoolExecutor(max_workers=self.max_running, thread_name_prefix="job")
        os.makedirs(self.root, exist_ok=True)
        self._recover()

    @property
    def runner(self):
        return self._runner or get_runner()

    # ------------------------------------------------------------------ persistence
    def _dir(self, job_id: str) -> str:
        return os.path.join(self.root, job_id)

    def _persist(self, job: dict) -> None:
        d = self._dir(job["id"])
        os.makedirs(d, exist_ok=True)
        tmp = os.path.join(d, "job.json.tmp")
        with open(tmp, "w") as fh:
            json.dump(job, fh, default=str)
        os.replace(tmp, os.path.join(d, "job.json"))

    def _recover(self) -> None:
        """Forget old jobs, and be honest about ones a restart interrupted."""
        cutoff = _now() - self.ttl_days * 86400
        for name in os.listdir(self.root):
            path = os.path.join(self.root, name, "job.json")
            if not JOB_ID.fullmatch(name) or not os.path.exists(path):
                continue
            try:
                with open(path) as fh:
                    job = json.load(fh)
            except (OSError, ValueError):
                continue
            if (job.get("finished_at") or job.get("submitted_at") or 0) < cutoff:
                shutil.rmtree(os.path.join(self.root, name), ignore_errors=True)
                continue
            if job.get("status") in ("queued", "running"):
                for st in (job.get("steps") or {}).values():
                    if st.get("status") in ("queued", "running"):
                        st.update(status="failed", finished_at=_now(),
                                  error={"kind": "interrupted",
                                         "message": "The server restarted while this step was waiting or running."})
                job.update(status="failed", finished_at=_now(),
                           error={"kind": "interrupted", "message": "The server restarted while this job was waiting or running, "
                                  "so it did not finish. Nothing was lost on your side: submit it again.",
                                  "what_to_do": "Submit the job again."})
                self._persist(job)

    # ------------------------------------------------------------------ submit
    def submit(self, task: str, model_ids: list[str], inputs: dict | None, params: dict | None,
               reproduction: dict | None = None) -> dict:
        if task not in TASKS:
            raise JobRejected(400, {"message": f"Unknown task '{task}'."})
        if not 1 <= len(model_ids) <= MAX_COMPARE:
            raise JobRejected(400, {"message": f"Choose between 1 and {MAX_COMPARE} models."})
        if len(set(model_ids)) != len(model_ids):
            raise JobRejected(400, {"message": "A model was selected twice."})
        reg = get_registry()
        for mid in model_ids:
            try:
                model = reg.get(mid)
            except KeyError:
                parked = next((p for p in reg.pending if p["id"] == mid), None)
                if parked:
                    why = (parked.get("status_detail") or "").strip()
                    why = why[len("Not executable here."):].strip() if why.startswith("Not executable here.") else why
                    raise JobRejected(409, {
                        "message": f"{parked['name']} is a published model, but it cannot run on this server.",
                        "why": why, "kind": "not_executable", "alternatives": alternatives_for(task)}) from None
                raise JobRejected(404, {"message": f"Unknown model '{mid}'."}) from None
            try:
                self.runner.check(model, task)
            except ExecutionError as e:
                err = explain_error({"kind": e.kind, "message": str(e)}, model_id=mid, task=task)
                raise JobRejected(409, {"message": err["message"], "kind": e.kind, "what_to_do": err.get("what_to_do"),
                                        "alternatives": err.get("alternatives", []),
                                        "for_administrator": str(e)}) from None
        try:
            prepared_in, prepared_params, notes = inputs_mod.prepare(task, inputs, params)
        except inputs_mod.InputProblem as e:
            raise JobRejected(422, {"message": "Some inputs need attention before this can run.",
                                    "kind": "invalid_input", "fields": e.fields}) from None

        with self._lock:
            queued = sum(1 for j in self._jobs.values() if j["status"] == "queued")
            if queued >= self.max_queued:
                raise JobRejected(429, {"message": "The server is busy: the queue is full. Wait a few minutes and submit again.",
                                        "kind": "queue_full"})
            job = {"id": uuid.uuid4().hex[:12], "kind": "run" if len(model_ids) == 1 else "compare", "task": task,
                   "task_name": TASKS[task].name, "model_ids": model_ids, "status": "queued",
                   "submitted_at": _now(), "started_at": None, "finished_at": None, "notes": notes,
                   "inputs": prepared_in, "params": prepared_params, "result": None, "files": [], "error": None,
                   "reproduction": reproduction}
            self._jobs[job["id"]] = job
        self._persist(job)
        self._pool.submit(self._execute, job["id"])
        return self.view(job["id"])

    # ------------------------------------------------------------------ execute
    def _execute(self, job_id: str) -> None:
        job = self._jobs[job_id]
        job.update(status="running", started_at=_now())
        self._persist(job)
        if job["kind"] == "workflow":
            try:
                self._execute_workflow(job)
            except Exception as e:  # noqa: BLE001  -- a bug here must not leave a job 'running' forever
                job.update(status="failed", error=explain_error(
                    {"kind": "internal_error", "message": f"{type(e).__name__}: {e}"}))
            job["finished_at"] = _now()
            self._persist(job)
            return
        try:
            runs = []
            for mid in job["model_ids"]:
                res = self.runner.run(mid, job["task"], job["inputs"], job["params"], timeout=DEFAULT_TIMEOUT)
                d = res.to_dict()
                d["task_name"] = TASKS[job["task"]].name
                d["error"] = explain_error(d.get("error"), model_id=mid, task=job["task"], timeout_s=DEFAULT_TIMEOUT)
                runs.append((res, d))
            files: list[dict] = []
            if job["kind"] == "run":
                job["result"] = runs[0][1]
                files = write_files(self._dir(job_id), runs[0][1])
                ok = runs[0][1]["ok"]
                job["error"] = None if ok else runs[0][1]["error"]
            else:
                out = compare(job["task"], [r for r, _ in runs])
                out["runs"] = [d for _, d in runs]
                job["result"] = out
                ok = any(d["ok"] for _, d in runs)
                for _, d in runs:
                    files += write_files(self._dir(job_id), d, prefix=f"{d['model_id']}__")
                with open(os.path.join(self._dir(job_id), "comparison.json"), "w") as fh:
                    json.dump(out, fh, indent=1, default=str)
                files.append({"name": "comparison.json", "bytes": os.path.getsize(os.path.join(self._dir(job_id), "comparison.json")),
                              "description": "The side-by-side comparison, including which values are comparable and why."})
                job["error"] = None if ok else {"kind": "all_failed", "message": "None of the selected models produced a result."}
            job.update(status="succeeded" if ok else "failed", files=files)
        except Exception as e:  # noqa: BLE001  -- a bug here must not leave a job 'running' forever
            job.update(status="failed", error=explain_error(
                {"kind": "internal_error", "message": f"{type(e).__name__}: {e}"}, task=job["task"]))
        job["finished_at"] = _now()
        self._record_provenance(job)
        self._persist(job)

    # ------------------------------------------------------------------ workflows
    def submit_workflow(self, wf: "wf_mod.Workflow", overrides: dict | None = None,
                        reuse_from: str | None = None, benchmark: dict | None = None,
                        reproduction: dict | None = None) -> dict:
        """Queue a whole workflow as one job. Rejected before anything runs if it cannot be executed."""
        overrides = overrides or {}
        unknown = [sid for sid in overrides if wf.step(sid) is None]
        if unknown:
            raise JobRejected(400, {"message": f"The workflow has no step called {', '.join(unknown)}."})
        for sid, ov in overrides.items():
            step = wf.step(sid)
            step.inputs = {**step.inputs, **(ov.get("inputs") or {})}
            step.params = {**step.params, **(ov.get("params") or {})}

        report = wf_mod.validate(wf)
        if not report["ok"]:
            raise JobRejected(422, {"message": "This workflow cannot run as it stands.", "kind": "invalid_workflow",
                                    "validation": report})
        reg = get_registry()
        for step in wf.steps:
            try:
                self.runner.check(reg.get(step.model_id), step.task)
            except ExecutionError as e:
                err = explain_error({"kind": e.kind, "message": str(e)}, model_id=step.model_id, task=step.task)
                raise JobRejected(409, {"message": f"Step '{step.id}' cannot run: {err['message']}", "kind": e.kind,
                                        "step": step.id, "what_to_do": err.get("what_to_do"),
                                        "alternatives": err.get("alternatives", []),
                                        "for_administrator": str(e)}) from None
        # a step that takes nothing from an earlier step can have its form checked now, so a typo in
        # the first step is reported before the queue rather than after the first model has run
        for step in wf.steps:
            if step.sources:
                continue
            try:
                inputs_mod.prepare(step.task, step.inputs, step.params)
            except inputs_mod.InputProblem as e:
                raise JobRejected(422, {"message": f"Step '{step.id}' needs attention before this can run.",
                                        "kind": "invalid_input", "step": step.id, "fields": e.fields}) from None

        order = report["order"]
        with self._lock:
            queued = sum(1 for j in self._jobs.values() if j["status"] == "queued")
            if queued >= self.max_queued:
                raise JobRejected(429, {"message": "The server is busy: the queue is full. Wait a few minutes and "
                                                   "submit again.", "kind": "queue_full"})
            job = {"id": uuid.uuid4().hex[:12], "kind": "workflow", "task": "", "task_name": wf.name,
                   "model_ids": [s.model_id for s in wf.steps], "status": "queued",
                   "submitted_at": _now(), "started_at": None, "finished_at": None, "notes": [],
                   "inputs": {}, "params": {}, "result": None, "files": [], "error": None,
                   "workflow": wf.to_dict(), "order": order, "reused_from": reuse_from,
                   "benchmark": benchmark, "reproduction": reproduction,
                   "steps": {s.id: {"id": s.id, "task": s.task, "task_name": TASKS[s.task].name,
                                    "discipline": TASKS[s.task].discipline, "model_id": s.model_id,
                                    "status": "queued", "started_at": None, "finished_at": None,
                                    "run": None, "files": [], "error": None, "hand_overs": [],
                                    "note": s.note} for s in wf.steps}}
            self._jobs[job["id"]] = job
        if reuse_from:
            self._reuse(job, reuse_from, wf)
        self._persist(job)
        self._pool.submit(self._execute, job["id"])
        return self.view(job["id"])

    def rerun_workflow(self, job_id: str, overrides: dict | None = None) -> dict:
        """Run a workflow job again, keeping the results of the steps that already succeeded.

        A step is kept only when it is configured exactly as before and everything it reads was kept
        too. Anything else runs again, so a kept result is always one that this definition would
        have produced.
        """
        old = self._load(job_id)
        if old is None or old.get("kind") != "workflow":
            raise JobRejected(404, {"message": "No such workflow run."})
        if old["status"] in ("queued", "running"):
            raise JobRejected(409, {"message": "That run has not finished yet.", "kind": "still_running"})
        wf = wf_mod.parse(old["workflow"], source="inline", max_steps=wf_mod.MAX_STEPS * 8)
        return self.submit_workflow(wf, overrides, reuse_from=job_id, benchmark=old.get("benchmark"))

    def _reuse(self, job: dict, old_id: str, wf: "wf_mod.Workflow") -> None:
        old = self._load(old_id)
        if old is None or old.get("kind") != "workflow":
            return
        old_steps = {s["id"]: s for s in (old.get("workflow") or {}).get("steps", [])}
        old_state = old.get("steps") or {}
        kept: set[str] = set()
        for sid in [s for level in job["order"] for s in level]:
            step = wf.step(sid)
            st = old_state.get(sid) or {}
            unchanged = old_steps.get(sid) == step.to_dict()
            deps_kept = all(d in kept for d in step.depends_on)
            if st.get("status") != "succeeded" or not unchanged or not deps_kept:
                continue
            for f in st.get("files", []):
                src = os.path.join(self._dir(old_id), f["name"])
                dst = os.path.join(self._dir(job["id"]), f["name"])
                os.makedirs(os.path.dirname(dst), exist_ok=True)
                if os.path.exists(src):
                    shutil.copyfile(src, dst)
            job["steps"][sid].update({k: st.get(k) for k in ("run", "files", "hand_overs", "started_at", "finished_at")})
            job["steps"][sid].update(status="reused", reused_from=old_id)
            kept.add(sid)
        job["notes"] = ([f"{len(kept)} step{'s' if len(kept) != 1 else ''} were kept from the earlier run "
                         f"({', '.join(sorted(kept))}); the rest run again."] if kept else
                        ["Nothing could be kept from the earlier run, so every step runs again."])

    def _hand_over(self, job: dict, wf: "wf_mod.Workflow", step: "wf_mod.Step") -> tuple[dict, dict, list[dict]]:
        """Fill this step's inputs from the steps it reads, validating every value on the way."""
        inputs, params, hand_overs = dict(step.inputs), dict(step.params), []
        model = get_registry().get(step.model_id)
        for src in step.sources:
            up_def = wf.step(src.step)
            up = job["steps"][src.step]
            out = dataflow.port(up_def.task, src.port)
            dest = dataflow.sink(step.task, src.field, out.kind)
            value, fts = dataflow.extract(out, (up.get("run") or {}).get("outputs") or {}, src.options)
            conv = dataflow.hand_over(out, dest, value, fts, src.options, model_elements=model.elements)
            inputs.update(conv.inputs)
            hand_overs.append({"field": src.field, "from_step": src.step, "from_port": out.name,
                               "from_port_label": out.label, "kind": out.kind,
                               "kind_label": dataflow.KINDS[out.kind].label,
                               "units": dataflow.KINDS[out.kind].units,
                               "what_was_done": conv.note, "data": conv.facts,
                               "warnings": list(conv.warnings), "options": src.options})
        return inputs, params, hand_overs

    def _execute_workflow(self, job: dict) -> None:
        wf = wf_mod.parse(job["workflow"], source="inline", max_steps=64)
        files: list[dict] = [f for st in job["steps"].values() for f in st.get("files", [])]
        for level in job["order"]:
            ready, blocked = [], []
            for sid in level:
                step = wf.step(sid)
                if job["steps"][sid]["status"] == "reused":
                    continue
                bad = [d for d in step.depends_on if job["steps"][d]["status"] not in ("succeeded", "reused")]
                if bad:
                    blocked.append((sid, bad))
                else:
                    ready.append(sid)
            for sid, bad in blocked:
                job["steps"][sid].update(
                    status="skipped", finished_at=_now(),
                    error={"kind": "dependency_failed",
                           "message": f"This step reads from {', '.join(bad)}, which did not produce a result, "
                                      "so it was not run. Nothing was guessed in its place.",
                           "what_to_do": "Fix the step it depends on and run the workflow again: the steps that "
                                         "already succeeded are kept."})
            if ready:
                with ThreadPoolExecutor(max_workers=min(len(ready), self.max_running),
                                        thread_name_prefix="wfstep") as pool:
                    for sid, result in zip(ready, pool.map(lambda s: self._run_step(job, wf, s), ready)):
                        files += result
            self._persist(job)

        statuses = {sid: st["status"] for sid, st in job["steps"].items()}
        done = [s for s in statuses.values() if s in ("succeeded", "reused")]
        ok = len(done) == len(statuses)
        job["result"] = {
            "name": wf.name,
            "n_steps": len(statuses),
            "n_succeeded": len([s for s in statuses.values() if s == "succeeded"]),
            "n_reused": len([s for s in statuses.values() if s == "reused"]),
            "n_failed": len([s for s in statuses.values() if s == "failed"]),
            "n_skipped": len([s for s in statuses.values() if s == "skipped"]),
        }
        record = {"workflow": job["workflow"], "order": job["order"], "reused_from": job.get("reused_from"),
                  "benchmark": job.get("benchmark"),
                  "steps": [{"id": sid, "status": st["status"], "model_id": st["model_id"], "task": st["task"],
                             "model_version": (st.get("run") or {}).get("model_version"),
                             "environment": (st.get("run") or {}).get("environment"),
                             "software_versions": (st.get("run") or {}).get("versions"),
                             "inputs": (st.get("run") or {}).get("inputs"),
                             "params": (st.get("run") or {}).get("params"),
                             "hand_overs": st.get("hand_overs"),
                             "started_at": _iso(st.get("started_at")), "finished_at": _iso(st.get("finished_at"))}
                            for sid, st in job["steps"].items()]}
        path = os.path.join(self._dir(job["id"]), "workflow.json")
        os.makedirs(self._dir(job["id"]), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(record, fh, indent=1, default=str)
        files.append({"name": "workflow.json", "bytes": os.path.getsize(path),
                      "description": "The workflow as it ran: every step's model and version, the software versions, "
                                     "the inputs and settings, and what each hand-over did. Submit it again to "
                                     "reproduce this run."})
        job["files"] = files
        if job.get("benchmark"):
            job["result"]["benchmark"] = self._evaluate_benchmark(job)
        job["finished_at"] = job.get("finished_at") or _now()
        self._record_provenance(job)
        if not ok:
            failed = [sid for sid, s in statuses.items() if s == "failed"]
            job["error"] = {"kind": "workflow_incomplete",
                            "message": (f"{', '.join(failed)} did not produce a result."
                                        if failed else "The workflow did not finish."),
                            "what_to_do": "Open the step below to see why, fix it and run the workflow again."}
        job["status"] = "succeeded" if ok else "failed"

    def _evaluate_benchmark(self, job: dict) -> dict:
        """Measure what the steps produced. A failure here must not lose the runs themselves."""
        from . import benchmarks as bench_mod
        spec = job["benchmark"]
        try:
            bench = bench_mod.get(spec["benchmark_id"])
            report = bench_mod.evaluate(bench, job, spec["index"])
        except Exception as e:  # noqa: BLE001
            return {"ok": False, "message": f"The runs finished but the measurements could not be computed: "
                                            f"{type(e).__name__}: {e}"}
        path = os.path.join(self._dir(job["id"]), "benchmark.json")
        os.makedirs(self._dir(job["id"]), exist_ok=True)
        with open(path, "w") as fh:
            json.dump(report, fh, indent=1, default=str)
        job["files"] = (job.get("files") or []) + [
            {"name": "benchmark.json", "bytes": os.path.getsize(path),
             "description": "The comparison in full: every model and version, the shared inputs, each "
                            "prediction, the reference it was measured against and where that reference "
                            "comes from, every metric with its definition, and the runtimes."}]
        return {"ok": True, **report}

    def _run_step(self, job: dict, wf: "wf_mod.Workflow", sid: str) -> list[dict]:
        st = job["steps"][sid]
        step = wf.step(sid)
        st.update(status="running", started_at=_now())
        try:
            inputs, params, hand_overs = self._hand_over(job, wf, step)
            st["hand_overs"] = hand_overs
        except dataflow.DataProblem as e:
            st.update(status="failed", finished_at=_now(),
                      error={"kind": "incompatible_data",
                             "message": f"The result of the earlier step could not be handed to this one: {e}",
                             "what_to_do": "Change the connection, or put a step in between that produces what "
                                           "this one needs."})
            return []
        try:
            prepared_in, prepared_params, notes = inputs_mod.prepare(step.task, inputs, params)
        except inputs_mod.InputProblem as e:
            st.update(status="failed", finished_at=_now(),
                      error={"kind": "invalid_input",
                             "message": "The inputs this step received are not usable: "
                                        + "; ".join(f"{k} {v}" for k, v in e.fields.items()),
                             "fields": e.fields})
            return []
        res = self.runner.run(step.model_id, step.task, prepared_in, prepared_params, timeout=DEFAULT_TIMEOUT)
        d = res.to_dict()
        d["task_name"] = TASKS[step.task].name
        d["error"] = explain_error(d.get("error"), model_id=step.model_id, task=step.task, timeout_s=DEFAULT_TIMEOUT)
        st["run"] = d
        st["notes"] = notes
        written = write_files(self._dir(job["id"]), d, prefix=f"{sid}__") if d["ok"] else []
        st.update(status="succeeded" if d["ok"] else "failed", files=written, finished_at=_now(),
                  error=None if d["ok"] else d["error"])
        return written

    # ------------------------------------------------------------------ provenance
    def _record_provenance(self, job: dict) -> None:
        """Write the manifest and the readable report. A fault here must not lose the results."""
        try:
            rep = job.get("reproduction")
            if rep and rep.get("of"):
                original = self.provenance(rep["of"])
                if original:
                    rep.update(prov.compare_outputs(original, prov.manifest(job)))
                    if rep.get("differing"):
                        rep["how_far_apart"] = self._how_far_apart(rep["of"], job, rep["differing"])
            man, entries = prov.write(self._dir(job["id"]), job)
            names = {f["name"] for f in entries}
            job["files"] = [f for f in (job.get("files") or []) if f["name"] not in names] + entries
        except Exception as e:  # noqa: BLE001
            job.setdefault("notes", []).append(
                f"The provenance record could not be written: {type(e).__name__}: {e}. The results themselves "
                f"are unaffected.")

    def _how_far_apart(self, original_id: str, job: dict, differing: list[dict]) -> dict:
        """Measure the size of each difference, so last-digit noise is not read as a new result."""
        old = self._load(original_id) or {}

        def outputs_of(j, which):
            if j.get("kind") == "workflow":
                return ((j.get("steps") or {}).get(which) or {}).get("run", {}).get("outputs")
            if j.get("kind") == "compare":
                return next((r.get("outputs") for r in (j.get("result") or {}).get("runs", [])
                             if r.get("model_id") == which), None)
            return (j.get("result") or {}).get("outputs")

        return {d["which"]: prov.how_far_apart(outputs_of(old, d["which"]), outputs_of(job, d["which"]))
                for d in differing}

    def provenance(self, job_id: str) -> dict | None:
        """The manifest of a finished job, read from disk, or rebuilt if the file is gone."""
        path = os.path.join(self._dir(job_id), "provenance.json")
        try:
            with open(path) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            job = self._load(job_id)
            return prov.manifest(job) if job else None

    def reproducibility(self, job_id: str) -> dict | None:
        """What would stand in the way of running this job again, checked before anything starts."""
        man = self.provenance(job_id)
        if man is None:
            return None
        job = self._load(job_id)
        diff = prov.differences(man)
        diff["job_id"] = job_id
        diff["kind"] = man["job"]["kind"]
        diff["what_will_run"] = self._what_will_run(job) if job else []
        diff["message"] = (
            "Everything this run needs is here and unchanged, so it can be run again as recorded."
            if diff["exact_conditions"] else
            "This can be run again, but not under the conditions it was recorded with. The differences are listed "
            "and will be recorded with the new run." if diff["can_reproduce"] else
            "This cannot be run again on this server as it was recorded. Nothing will be substituted for what is "
            "missing or changed.")
        return diff

    @staticmethod
    def _what_will_run(job: dict) -> list[dict]:
        if job.get("kind") == "workflow":
            return [{"step": s["id"], "model_id": s["model_id"], "task": s["task"]}
                    for s in (job.get("workflow") or {}).get("steps", [])]
        return [{"model_id": mid, "task": job.get("task")} for mid in job.get("model_ids", [])]

    def reproduce(self, job_id: str, acknowledge_differences: bool = False) -> dict:
        """Run a recorded job again from its own record, as a new run linked to the original.

        Nothing is substituted. If the model, its version, its adapter or its checkpoint is not the
        one that was recorded, the attempt is refused with the differences rather than quietly run
        against something else. Conditions that changed but do not change what runs -- a package
        update, different hardware -- need the caller to acknowledge them first, and are carried
        into the new record.
        """
        job = self._load(job_id)
        if job is None:
            raise JobRejected(404, {"message": "No such run. Results are kept for a limited time."})
        if job.get("status") in ("queued", "running"):
            raise JobRejected(409, {"message": "That run has not finished yet.", "kind": "still_running"})
        state = self.reproducibility(job_id)
        if not state["can_reproduce"]:
            raise JobRejected(409, {"message": state["message"], "kind": "cannot_reproduce",
                                    "blocking": state["blocking"], "changed": state["changed"]})
        if state["changed"] and not acknowledge_differences:
            raise JobRejected(409, {"message": state["message"], "kind": "conditions_changed",
                                    "blocking": [], "changed": state["changed"],
                                    "what_to_do": "Submit again confirming the differences to run it anyway. They "
                                                  "will be recorded with the new run."})
        lineage = {"of": job_id, "differences": state["changed"],
                   "conditions": "as recorded" if state["exact_conditions"] else "changed, listed above"}
        if job.get("kind") == "workflow":
            wf = wf_mod.parse(job["workflow"], source="inline", max_steps=wf_mod.MAX_STEPS * 8)
            return self.submit_workflow(wf, benchmark=job.get("benchmark"), reproduction=lineage)
        return self.submit(job["task"], list(job["model_ids"]), dict(job.get("inputs") or {}),
                           dict(job.get("params") or {}), reproduction=lineage)

    # ------------------------------------------------------------------ read
    def _load(self, job_id: str) -> dict | None:
        if not JOB_ID.fullmatch(job_id):
            return None
        with self._lock:
            if job_id in self._jobs:
                return self._jobs[job_id]
        try:
            with open(os.path.join(self._dir(job_id), "job.json")) as fh:
                return json.load(fh)
        except (OSError, ValueError):
            return None

    def view(self, job_id: str) -> dict | None:
        job = self._load(job_id)
        if job is None:
            return None
        v = {k: job[k] for k in ("id", "kind", "task", "task_name", "model_ids", "status", "notes", "result", "files", "error")}
        if job["kind"] == "workflow":
            v["workflow"] = job.get("workflow")
            v["order"] = job.get("order")
            v["reused_from"] = job.get("reused_from")
            v["benchmark"] = job.get("benchmark")
            v["steps"] = [{**job["steps"][sid],
                           "started_at": _iso(job["steps"][sid].get("started_at")),
                           "finished_at": _iso(job["steps"][sid].get("finished_at"))}
                          for level in job.get("order", []) for sid in level if sid in job["steps"]]
        v["reproduction"] = job.get("reproduction")
        v["submitted_at"], v["started_at"], v["finished_at"] = (_iso(job.get(k)) for k in ("submitted_at", "started_at", "finished_at"))
        now = _now()
        if job["status"] == "queued":
            v["queue_position"] = 1 + sum(1 for j in list(self._jobs.values())
                                          if j["status"] == "queued" and j["submitted_at"] < job["submitted_at"])
            v["waiting_s"] = round(now - job["submitted_at"], 1)
        if job.get("started_at"):
            v["running_s"] = round((job.get("finished_at") or now) - job["started_at"], 2)
            v["waited_s"] = round(job["started_at"] - job["submitted_at"], 2)
        return v

    def file_path(self, job_id: str, name: str) -> str | None:
        from .outputs import safe_name
        job = self._load(job_id)
        if job is None or not safe_name(name) or name not in {f["name"] for f in job.get("files", [])}:
            return None
        return os.path.join(self._dir(job_id), name)

    def shutdown(self) -> None:
        self._pool.shutdown(wait=False, cancel_futures=True)


_manager: JobManager | None = None


def get_jobs() -> JobManager:
    global _manager
    if _manager is None:
        _manager = JobManager()
    return _manager
