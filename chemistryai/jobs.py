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

from . import inputs as inputs_mod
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
                job.update(status="failed", finished_at=_now(),
                           error={"kind": "interrupted", "message": "The server restarted while this job was waiting or running, "
                                  "so it did not finish. Nothing was lost on your side: submit it again.",
                                  "what_to_do": "Submit the job again."})
                self._persist(job)

    # ------------------------------------------------------------------ submit
    def submit(self, task: str, model_ids: list[str], inputs: dict | None, params: dict | None) -> dict:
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
                   "inputs": prepared_in, "params": prepared_params, "result": None, "files": [], "error": None}
            self._jobs[job["id"]] = job
        self._persist(job)
        self._pool.submit(self._execute, job["id"])
        return self.view(job["id"])

    # ------------------------------------------------------------------ execute
    def _execute(self, job_id: str) -> None:
        job = self._jobs[job_id]
        job.update(status="running", started_at=_now())
        self._persist(job)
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
        self._persist(job)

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
