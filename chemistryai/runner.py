"""Execution layer: persistent worker processes, one per isolated environment.

Each environment (envs/<name>) holds a model's own dependency set. A worker is
started lazily, kept warm so weights load once, and restarted if it dies. Calls
are serialised per worker and bounded by a timeout.
"""
from __future__ import annotations

import json
import os
import resource
import subprocess
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Protocol

from .provision import mark_warm, weights_state, worker_cache_env
from .registry import Model, get_registry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS = os.path.join(ROOT, "envs")
WORKER = os.path.join(ROOT, "adapters", "worker.py")
DEFAULT_TIMEOUT = float(os.environ.get("CHEMISTRYAI_TIMEOUT", "600"))
# Optional ceiling on each worker's address space, in GiB. Off by default because the right value
# depends on the host (PyTorch reserves a lot of virtual memory); an operator who shares one
# machine between researchers sets it so one run cannot take the machine down.
MAX_MEMORY_GB = float(os.environ.get("CHEMISTRYAI_MAX_MEMORY_GB", "0") or 0)


class ExecutionError(Exception):
    def __init__(self, message, kind="execution_error", detail=None):
        super().__init__(message)
        self.kind, self.detail = kind, detail


@dataclass
class RunResult:
    run_id: str
    model_id: str
    model_name: str
    model_version: str
    task: str
    ok: bool
    inputs: dict
    params: dict
    outputs: dict | None = None
    error: dict | None = None
    warnings: list = field(default_factory=list)
    versions: dict = field(default_factory=dict)
    timing: dict = field(default_factory=dict)
    started_at: str = ""
    environment: str = ""

    def to_dict(self):
        return self.__dict__.copy()


def env_python(env: str) -> str:
    return os.path.join(ENVS, env, "bin", "python")


def env_available(env: str) -> bool:
    return bool(env) and os.path.exists(env_python(env))


class Worker:
    """One persistent child process in one isolated environment."""

    def __init__(self, env: str):
        self.env = env
        self.lock = threading.Lock()
        self.proc: subprocess.Popen | None = None
        self.log_path = os.path.join(ROOT, "logs", f"worker-{env}.log")

    def _start(self):
        if not env_available(self.env):
            raise ExecutionError(f"environment '{self.env}' is not installed (expected {env_python(self.env)})", "env_missing")
        os.makedirs(os.path.dirname(self.log_path), exist_ok=True)
        err = open(self.log_path, "ab", buffering=0)
        self.proc = subprocess.Popen(
            [env_python(self.env), WORKER],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=err,
            text=True, bufsize=1, cwd=ROOT,
            env={**os.environ, **worker_cache_env(), "CHEMISTRYAI_ROOT": ROOT, "PYTHONPATH": ROOT, "TQDM_DISABLE": "1"},
        )
        if MAX_MEMORY_GB > 0:
            cap = int(MAX_MEMORY_GB * 1024 ** 3)
            resource.prlimit(self.proc.pid, resource.RLIMIT_AS, (cap, cap))
        hello = self.proc.stdout.readline()
        if not hello:
            raise ExecutionError(f"worker for environment '{self.env}' failed to start; see {self.log_path}", "worker_start_failed")
        json.loads(hello)

    def _ensure(self):
        if self.proc is None or self.proc.poll() is not None:
            self._start()

    def call(self, payload: dict, timeout: float = DEFAULT_TIMEOUT) -> dict:
        with self.lock:
            self._ensure()
            assert self.proc and self.proc.stdin and self.proc.stdout
            try:
                self.proc.stdin.write(json.dumps(payload) + "\n")
                self.proc.stdin.flush()
            except (BrokenPipeError, ValueError):
                self._start()
                self.proc.stdin.write(json.dumps(payload) + "\n")  # type: ignore[union-attr]
                self.proc.stdin.flush()                             # type: ignore[union-attr]

            result: dict[str, Any] = {}

            def read():
                line = self.proc.stdout.readline()  # type: ignore[union-attr]
                result["line"] = line

            t = threading.Thread(target=read, daemon=True)
            t.start()
            t.join(timeout)
            if t.is_alive():
                self.kill()
                raise ExecutionError(
                    f"model run exceeded the {int(timeout)} s limit for this deployment and was stopped; "
                    "try a smaller system or fewer steps", "timeout")
            line = result.get("line")
            if not line:
                self.kill()
                raise ExecutionError(f"worker for '{self.env}' exited unexpectedly; see {self.log_path}", "worker_crashed")
            return json.loads(line)

    def kill(self):
        if self.proc and self.proc.poll() is None:
            self.proc.kill()
            self.proc.wait(timeout=5)
        self.proc = None


class ComputeBackend(Protocol):
    """What the rest of the application needs from wherever models actually run.

    The API, the job manager, comparison and the chat agent only ever call these four methods, so
    a backend that submits to a university cluster's scheduler instead of a local worker can be
    added by implementing them and registering it in BACKENDS. Nothing above this line knows
    whether a run executed in a local virtualenv or on a remote node.
    """

    name: str

    def check(self, model: Model, task: str) -> None: ...
    def run(self, model_id: str, task: str, inputs: dict, params: dict | None = None,
            timeout: float = DEFAULT_TIMEOUT) -> RunResult: ...
    def available_envs(self) -> dict[str, bool]: ...
    def shutdown(self) -> None: ...


class Runner:
    """The local backend: one persistent worker process per isolated virtualenv on this machine."""

    name = "local"

    def __init__(self, registry=None):
        self.registry = registry or get_registry()
        self.workers: dict[str, Worker] = {}
        self._lock = threading.Lock()

    def worker(self, env: str) -> Worker:
        with self._lock:
            if env not in self.workers:
                self.workers[env] = Worker(env)
            return self.workers[env]

    def available_envs(self) -> dict[str, bool]:
        envs = {m.execution.get("env") for m in self.registry.all() if m.execution.get("env")}
        return {e: env_available(e) for e in sorted(envs)}

    def check(self, model: Model, task: str) -> None:
        if model.status != "working":
            raise ExecutionError(
                f"'{model.name}' is registered as {model.status}: {model.status_detail or 'not executable in this deployment'}",
                "not_executable")
        ex = model.execution
        if task not in ex.get("tasks", []):
            raise ExecutionError(f"'{model.name}' does not execute task '{task}' in this deployment", "unsupported_task")
        if not env_available(ex.get("env", "")):
            raise ExecutionError(f"environment '{ex.get('env')}' for '{model.name}' is not installed; run scripts/setup_envs.sh", "env_missing")
        state, detail = weights_state(model)
        if state == "missing":
            raise ExecutionError(f"weights for '{model.name}' are missing: {detail}", "weights_missing")

    def run(self, model_id: str, task: str, inputs: dict, params: dict | None = None,
            timeout: float = DEFAULT_TIMEOUT) -> RunResult:
        model = self.registry.get(model_id)
        run_id = uuid.uuid4().hex[:12]
        started = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        base = dict(run_id=run_id, model_id=model.id, model_name=model.name, model_version=model.version,
                    task=task, inputs=inputs, params=params or {}, started_at=started,
                    environment=model.execution.get("env", ""))
        try:
            self.check(model, task)
        except ExecutionError as e:
            return RunResult(ok=False, error={"kind": e.kind, "message": str(e)}, **base)

        payload = {"id": run_id, "model_id": model.id, "adapter": model.execution["adapter"],
                   "config": model.execution.get("config", {}), "task": task,
                   "inputs": inputs, "params": params or {}}
        try:
            resp = self.worker(model.execution["env"]).call(payload, timeout=timeout)
        except ExecutionError as e:
            return RunResult(ok=False, error={"kind": e.kind, "message": str(e)}, **base)
        except Exception as e:  # noqa: BLE001
            return RunResult(ok=False, error={"kind": "internal_error", "message": f"{type(e).__name__}: {e}"}, **base)

        if resp.get("ok"):
            mark_warm(model.id)
        return RunResult(ok=bool(resp.get("ok")), outputs=resp.get("outputs"), error=resp.get("error"),
                         warnings=resp.get("warnings", []), versions=resp.get("versions", {}),
                         timing=resp.get("timing", {}), **base)

    def shutdown(self):
        for w in self.workers.values():
            w.kill()


BACKENDS: dict[str, type] = {"local": Runner}

_runner: ComputeBackend | None = None


def get_runner() -> ComputeBackend:
    """The active compute backend (CHEMISTRYAI_BACKEND, default 'local')."""
    global _runner
    if _runner is None:
        name = os.environ.get("CHEMISTRYAI_BACKEND", "local")
        if name not in BACKENDS:
            raise RuntimeError(f"unknown compute backend '{name}'. Implemented: {', '.join(BACKENDS)}. "
                               "See 'Compute backends' in docs/ARCHITECTURE.md for the contract a new one must meet.")
        _runner = BACKENDS[name]()
    return _runner
