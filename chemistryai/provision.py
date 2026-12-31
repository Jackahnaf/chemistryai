"""Is a model ready to run for a researcher, and what would an administrator do if it is not?

A researcher never installs anything: environments are built by ``scripts/setup_envs.sh``, weights
are fetched by ``scripts/fetch_weights.sh`` or by the model's own library the first time it runs,
and both live on the server. This module answers, per model, which of those are in place, so the
website can say "ready" or "not set up on this server" truthfully and the runner can refuse early
with a reason instead of failing inside an adapter.

Weight states:
  included   shipped inside the model's Python package, or the model has no learned parameters
  stored     a file or directory the registry names (``weights.local_path``) exists on the server
  cached     the model's library fetches weights on first use and a run has already completed here
  first_use  same, but no run has completed here yet; the first run on this server downloads them
  missing    the registry names a local path and nothing is there
"""
from __future__ import annotations

import json
import os
import threading
import time

from .registry import Model, get_registry

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ENVS = os.path.join(ROOT, "envs")
REPORT = os.path.join(ROOT, "registry", "verification", "report.json")


def cache_dir() -> str:
    """One server-controlled place for weights that model libraries download for themselves.

    Mount it as a volume and weights survive a redeploy. Workers are pointed at it (runner.py) unless
    the operator already set a library's own variable.
    """
    d = os.environ.get("CHEMISTRYAI_CACHE") or os.path.join(ROOT, "var", "cache")
    os.makedirs(d, exist_ok=True)
    return d


def worker_cache_env() -> dict[str, str]:
    c = cache_dir()
    wanted = {"XDG_CACHE_HOME": c, "TORCH_HOME": os.path.join(c, "torch"), "HF_HOME": os.path.join(c, "huggingface"),
              "MPLCONFIGDIR": os.path.join(c, "matplotlib"), "NUMBA_CACHE_DIR": os.path.join(c, "numba")}
    return {k: v for k, v in wanted.items() if k not in os.environ}


# --------------------------------------------------------------------------- warm marker
_WARM_LOCK = threading.Lock()


def _warm_path() -> str:
    return os.path.join(cache_dir(), "warm.json")


def _warm() -> dict:
    try:
        with open(_warm_path()) as fh:
            return json.load(fh)
    except (OSError, ValueError):
        return {}


def mark_warm(model_id: str) -> None:
    """Record that this model has completed a run here, so its first-use downloads are in the cache."""
    with _WARM_LOCK:
        w = _warm()
        if model_id not in w:
            w[model_id] = time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
            tmp = _warm_path() + ".tmp"
            with open(tmp, "w") as fh:
                json.dump(w, fh, indent=1)
            os.replace(tmp, _warm_path())


# --------------------------------------------------------------------------- state
def env_installed(model: Model) -> bool:
    env = model.execution.get("env", "")
    return bool(env) and os.path.exists(os.path.join(ENVS, env, "bin", "python"))


def weights_state(model: Model) -> tuple[str, str]:
    w = model.weights or {}
    local = w.get("local_path")
    if local:
        path = os.path.join(ROOT, local)
        if (os.path.isdir(path) and os.listdir(path)) or (os.path.isfile(path) and os.path.getsize(path) > 0):
            return "stored", f"on this server in {local}"
        return "missing", f"expected in {local}; the administrator fetches it with scripts/fetch_weights.sh"
    if not w.get("pretrained") or w.get("bundled_with_package"):
        return "included", ("no learned parameters" if not w.get("pretrained") else "ships inside the model package")
    if model.id in _warm():
        return "cached", "downloaded by an earlier run and kept on this server"
    return "first_use", "downloaded once by the first run on this server, then kept"


def reference_runtimes() -> dict[tuple[str, str], dict]:
    """Seconds each model-task took in the last integration check, with where it was measured."""
    try:
        with open(REPORT) as fh:
            rep = json.load(fh)
    except (OSError, ValueError):
        return {}
    machine = rep.get("machine") or {}
    where = f"{machine.get('cpu_count', '?')} CPU cores, no GPU" if machine else "the reference machine"
    out = {}
    for r in rep.get("results", []):
        if r.get("ok") and r.get("task"):
            out[(r["model_id"], r["task"])] = {"seconds": r.get("wall_s"), "measured_on": where}
    return out


def readiness(model: Model) -> dict:
    env_ok = env_installed(model)
    state, detail = weights_state(model)
    ready = model.status == "working" and env_ok and state != "missing"
    admin = None
    if model.status == "working" and not env_ok:
        admin = f"build the '{model.execution.get('env')}' environment (scripts/setup_envs.sh)"
    elif state == "missing":
        admin = "fetch the model weights (scripts/fetch_weights.sh)"
    return {"ready": ready, "environment_installed": env_ok, "weights": state, "weights_detail": detail,
            "admin_action": admin}


def report() -> dict:
    reg = get_registry()
    rows = {m.id: readiness(m) for m in reg.all()}
    return {"ready": sum(r["ready"] for r in rows.values()), "total": len(rows), "models": rows,
            "cache_dir": os.path.relpath(cache_dir(), ROOT)}
