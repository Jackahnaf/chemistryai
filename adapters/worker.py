"""Persistent worker process that runs inside ONE isolated environment.

Protocol: newline-delimited JSON on stdin -> newline-delimited JSON on a private
pipe (the original stdout). Library chatter on stdout/stderr is diverted to stderr
so it can never corrupt the protocol.

Request : {"id", "model_id", "adapter": "module:Class", "config", "task", "inputs", "params"}
Response: {"id", "ok", "outputs"|"error", "warnings", "versions", "timing"}
"""
from __future__ import annotations

import importlib
import json
import os
import sys
import time
import traceback
import warnings

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
os.environ.setdefault("CHEMISTRYAI_ROOT", ROOT)
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)

warnings.filterwarnings("ignore")
os.environ.setdefault("TQDM_DISABLE", "1")
os.environ.setdefault("OMP_NUM_THREADS", str(os.cpu_count() or 2))

# Protect the protocol channel.
_proto = os.fdopen(os.dup(1), "w", buffering=1)
os.dup2(2, 1)
sys.stdout = sys.stderr

from adapters.base import AdapterError  # noqa: E402

_cache: dict[str, object] = {}


def _get_adapter(req):
    key = req["model_id"]
    if key not in _cache:
        mod, cls = req["adapter"].split(":")
        klass = getattr(importlib.import_module(mod), cls)
        _cache[key] = klass(req["model_id"], req.get("config") or {})
    return _cache[key]


def handle(req):
    t0 = time.time()
    resp = {"id": req.get("id"), "ok": False, "warnings": []}
    try:
        ad = _get_adapter(req)
        load_s = ad.ensure_loaded()
        t1 = time.time()
        res = ad.run(req["task"], req.get("inputs") or {}, req.get("params") or {})
        resp.update(ok=True, outputs=res.get("outputs", {}), warnings=res.get("warnings", []))
        resp["versions"] = ad.versions()
        resp["timing"] = {"load_s": round(load_s, 3), "compute_s": round(time.time() - t1, 3)}
    except AdapterError as e:
        resp["error"] = {"kind": e.kind, "message": str(e)}
    except MemoryError:
        resp["error"] = {"kind": "resource_limit",
                         "message": "the model ran out of memory on this server for an input of this size"}
    except Exception as e:  # noqa: BLE001
        resp["error"] = {"kind": "internal_error", "message": f"{type(e).__name__}: {e}",
                         "traceback": traceback.format_exc()[-3000:]}
    resp.setdefault("timing", {})["total_s"] = round(time.time() - t0, 3)
    return resp


def main():
    _proto.write(json.dumps({"ready": True, "python": sys.version.split()[0], "env": os.path.basename(sys.prefix)}) + "\n")
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
        except json.JSONDecodeError as e:
            _proto.write(json.dumps({"ok": False, "error": {"kind": "protocol_error", "message": str(e)}}) + "\n")
            continue
        if req.get("cmd") == "ping":
            _proto.write(json.dumps({"id": req.get("id"), "ok": True, "pong": True}) + "\n")
            continue
        _proto.write(json.dumps(handle(req), default=float) + "\n")


if __name__ == "__main__":
    main()
