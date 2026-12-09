"""Shared adapter interface used inside worker environments."""
from __future__ import annotations

import importlib.metadata as md
import time
from typing import Any


class AdapterError(Exception):
    """Raised for user-facing failures (bad input, unsupported elements, ...)."""

    def __init__(self, message: str, kind: str = "execution_error"):
        super().__init__(message)
        self.kind = kind


class InputError(AdapterError):
    def __init__(self, message: str):
        super().__init__(message, kind="invalid_input")


class Adapter:
    """Base class. Subclasses implement tasks as methods named ``task_<task_id with . -> _>``.

    Each task method receives (inputs: dict, params: dict) and returns a dict with
    keys ``outputs`` (task-specific, normalised units) and optionally ``warnings``.
    """

    #: distributions whose installed versions are reported with every result
    packages: tuple[str, ...] = ()

    def __init__(self, model_id: str, config: dict[str, Any]):
        self.model_id = model_id
        self.config = config or {}
        self._loaded = False

    # -- lifecycle -------------------------------------------------------------
    def load(self) -> None:  # override to load weights (cached for worker lifetime)
        self._loaded = True

    def ensure_loaded(self) -> float:
        if self._loaded:
            return 0.0
        t = time.time()
        self.load()
        self._loaded = True
        return time.time() - t

    # -- version tracking ------------------------------------------------------
    def versions(self) -> dict[str, str]:
        out = {}
        for p in self.packages:
            try:
                out[p] = md.version(p)
            except md.PackageNotFoundError:
                out[p] = "not-installed"
        out.update(self.weights_version())
        return out

    def weights_version(self) -> dict[str, str]:
        w = self.config.get("weights")
        return {"weights": str(w)} if w else {}

    # -- dispatch --------------------------------------------------------------
    def run(self, task: str, inputs: dict, params: dict) -> dict:
        fn = getattr(self, "task_" + task.replace(".", "_"), None)
        if fn is None:
            raise AdapterError(f"model '{self.model_id}' does not implement task '{task}'", "unsupported_task")
        return fn(inputs, params or {})
