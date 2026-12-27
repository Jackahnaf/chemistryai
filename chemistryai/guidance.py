"""Words for a researcher: what went wrong, whose problem it is, and what to do next.

The runner and the adapters report precise, technical errors. Those stay on the record under
``error.technical`` for anyone who needs them. What a researcher sees first is the same fact in
plain language, split by who can fix it: their input, their choice of settings, or the server.
Installation commands are never the primary message; they are for the administrator.
"""
from __future__ import annotations

from .registry import get_registry
from .tasks import TASKS


def alternatives_for(task_id: str, exclude: str | None = None, limit: int = 4) -> list[dict]:
    """Models that execute this task here, offered when the chosen one cannot run."""
    return [{"id": m.id, "name": m.name} for m in get_registry().executable_for_task(task_id)
            if m.id != exclude][:limit]


def parked_alternatives(parked: dict, limit: int = 4) -> list[dict]:
    """For a catalogue-only model: executable models for any task it would have served."""
    seen, out = set(), []
    for t in parked.get("tasks", []):
        for m in get_registry().executable_for_task(t):
            if m.id not in seen:
                seen.add(m.id)
                out.append({"id": m.id, "name": m.name, "task": t, "task_name": TASKS[t].name if t in TASKS else t})
    return out[:limit]


def explain_error(error: dict | None, *, model_id: str | None = None, task: str | None = None,
                  timeout_s: float | None = None) -> dict | None:
    """Return the error with `message` rewritten for a researcher and the original kept as `technical`."""
    if not error:
        return error
    kind = error.get("kind", "error")
    technical = error.get("message", "")
    out = dict(error)
    out["technical"] = technical
    alts = alternatives_for(task, model_id) if task else []

    if kind == "invalid_input":
        out["what_to_do"] = "Correct the input shown above and run again. Nothing was computed."
    elif kind in ("env_missing", "not_executable", "weights_missing", "worker_start_failed"):
        out["message"] = ("This model cannot run on this server right now. That is a server setup issue, "
                          "not a problem with your data.")
        out["what_to_do"] = ("Try the alternative below, or ask the server administrator to finish setting this model up."
                             if alts else "Ask the server administrator to finish setting this model up.")
        out["for_administrator"] = technical
    elif kind == "unsupported_task":
        out["message"] = "This model does not perform the selected task."
        out["what_to_do"] = "Choose the task this model is listed for, or pick another model."
    elif kind == "timeout":
        mins = f"{int(timeout_s // 60)}-minute " if timeout_s and timeout_s >= 120 else ""
        out["message"] = f"The calculation ran past the server's {mins}time limit and was stopped."
        out["what_to_do"] = ("Make the problem smaller (fewer atoms, fewer steps or iterations, a coarser mesh) "
                             "and run again. If you need the full size, ask the administrator about the limit.")
    elif kind == "resource_limit":
        out["message"] = "The model needed more memory than this server allows for one run."
        out["what_to_do"] = "Try a smaller input (fewer atoms, a coarser mesh, a smaller image or table)."
    elif kind in ("worker_crashed", "internal_error", "protocol_error", "execution_error"):
        out["message"] = ("The model stopped unexpectedly while computing. This is usually a problem the "
                          "server has to fix rather than something wrong with your data.")
        out["what_to_do"] = ("Run it once more. If it fails again, send the run ID to the administrator; "
                             "the technical detail below is what they need.")
        out["for_administrator"] = technical
    if alts and kind in ("env_missing", "not_executable", "weights_missing", "worker_start_failed", "internal_error"):
        out["alternatives"] = alts
    return out
