"""Workflows: several models run as one piece of work, with the hand-overs checked.

A workflow is a set of steps. Each step is one existing task on one existing model, configured
exactly as it would be on its own, except that some of its input fields are filled from an earlier
step's published output instead of being typed in. The dependency graph is read from those links,
so there is nothing else to declare: steps with no unfinished dependency run together, and a step
runs only once everything it reads has succeeded.

This module holds the definition, its validation and the order of execution. The hand-over rules
live in dataflow.py and execution lives in jobs.py, which already queues work, keeps results on
disk and serves downloads.
"""
from __future__ import annotations

import json
import os
import re
import uuid
from dataclasses import dataclass, field

import yaml

from . import dataflow
from .inputs import provide_one_of
from .registry import get_registry
from .tasks import TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BUILTIN_DIR = os.path.join(ROOT, "workflows")
STEP_ID = re.compile(r"[a-z][a-z0-9_]{0,30}")
WORKFLOW_ID = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.\-]{0,60}")
MAX_STEPS = 12


class WorkflowError(Exception):
    """The definition cannot be read at all (bad shape, bad identifiers)."""


@dataclass
class Source:
    """One input field filled from an earlier step."""
    field: str
    step: str
    port: str
    options: dict = field(default_factory=dict)   # e.g. {"rank": 2} or {"chain": "B"}

    def to_dict(self) -> dict:
        d = {"field": self.field, "step": self.step, "port": self.port}
        if self.options:
            d["options"] = self.options
        return d


@dataclass
class Step:
    id: str
    task: str
    model_id: str
    inputs: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    sources: list[Source] = field(default_factory=list)
    note: str = ""

    @property
    def depends_on(self) -> list[str]:
        seen = []
        for s in self.sources:
            if s.step not in seen:
                seen.append(s.step)
        return seen

    def to_dict(self) -> dict:
        d = {"id": self.id, "task": self.task, "model_id": self.model_id,
             "inputs": self.inputs, "params": self.params,
             "sources": [s.to_dict() for s in self.sources]}
        if self.note:
            d["note"] = self.note
        return d


@dataclass
class Workflow:
    id: str
    name: str
    description: str
    steps: list[Step]
    source: str = "saved"          # builtin | saved | inline
    created_at: str = ""

    @property
    def disciplines(self) -> list[str]:
        out = []
        for s in self.steps:
            d = TASKS[s.task].discipline if s.task in TASKS else None
            if d and d not in out:
                out.append(d)
        return out

    def step(self, step_id: str) -> Step | None:
        return next((s for s in self.steps if s.id == step_id), None)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "description": self.description,
                "source": self.source, "created_at": self.created_at,
                "disciplines": self.disciplines, "steps": [s.to_dict() for s in self.steps]}


def parse(doc: dict, *, source: str = "inline", max_steps: int = MAX_STEPS) -> Workflow:
    """Read a definition. Raises WorkflowError for anything that is not a definition at all."""
    if not isinstance(doc, dict):
        raise WorkflowError("A workflow must be an object with a 'name' and a list of 'steps'.")
    raw_steps = doc.get("steps")
    if not isinstance(raw_steps, list) or not raw_steps:
        raise WorkflowError("A workflow needs at least one step.")
    if len(raw_steps) > max_steps:
        raise WorkflowError(f"A workflow in this deployment holds at most {max_steps} steps.")
    wid = str(doc.get("id") or uuid.uuid4().hex[:12])
    if not WORKFLOW_ID.fullmatch(wid):
        raise WorkflowError(f"'{wid}' is not a usable workflow id: use letters, digits, '-', '.' and '_'.")
    steps: list[Step] = []
    seen: set[str] = set()
    for i, rs in enumerate(raw_steps, 1):
        if not isinstance(rs, dict):
            raise WorkflowError(f"Step {i} is not an object.")
        sid = str(rs.get("id") or f"step{i}")
        if not STEP_ID.fullmatch(sid):
            raise WorkflowError(f"Step id '{sid}' must start with a lower-case letter and hold only "
                                "lower-case letters, digits and underscores (it names the step's result files).")
        if sid in seen:
            raise WorkflowError(f"Step id '{sid}' is used twice.")
        seen.add(sid)
        sources = []
        raw_sources = rs.get("sources") or {}
        if isinstance(raw_sources, dict):
            raw_sources = [{"field": k, **(v if isinstance(v, dict) else {})} for k, v in raw_sources.items()]
        if not isinstance(raw_sources, list):
            raise WorkflowError(f"Step '{sid}': 'sources' must be a list or an object keyed by input field.")
        for rsrc in raw_sources:
            if not isinstance(rsrc, dict) or not rsrc.get("field") or not rsrc.get("step") or not rsrc.get("port"):
                raise WorkflowError(f"Step '{sid}': every source needs 'field', 'step' and 'port'.")
            sources.append(Source(str(rsrc["field"]), str(rsrc["step"]), str(rsrc["port"]),
                                  dict(rsrc.get("options") or {})))
        steps.append(Step(id=sid, task=str(rs.get("task") or ""), model_id=str(rs.get("model") or rs.get("model_id") or ""),
                          inputs=dict(rs.get("inputs") or {}), params=dict(rs.get("params") or {}),
                          sources=sources, note=str(rs.get("note") or "")))
    return Workflow(id=wid, name=str(doc.get("name") or wid), description=str(doc.get("description") or ""),
                    steps=steps, source=source, created_at=str(doc.get("created_at") or ""))


# --------------------------------------------------------------------------- validation


def _order(wf: Workflow) -> tuple[list[list[str]], list[str]]:
    """Dependency levels, and the steps caught in a cycle. Steps in one level may run together."""
    pending = {s.id: set(d for d in s.depends_on if wf.step(d)) for s in wf.steps}
    levels: list[list[str]] = []
    done: set[str] = set()
    while pending:
        ready = sorted(sid for sid, deps in pending.items() if not (deps - done))
        if not ready:
            return levels, sorted(pending)
        levels.append(ready)
        done |= set(ready)
        for sid in ready:
            pending.pop(sid)
    return levels, []


def validate(wf: Workflow) -> dict:
    """Every problem in the definition at once, each one said in words a researcher can act on."""
    reg = get_registry()
    problems: dict[str, list[str]] = {s.id: [] for s in wf.steps}
    links: dict[str, list[dict]] = {s.id: [] for s in wf.steps}
    general: list[str] = []

    for s in wf.steps:
        p = problems[s.id]
        if s.task not in TASKS:
            p.append(f"'{s.task}' is not a task in this deployment.")
            continue
        task = TASKS[s.task]
        try:
            model = reg.get(s.model_id)
        except KeyError:
            parked = next((x for x in reg.pending if x.get("id") == s.model_id), None)
            if parked:
                p.append(f"{parked['name']} is a published model that does not run on this server, so it cannot be "
                         "a step in a workflow. " + (parked.get("status_detail") or ""))
            else:
                p.append(f"'{s.model_id}' is not a model in this deployment.")
            continue
        if not model.runnable or s.task not in model.execution.get("tasks", []):
            p.append(f"{model.name} does not execute '{task.name}' here. "
                     f"Models that do: {', '.join(m.id for m in reg.executable_for_task(s.task)) or 'none'}.")
            continue

        schema = task.input_schema
        filled = set(s.inputs) | set(s.params)
        for src in s.sources:
            up = wf.step(src.step)
            if up is None:
                p.append(f"'{src.field}' reads from a step called '{src.step}', which this workflow does not have.")
                continue
            if up.id == s.id:
                p.append(f"'{src.field}' reads from this step itself.")
                continue
            if up.task not in TASKS:
                continue
            out = dataflow.port(up.task, src.port)
            if out is None:
                have = ", ".join(x.name for x in dataflow.ports_for(up.task)) or "nothing a later step can read"
                p.append(f"Step '{up.id}' publishes no output called '{src.port}'. It publishes: {have}.")
                continue
            if src.field not in schema:
                p.append(f"'{src.field}' is not an input of {task.name}. It accepts: {', '.join(schema)}.")
                continue
            if schema[src.field].get("param"):
                p.append(f"'{src.field}' is a setting of {task.name}, not an input it reads; a setting is chosen "
                         "by the researcher, not taken from another model.")
                continue
            dest = dataflow.sink(s.task, src.field, out.kind)
            if dest is None:
                p.append(f"'{src.field}' cannot be filled from another step.")
                continue
            c = dataflow.compatible(out, dest, model_elements=model.elements)
            if not c.ok:
                p.append(f"{out.label} from '{up.id}' cannot fill '{src.field}': {c.reason}"
                         + (f" {c.instead}" if c.instead else ""))
                continue
            links[s.id].append({"field": src.field, "from_step": up.id, "from_port": out.name,
                                "from_port_label": out.label, "kind": out.kind,
                                "kind_label": dataflow.KINDS[out.kind].label, **c.to_dict()})
            filled.add(src.field)
            if out.kind.startswith("structure") and "format" in schema:
                filled.add("format")

        unknown = [k for k in (set(s.inputs) | set(s.params)) if k not in schema]
        if unknown:
            p.append(f"{', '.join(sorted(unknown))} {'is' if len(unknown) == 1 else 'are'} not "
                     f"{'an input' if len(unknown) == 1 else 'inputs'} of {task.name}. "
                     f"It accepts: {', '.join(schema)}.")
        missing = [k for k, spec in schema.items() if spec.get("required") and k not in filled]
        if missing:
            p.append(f"{', '.join(missing)} {'is' if len(missing) == 1 else 'are'} required by {task.name} and "
                     "neither typed in nor taken from an earlier step.")
        one_of = provide_one_of(s.task)
        if one_of and not (set(one_of) & filled):
            p.append(f"{task.name} needs one of {', '.join(one_of)}, and none is typed in or taken from "
                     "an earlier step.")

    levels, cycle = _order(wf)
    if cycle:
        general.append("These steps depend on each other in a circle, so none of them can start: "
                       + ", ".join(cycle) + ".")
    ok = not general and all(not v for v in problems.values())
    return {
        "ok": ok,
        "workflow": wf.to_dict(),
        "general": general,
        "steps": [{"id": s.id, "task": s.task,
                   "task_name": TASKS[s.task].name if s.task in TASKS else s.task,
                   "discipline": TASKS[s.task].discipline if s.task in TASKS else "",
                   "model_id": s.model_id, "problems": problems[s.id], "links": links[s.id],
                   "depends_on": s.depends_on} for s in wf.steps],
        "order": levels,
        "parallel": [lvl for lvl in levels if len(lvl) > 1],
    }


def plan(wf: Workflow) -> list[list[str]]:
    levels, cycle = _order(wf)
    if cycle:
        raise WorkflowError("The workflow's steps depend on each other in a circle: " + ", ".join(cycle))
    return levels


# --------------------------------------------------------------------------- storage


class WorkflowStore:
    """Built-in workflows shipped with the deployment, plus the ones a researcher saves."""

    def __init__(self, root: str | None = None, builtin_dir: str = BUILTIN_DIR):
        self.root = root or os.environ.get("CHEMISTRYAI_WORKFLOWS") or os.path.join(ROOT, "var", "workflows")
        self.builtin_dir = builtin_dir
        os.makedirs(self.root, exist_ok=True)

    def builtins(self) -> list[Workflow]:
        out = []
        if not os.path.isdir(self.builtin_dir):
            return out
        for fn in sorted(os.listdir(self.builtin_dir)):
            if not fn.endswith((".yaml", ".yml")):
                continue
            with open(os.path.join(self.builtin_dir, fn)) as fh:
                for doc in yaml.safe_load_all(fh):
                    if doc:
                        out.append(parse(doc, source="builtin"))
        return out

    def saved(self) -> list[Workflow]:
        out = []
        for fn in sorted(os.listdir(self.root)):
            if not fn.endswith(".json"):
                continue
            try:
                with open(os.path.join(self.root, fn)) as fh:
                    out.append(parse(json.load(fh), source="saved"))
            except (OSError, ValueError, WorkflowError):
                continue
        return out

    def all(self) -> list[Workflow]:
        return self.builtins() + self.saved()

    def get(self, workflow_id: str) -> Workflow:
        for w in self.all():
            if w.id == workflow_id:
                return w
        raise KeyError(workflow_id)

    def save(self, wf: Workflow) -> Workflow:
        if any(b.id == wf.id for b in self.builtins()):
            raise WorkflowError(f"'{wf.id}' is the id of a built-in workflow; save yours under another name.")
        import time
        wf.source = "saved"
        wf.created_at = wf.created_at or time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime())
        with open(os.path.join(self.root, f"{wf.id}.json"), "w") as fh:
            json.dump(wf.to_dict(), fh, indent=1)
        return wf

    def delete(self, workflow_id: str) -> bool:
        path = os.path.join(self.root, f"{workflow_id}.json")
        if not WORKFLOW_ID.fullmatch(workflow_id) or not os.path.exists(path):
            return False
        os.remove(path)
        return True


_store: WorkflowStore | None = None


def get_store() -> WorkflowStore:
    global _store
    if _store is None:
        _store = WorkflowStore()
    return _store
