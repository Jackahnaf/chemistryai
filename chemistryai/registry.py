"""Model registry: load, validate and index model metadata from YAML."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import yaml

from .tasks import DISCIPLINES, TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
REGISTRY_DIR = os.path.join(ROOT, "registry", "models")
PENDING_DIR = os.path.join(ROOT, "registry", "pending")
AUDIT_PATH = os.path.join(ROOT, "registry", "verification", "audit.json")

#: integration status vocabulary, shown verbatim in the UI. Since the Phase 2 audit the
#: active registry holds only 'working' records; anything else lives in registry/pending/.
STATUSES = {
    "working": "Runs end to end inside ChemistryAI with the model's own pretrained weights (or, for physics codes and tools, its own algorithm), verified by scripts/audit_models.py.",
}
PENDING_STATUS = ("Not in the active registry and not executable here. These are real, published models kept on record so "
                  "that a search can tell you they exist. Each one says in its own words why this deployment cannot run it: "
                  "weights on a host the build environment cannot reach, weights under a licence that restricts their use, a "
                  "dependency that cannot be installed into an isolated environment, or hardware this deployment does not have.")

EVIDENCE = {
    "paper-reported": "Number taken from the cited publication; not re-verified by ChemistryAI.",
    "leaderboard": "Number taken from a public leaderboard at the stated access date.",
    "chemistryai-verified": "Measured by ChemistryAI in this environment; method and date recorded.",
    "unverified-claim": "Claimed by the project without a peer-reviewed source.",
}


class RegistryError(Exception):
    pass


@dataclass
class Benchmark:
    metric: str
    value: Any
    dataset: str
    evidence: str
    source: str
    note: str = ""
    accessed: str = ""


@dataclass
class Model:
    id: str
    name: str
    version: str
    category: str
    tasks: list[str]
    description: str
    status: str
    paper: dict
    code: dict
    license: dict
    inputs: list[str]
    outputs: list[str]
    domain: list[str]
    elements: str
    hardware: dict
    dependencies: dict
    weights: dict
    benchmarks: list[Benchmark] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    execution: dict = field(default_factory=dict)
    install: dict = field(default_factory=dict)
    keywords: list[str] = field(default_factory=list)
    metadata_sources: list[str] = field(default_factory=list)
    status_detail: str = ""
    comparison_group: dict = field(default_factory=dict)
    raw: dict = field(default_factory=dict, repr=False)
    audit: dict = field(default_factory=dict)

    @property
    def disciplines(self) -> list[str]:
        """Disciplines this model serves, derived from the tasks it declares.

        Derived rather than declared so that the 37 chemistry records needed no edit when
        physics and biology were added, and so a record can never claim a discipline whose
        tasks it does not implement. A record may still pin it explicitly with `discipline:`.
        """
        declared = self.raw.get("discipline")
        if declared:
            return [declared] if isinstance(declared, str) else list(declared)
        seen = []
        for t in self.tasks:
            d = TASKS[t].discipline if t in TASKS else None
            if d and d not in seen:
                seen.append(d)
        return seen or ["chemistry"]

    @property
    def discipline(self) -> str:
        """The model's primary discipline: the one most of its tasks belong to."""
        return self.disciplines[0]

    @property
    def runnable(self) -> bool:
        return self.status == "working" and bool(self.execution.get("adapter"))

    @property
    def executable_tasks(self) -> list[str]:
        return list(self.execution.get("tasks", [])) if self.runnable else []

    @property
    def is_tool(self) -> bool:
        return self.category in ("Structure tools", "Utility")

    def to_dict(self) -> dict:
        d = dict(self.raw)
        d["runnable"] = self.runnable
        d["status_description"] = STATUSES[self.status]
        d["audit"] = self.audit
        d["discipline"] = self.discipline
        d["disciplines"] = self.disciplines
        return d


REQUIRED = ["id", "name", "version", "category", "tasks", "description", "status", "paper", "code",
            "license", "inputs", "outputs", "domain", "hardware", "dependencies", "weights"]


def _validate(d: dict, path: str) -> None:
    missing = [k for k in REQUIRED if k not in d]
    if missing:
        raise RegistryError(f"{path}: missing required fields {missing}")
    if d["status"] not in STATUSES:
        raise RegistryError(f"{path}: unknown status {d['status']!r}; use one of {sorted(STATUSES)}")
    bad = [t for t in d["tasks"] if t not in TASKS]
    if bad:
        raise RegistryError(f"{path}: unknown task ids {bad}")
    for b in d.get("benchmarks", []):
        if b.get("evidence") not in EVIDENCE:
            raise RegistryError(f"{path}: benchmark evidence {b.get('evidence')!r} not in {sorted(EVIDENCE)}")
        if not b.get("source"):
            raise RegistryError(f"{path}: benchmark {b.get('metric')!r} has no source")
    if d["status"] == "working" and not d.get("execution", {}).get("adapter"):
        raise RegistryError(f"{path}: status 'working' requires execution.adapter")
    if "discipline" in d:
        decl = d["discipline"] if isinstance(d["discipline"], list) else [d["discipline"]]
        unknown = [x for x in decl if x not in DISCIPLINES]
        if unknown:
            raise RegistryError(f"{path}: unknown discipline(s) {unknown}; use one of {sorted(DISCIPLINES)}")
        served = {TASKS[t].discipline for t in d["tasks"] if t in TASKS}
        wrong = [x for x in decl if x not in served]
        if wrong:
            raise RegistryError(f"{path}: declares discipline {wrong} but none of its tasks belong to it (tasks cover {sorted(served)})")
    ex = d.get("execution") or {}
    if ex.get("adapter"):
        for t in ex.get("tasks", d["tasks"]):
            if t not in d["tasks"]:
                raise RegistryError(f"{path}: execution task {t!r} not declared in tasks")


def _load_audit() -> dict:
    try:
        import json
        with open(AUDIT_PATH) as fh:
            return {r["model_id"]: r for r in json.load(fh).get("models", [])}
    except (OSError, ValueError, KeyError):
        return {}


def load_pending(directory: str = PENDING_DIR) -> list[dict]:
    """Records kept out of the active registry (see registry/pending/). Never executable."""
    out = []
    if not os.path.isdir(directory):
        return out
    for fn in sorted(os.listdir(directory)):
        if fn.endswith((".yaml", ".yml")):
            with open(os.path.join(directory, fn)) as fh:
                out += [d for d in yaml.safe_load_all(fh) if d]
    return out


def load_models(directory: str = REGISTRY_DIR) -> dict[str, Model]:
    models: dict[str, Model] = {}
    audit = _load_audit()
    for fn in sorted(os.listdir(directory)):
        if not fn.endswith((".yaml", ".yml")):
            continue
        path = os.path.join(directory, fn)
        with open(path) as fh:
            docs = [d for d in yaml.safe_load_all(fh) if d]
        for d in docs:
            _validate(d, path)
            if d["id"] in models:
                raise RegistryError(f"{path}: duplicate model id {d['id']!r}")
            benchmarks = [Benchmark(**b) for b in d.get("benchmarks", [])]
            models[d["id"]] = Model(
                id=d["id"], name=d["name"], version=str(d["version"]), category=d["category"],
                tasks=d["tasks"], description=d["description"], status=d["status"],
                paper=d["paper"], code=d["code"], license=d["license"], inputs=d["inputs"],
                outputs=d["outputs"], domain=d["domain"], elements=d.get("elements", "unspecified"),
                hardware=d["hardware"], dependencies=d["dependencies"], weights=d["weights"],
                benchmarks=benchmarks, limitations=d.get("limitations", []),
                execution=d.get("execution", {}), install=d.get("install", {}),
                keywords=d.get("keywords", []), metadata_sources=d.get("metadata_sources", []),
                status_detail=d.get("status_detail", ""), comparison_group=d.get("comparison_group", {}),
                raw=d, audit=audit.get(d["id"], {}),
            )
    return models


class Registry:
    def __init__(self, directory: str = REGISTRY_DIR):
        self.directory = directory
        self.models = load_models(directory)
        self.pending = load_pending() if directory == REGISTRY_DIR else []

    def __len__(self):
        return len(self.models)

    def get(self, model_id: str) -> Model:
        if model_id not in self.models:
            raise KeyError(f"unknown model id {model_id!r}")
        return self.models[model_id]

    def all(self) -> list[Model]:
        return list(self.models.values())

    def for_task(self, task_id: str) -> list[Model]:
        return [m for m in self.models.values() if task_id in m.tasks]

    def executable_for_task(self, task_id: str) -> list[Model]:
        return [m for m in self.for_task(task_id) if m.runnable and task_id in m.execution.get("tasks", m.tasks)]

    def pending_for_task(self, task_id: str) -> list[dict]:
        return [p for p in self.pending if task_id in p.get("tasks", [])]

    def stats(self) -> dict:
        s = {"total": len(self.models)}
        for st in STATUSES:
            s[st] = sum(1 for m in self.models.values() if m.status == st)
        s["models"] = sum(1 for m in self.models.values() if not m.is_tool)
        s["tools"] = sum(1 for m in self.models.values() if m.is_tool)
        s["pending"] = len(self.pending)
        s["by_discipline"] = {
            d: {"models": len([m for m in self.models.values() if d in m.disciplines]),
                "runnable": len([m for m in self.models.values() if d in m.disciplines and m.runnable]),
                "tasks": len([t for t in TASKS.values() if t.discipline == d]),
                "pending": len([p for p in self.pending
                                if d in {TASKS[t].discipline for t in p.get("tasks", []) if t in TASKS}])}
            for d in DISCIPLINES}
        s["tasks_covered"] = len({t for m in self.models.values() for t in m.tasks})
        s["executable_tasks"] = len({t for m in self.models.values() if m.runnable for t in m.execution.get("tasks", m.tasks)})
        return s

    def for_discipline(self, discipline: str) -> list[Model]:
        return [m for m in self.models.values() if discipline in m.disciplines]

    def filter(self, *, task: str | None = None, category: str | None = None, status: str | None = None,
               discipline: str | None = None,
               input_type: str | None = None, output_type: str | None = None, domain: str | None = None,
               runnable: bool | None = None, license_type: str | None = None, text: str | None = None) -> list[Model]:
        out = self.all()
        if discipline:
            out = [m for m in out if discipline in m.disciplines]
        if task:
            out = [m for m in out if task in m.tasks]
        if category:
            out = [m for m in out if m.category == category]
        if status:
            out = [m for m in out if m.status == status]
        if input_type:
            out = [m for m in out if input_type.lower() in [i.lower() for i in m.inputs]]
        if output_type:
            out = [m for m in out if any(output_type.lower() in o.lower() for o in m.outputs)]
        if domain:
            out = [m for m in out if domain.lower() in [d.lower() for d in m.domain]]
        if runnable is not None:
            out = [m for m in out if m.runnable == runnable]
        if license_type:
            out = [m for m in out if license_type.lower() in (m.license.get("spdx", "") or "").lower()]
        if text:
            q = text.lower()
            out = [m for m in out if q in m.name.lower() or q in m.description.lower() or any(q in k.lower() for k in m.keywords)]
        return out


@lru_cache(maxsize=1)
def get_registry() -> Registry:
    return Registry()
