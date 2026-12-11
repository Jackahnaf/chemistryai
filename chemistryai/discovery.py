"""Model discovery: understand a scientific objective, then rank the models that can serve it.

Two layers, in this order:

1. **Concept matching** (always, offline, deterministic). The query is matched against
   `registry/ontology.yaml`, which maps how researchers *phrase* problems onto the
   registry's task ids, with the role each task plays for that concept (direct / partial /
   supporting). The ontology never names a model: models are reached only through the
   tasks they declare, so the registry can change without touching this file.

2. **LLM interpretation** (optional, when an API key is configured). `chemistryai.llm`
   maps a query onto the *same* concept and task vocabulary. It can recognise phrasing the
   lexicon misses, but it can only choose from ids that exist, and it never selects a model
   or decides whether something is executable. The deterministic layer always runs, so
   discovery works with no key at all.

Then scoring: models that implement a matched task are ranked by how well their declared
capability fits the objective (role, input format, system type, domain, whether they run
here, verified audit, sourced benchmarks). Every recommendation carries the reasons that
produced it and what it cannot do. If no model can perform the task, that is stated,
together with the registry's gap note and the closest valid alternative.
"""
from __future__ import annotations

import os
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

import yaml

from .registry import Model, get_registry
from .tasks import TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ONTOLOGY_PATH = os.path.join(ROOT, "registry", "ontology.yaml")

ROLE_WEIGHT = {"direct": 1.0, "partial": 0.55, "supporting": 0.3}
ROLE_TEXT = {
    "direct": "computes this quantity directly",
    "partial": "gives part of the answer or an approximation",
    "supporting": "is a preparatory or complementary step",
}


# --------------------------------------------------------------------------- ontology
@dataclass(frozen=True)
class Concept:
    id: str
    label: str
    terms: tuple[str, ...]
    weak: tuple[str, ...]
    tasks: dict[str, str]
    systems: tuple[str, ...]
    note: str = ""
    gap: str = ""
    alternatives: str = ""
    ambiguous: str = ""

    def to_dict(self):
        return {"id": self.id, "label": self.label, "tasks": self.tasks, "note": self.note,
                "gap": self.gap, "alternatives": self.alternatives}


@dataclass(frozen=True)
class Ontology:
    concepts: tuple[Concept, ...]
    systems: dict[str, tuple[str, ...]]

    @property
    def by_id(self) -> dict[str, Concept]:
        return {c.id: c for c in self.concepts}


@lru_cache(maxsize=1)
def get_ontology(path: str = ONTOLOGY_PATH) -> Ontology:
    with open(path) as fh:
        raw = yaml.safe_load(fh)
    concepts = []
    for d in raw["concepts"]:
        concepts.append(Concept(
            id=d["id"], label=d["label"], terms=tuple(str(t).lower() for t in d.get("terms", [])),
            weak=tuple(str(t).lower() for t in d.get("weak", [])), tasks=dict(d.get("tasks") or {}),
            systems=tuple(d.get("systems", [])), note=d.get("note", ""), gap=d.get("gap", ""),
            alternatives=d.get("alternatives", ""), ambiguous=d.get("ambiguous", "")))
    systems = {k: tuple(str(x).lower() for x in v) for k, v in raw["systems"].items()}
    unknown = {t for c in concepts for t in c.tasks if t not in TASKS}
    if unknown:
        raise ValueError(f"ontology references unknown task ids: {sorted(unknown)}")
    return Ontology(tuple(concepts), systems)


# --------------------------------------------------------------------------- input detection
RXN_RE = re.compile(r"[A-Za-z0-9@+\-\[\]()=#$%/\\.]+>>[A-Za-z0-9@+\-\[\]()=#$%/\\.]+")
SMILES_CHARS = set("CNOSPFIBrclnosapHKLiNaMgZnSe0123456789()[]=#@+-/\\%.")
STOPWORDS = {"the", "and", "for", "with", "this", "that", "from", "what", "which", "how", "can",
             "predict", "calculate", "compute", "model", "models", "want", "need", "structure",
             "energy", "crystal", "molecule", "material", "data", "file", "smiles", "about", "using"}


def looks_like_smiles(token: str) -> bool:
    if len(token) < 3 or token.lower() in STOPWORDS or not set(token) <= SMILES_CHARS:
        return False
    if not any(c.isupper() for c in token):
        return False
    if any(c in token for c in "()[]=#") or re.fullmatch(r"[CNOScnos][CNOScnos0-9]{2,}", token):
        return True
    return False


def detect_inputs(text: str) -> dict:
    """Structures, SMILES or reactions typed straight into the query."""
    found: dict[str, Any] = {}
    low = text.lower()
    if "_cell_length_a" in low or "\ndata_" in low or low.lstrip().startswith("data_"):
        found["structure"] = text
        found["format"] = "cif"
        return found
    rxn = RXN_RE.search(text)
    if rxn:
        found["reaction_smiles"] = rxn.group(0)
        return found
    for tok in re.split(r"[\s,;\"']+", text.strip()):
        tok = tok.strip(".?!")
        if looks_like_smiles(tok):
            found["smiles"] = tok
            break
    return found


# --------------------------------------------------------------------------- intent
@dataclass
class Intent:
    text: str
    concepts: list[tuple[str, float]] = field(default_factory=list)   # (concept_id, weight 0-1)
    systems: list[str] = field(default_factory=list)
    detected_inputs: dict = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)
    source: str = "lexicon"                                            # lexicon | lexicon+llm | llm
    llm: dict = field(default_factory=dict)

    @property
    def tasks(self) -> list[tuple[str, float, str, str]]:
        """(task_id, weight, role, concept_id), best first, de-duplicated by task."""
        onto = get_ontology().by_id
        best: dict[str, tuple[float, str, str]] = {}
        for cid, cw in self.concepts:
            for task, role in onto[cid].tasks.items():
                w = cw * ROLE_WEIGHT.get(role, 0.3)
                if task not in best or w > best[task][0]:
                    best[task] = (w, role, cid)
        return sorted(((t, w, r, c) for t, (w, r, c) in best.items()), key=lambda x: -x[1])

    @property
    def primary_task(self) -> str | None:
        t = self.tasks
        return t[0][0] if t else None

    def to_dict(self):
        onto = get_ontology().by_id
        return {
            "source": self.source,
            "concepts": [{"id": c, "label": onto[c].label, "weight": round(w, 2),
                          "gap": onto[c].gap, "note": onto[c].note} for c, w in self.concepts],
            "tasks_detected": [{"id": t, "name": TASKS[t].name, "role": r, "concept": c, "weight": round(w, 2)}
                               for t, w, r, c in self.tasks],
            "systems": self.systems,
            "detected_inputs": {k: (v[:120] + "…" if isinstance(v, str) and len(v) > 120 else v)
                                for k, v in self.detected_inputs.items()},
            "evidence": self.evidence,
            "llm": self.llm,
        }


def _phrase_in(phrase: str, padded: str) -> bool:
    return f" {phrase} " in padded or padded.startswith(f"{phrase} ") or padded.endswith(f" {phrase}")


def parse_query(text: str, *, use_llm: bool = False) -> Intent:
    """Deterministic concept matching, optionally refined by the LLM layer."""
    onto = get_ontology()
    clean = re.sub(r"[^\w\s\-+()\[\]=#>/\\.,]", " ", text.lower())
    padded = f" {re.sub(r'[.,;:!?]', ' ', clean)} "
    intent = Intent(text=text)

    scores: dict[str, float] = {}
    for c in onto.concepts:
        hits = []
        for term in c.terms:
            if _phrase_in(term, padded):
                hits.append((term, 1.0 + 0.08 * term.count(" ")))
        for term in c.weak:
            if _phrase_in(term, padded):
                hits.append((term, 0.5))
        if hits:
            term, w = max(hits, key=lambda x: x[1])
            scores[c.id] = max(scores.get(c.id, 0.0), min(w, 1.2))
            intent.evidence.append(f"'{term}' → {c.label}")

    for sysname, kws in onto.systems.items():
        if any(_phrase_in(k, padded) for k in kws):
            intent.systems.append(sysname)

    intent.detected_inputs = detect_inputs(text)
    if intent.detected_inputs:
        kinds = ", ".join(intent.detected_inputs)
        intent.evidence.append(f"found input in the query: {kinds}")

    intent.concepts = sorted(((c, min(w, 1.0)) for c, w in scores.items()), key=lambda kv: -kv[1])

    if use_llm:
        from .llm import interpret_query
        res = interpret_query(text, lexicon_concepts=[c for c, _ in intent.concepts])
        intent.llm = res
        if res.get("ok"):
            merged = dict(intent.concepts)
            for item in res.get("concepts", []):
                cid, conf = item.get("id"), float(item.get("confidence", 0.6))
                if cid in onto.by_id:
                    if cid not in merged:
                        intent.evidence.append(f"language model read the request as: {onto.by_id[cid].label}")
                    merged[cid] = max(merged.get(cid, 0.0), min(conf, 1.0))
            for s in res.get("systems", []):
                if s in onto.systems and s not in intent.systems:
                    intent.systems.append(s)
            intent.concepts = sorted(merged.items(), key=lambda kv: -kv[1])
            intent.source = "lexicon+llm" if scores else "llm"
    return intent


# --------------------------------------------------------------------------- scoring
@dataclass
class Recommendation:
    model: Model
    task: str
    role: str
    concept: str
    score: float
    reasons: list[str]
    caveats: list[str]

    def to_dict(self):
        t, m = TASKS[self.task], self.model
        onto = get_ontology().by_id
        runnable = m.runnable and self.task in m.executable_tasks
        return {
            "model_id": m.id, "name": m.name, "version": m.version, "category": m.category,
            "status": m.status, "runnable_here": runnable, "is_tool": m.is_tool,
            "task": self.task, "task_name": t.name, "role": self.role, "role_description": ROLE_TEXT[self.role],
            "concept": self.concept, "concept_label": onto[self.concept].label,
            "score": round(self.score, 2), "why": self.reasons, "caveats": self.caveats,
            "accomplishes": ("This model can perform the requested calculation." if self.role == "direct"
                             else "This model contributes to the request but does not answer it on its own."),
            "inputs_required": m.inputs, "input_schema": t.input_schema, "outputs": m.outputs,
            "output_description": t.output_description,
            "scope": m.raw.get("scope", {}), "benchmarks": [b.__dict__ for b in m.benchmarks],
            "limitations": m.limitations, "license": m.license, "paper": m.paper, "code": m.code,
            "domain": m.domain, "audit": {"verdict": m.audit.get("verdict"), "checks_passed": m.audit.get("checks_passed"),
                                          "checks_total": m.audit.get("checks_total")},
            "all_executable_tasks": m.executable_tasks,
        }


def _system_fit(model: Model, systems: list[str]) -> tuple[float, str | None]:
    """Does the model handle the kind of system the query is about?"""
    scope = model.raw.get("scope") or {}
    kinds = scope.get("systems") or []
    if not kinds or not systems:
        return 0.0, None
    wants_periodic = any(s in ("crystal", "mof", "zeolite", "porous", "surface") for s in systems)
    wants_molecule = any(s in ("molecule", "drug", "protein") for s in systems)
    if wants_periodic and "crystal" not in kinds:
        return -4.0, f"Takes {' and '.join(kinds)} input only, but the request is about a periodic solid"
    if wants_molecule and "molecule" not in kinds and not wants_periodic:
        return -4.0, f"Takes {' and '.join(kinds)} input only, but the request is about a molecule"
    if wants_periodic and "crystal" in kinds:
        return 2.0, "Handles periodic structures"
    if wants_molecule and "molecule" in kinds:
        return 2.0, "Handles isolated molecules"
    return 0.0, None


def _input_fit(model: Model, intent: Intent) -> tuple[float, str | None]:
    if not intent.detected_inputs:
        return 0.0, None
    have = set(intent.detected_inputs)
    declared = " ".join(model.inputs).lower()
    if "reaction_smiles" in have and "reaction" in declared:
        return 2.0, "Accepts the reaction SMILES in your request"
    if "smiles" in have and "smiles" in declared:
        return 2.0, "Accepts the SMILES in your request"
    if "structure" in have and any(f in declared for f in ("cif", "poscar")):
        return 2.0, "Accepts the structure in your request"
    return 0.0, None


def _rank(intent: Intent, reg, *, limit: int, only_runnable: bool, include_tools: bool) -> list[Recommendation]:
    recs: dict[str, Recommendation] = {}
    for task_id, weight, role, concept in intent.tasks:
        task = TASKS[task_id]
        for m in reg.for_task(task_id):
            if m.category == "Utility" or (m.is_tool and not include_tools and role != "direct"):
                continue
            runnable = m.runnable and task_id in m.executable_tasks
            if only_runnable and not runnable:
                continue
            score = 10.0 * weight
            reasons = [f"Implements {task.name}, which {ROLE_TEXT[role]} for '{get_ontology().by_id[concept].label}'"]
            caveats: list[str] = []
            if runnable:
                score += 6
                reasons.append("Runs here with its own pretrained weights" if m.weights.get("pretrained")
                               else "Runs here (deterministic algorithm, no learned weights)")
            else:
                caveats.append(m.status_detail or "Not executable in this deployment")
            sfit, sreason = _system_fit(m, intent.systems)
            score += sfit
            if sreason and sfit > 0:
                reasons.append(sreason)
            elif sreason:
                caveats.append(sreason)
            ifit, ireason = _input_fit(m, intent)
            score += ifit
            if ireason:
                reasons.append(ireason)
            for d in intent.systems:
                if any(d in x.lower() or x.lower() in d for x in m.domain):
                    score += 1.5
                    reasons.append(f"Its documented domain covers {d}")
                    break
            if m.benchmarks:
                score += 1.0
                b = m.benchmarks[0]
                reasons.append(f"Sourced benchmark: {b.metric} = {b.value} on {b.dataset} ({b.evidence})")
            else:
                caveats.append("No sourced accuracy benchmark is recorded for this model")
            a = m.audit
            if a.get("verdict") and a.get("verdict") != "failing":
                score += 1.0
                reasons.append(f"Passed {a.get('checks_passed')}/{a.get('checks_total')} audit checks in this deployment")
            if m.limitations:
                caveats.append(m.limitations[0])
            if task.comparison_caveat:
                caveats.append(task.comparison_caveat)
            prev = recs.get(m.id)
            if prev is None or score > prev.score:
                recs[m.id] = Recommendation(m, task_id, role, concept, score, reasons, caveats)
    return sorted(recs.values(), key=lambda r: -r.score)[:limit]


def recommend(query: str, *, limit: int = 8, registry=None, only_runnable: bool = False,
              use_llm: bool | None = None, include_tools: bool = True) -> dict:
    """Interpret a scientific objective and rank the models that can serve it."""
    from .llm import llm_available

    reg = registry or get_registry()
    onto = get_ontology()
    if use_llm is None:
        use_llm = llm_available()
    intent = parse_query(query, use_llm=use_llm)

    if not intent.concepts:
        return {
            "query": query, "intent": intent.to_dict(), "recommendations": [], "gaps": [], "comparable_now": [],
            "message": ("No computational objective could be identified in that request. Say what you want to "
                        "predict, compute or simulate — for example 'the formation energy of a ternary oxide', "
                        "'CO2 uptake in a MOF at 1 bar', 'whether this compound is mutagenic' — or browse the "
                        "registry by task."),
            "task_options": [{"id": t.id, "name": t.name, "category": t.category} for t in TASKS.values()
                             if t.category != "Utility"],
        }

    recs = _rank(intent, reg, limit=limit, only_runnable=only_runnable, include_tools=include_tools)

    # What the registry cannot do for this request: a concept the ontology marks as a gap,
    # or one whose tasks have no executable model at all.
    gaps = []
    for cid, _ in intent.concepts:
        c = onto.by_id[cid]
        direct_here = [t for t, role in c.tasks.items() if role == "direct" and reg.executable_for_task(t)]
        if direct_here and not c.gap:
            continue
        partial_here = [t for t, role in c.tasks.items() if role != "direct" and reg.executable_for_task(t)]
        pending = {p["id"]: p for t in c.tasks for p in reg.pending_for_task(t)}
        if c.gap:
            reason = c.gap
        elif partial_here:
            reason = (f"No model here computes {c.label.lower()} directly. "
                      "These related calculations are available and each gives part of the picture: "
                      + ", ".join(TASKS[t].name for t in partial_here) + ".")
        elif c.tasks:
            reason = ("No model in this deployment performs "
                      + " or ".join(TASKS[t].name for t in c.tasks) + ".")
        else:
            reason = "No model in the registry covers this."
        gaps.append({
            "concept": cid, "label": c.label,
            "reason": reason,
            "alternatives": c.alternatives or c.note,
            "partial_coverage": [TASKS[t].name for t in partial_here],
            "known_models_not_available": [{"id": p["id"], "name": p["name"], "why": p.get("status_detail", "")}
                                           for p in pending.values()],
        })

    primary = intent.primary_task
    task = TASKS[primary] if primary else None
    direct = [r for r in recs if r.role == "direct" and r.model.runnable and r.task in r.model.executable_tasks]
    comparable = [r.model.id for r in direct if r.task == primary]

    ambiguous = next((onto.by_id[c].ambiguous for c, _ in intent.concepts if onto.by_id[c].ambiguous), "")
    message = None
    if not recs:
        message = "No model in the registry covers this request. The gaps below say why, and what can be done instead."
    elif not direct:
        message = ("No model here can perform the request end to end. The models below contribute part of it — "
                   "each card says which part — and the gaps explain what is missing.")
    return {
        "query": query,
        "intent": intent.to_dict(),
        "task": None if not task else {
            "id": task.id, "name": task.name, "category": task.category, "description": task.description,
            "input_schema": task.input_schema, "output_description": task.output_description,
            "comparison_caveat": task.comparison_caveat},
        "recommendations": [r.to_dict() for r in recs],
        "gaps": gaps,
        "comparable_now": comparable,
        "ambiguous": ambiguous,
        "message": message,
    }
