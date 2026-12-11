"""The LLM layer: reasoning and orchestration only, never execution.

What the model is allowed to do here:

* read a researcher's request and map it onto concept ids that exist in
  `registry/ontology.yaml` and task ids that exist in `chemistryai/tasks.py`;
* decide which parameters are still missing and what to ask for;
* write the prose that explains a plan or interprets a finished result.

What it is never allowed to do:

* choose a model from its own knowledge — models come from the registry, by task;
* decide whether something is executable — the registry and runner decide;
* produce a numerical result — every number in the UI comes from an adapter run;
* execute code.

Every structured answer is validated against the registry's own vocabulary before use:
unknown ids are dropped, and a dropped id is reported in `rejected`. If no API key is
configured, `llm_available()` is False and ChemistryAI runs fully on the deterministic
layer; nothing in the product requires this module to work.

Configuration (environment):
    ANTHROPIC_API_KEY        required to enable the layer
    CHEMISTRYAI_LLM_MODEL    model id (default claude-opus-5-5)
    CHEMISTRYAI_LLM_EFFORT   low | medium | high (default medium)
"""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from typing import Any

DEFAULT_MODEL = os.environ.get("CHEMISTRYAI_LLM_MODEL", "claude-opus-5-5")
DEFAULT_EFFORT = os.environ.get("CHEMISTRYAI_LLM_EFFORT", "medium")
MAX_TOKENS = 8000

_lock = threading.Lock()
_client = None


def llm_available() -> bool:
    """True when an API key is configured and the SDK is importable."""
    if not os.environ.get("ANTHROPIC_API_KEY"):
        return False
    try:
        import anthropic  # noqa: F401
    except ImportError:
        return False
    return True


def llm_status() -> dict:
    """Reported by /api/health and shown in the UI, so the dependency is explicit."""
    key = bool(os.environ.get("ANTHROPIC_API_KEY"))
    try:
        import anthropic
        sdk = anthropic.__version__
    except ImportError:
        sdk = None
    return {
        "available": llm_available(),
        "api_key_configured": key,
        "sdk_installed": sdk,
        "model": DEFAULT_MODEL,
        "effort": DEFAULT_EFFORT,
        "requires": "ANTHROPIC_API_KEY",
        "role": ("The language model interprets requests, asks for missing parameters and explains results. "
                 "It never selects a model outside the verified registry, never decides what is executable "
                 "and never produces a numerical result: every number comes from running a registered model."),
        "without_key": ("Discovery falls back to the offline scientific lexicon in registry/ontology.yaml, and the "
                        "agent asks for the task and parameters through its form instead of conversationally."),
    }


def get_client():
    global _client
    with _lock:
        if _client is None:
            import anthropic
            _client = anthropic.Anthropic()
        return _client


class LLMError(RuntimeError):
    pass


def _call(system: str, messages: list[dict], schema: dict | None = None, *, effort: str | None = None,
          max_tokens: int = MAX_TOKENS) -> Any:
    """One Messages API call. With a schema, the reply is JSON validated by the API."""
    if not llm_available():
        raise LLMError("No ANTHROPIC_API_KEY is configured, so the language-model layer is disabled.")
    kwargs: dict[str, Any] = {
        "model": DEFAULT_MODEL,
        "max_tokens": max_tokens,
        "system": system,
        "messages": messages,
        "output_config": {"effort": effort or DEFAULT_EFFORT},
    }
    if schema:
        kwargs["output_config"]["format"] = {"type": "json_schema", "schema": schema}
    try:
        resp = get_client().messages.create(**kwargs)
    except Exception as e:  # noqa: BLE001  (surface the real reason to the caller)
        raise LLMError(f"{type(e).__name__}: {e}") from e
    if resp.stop_reason == "refusal":
        raise LLMError("The language model declined this request.")
    text = "".join(b.text for b in resp.content if b.type == "text")
    if not schema:
        return text
    try:
        return json.loads(text)
    except json.JSONDecodeError as e:
        raise LLMError(f"model did not return valid JSON: {e}") from e


# ---------------------------------------------------------------- vocabulary (from the registry)
@lru_cache(maxsize=1)
def _vocabulary() -> dict:
    from .discovery import get_ontology
    from .registry import get_registry
    from .tasks import TASKS

    onto, reg = get_ontology(), get_registry()
    concepts = [{"id": c.id, "label": c.label, "example_phrasings": list(c.terms[:8]),
                 "tasks": c.tasks, "unavailable_here": bool(c.gap)} for c in onto.concepts]
    tasks = []
    for t in TASKS.values():
        if t.category == "Utility":
            continue
        ex = reg.executable_for_task(t.id)
        tasks.append({"id": t.id, "name": t.name, "description": t.description,
                      "inputs": {k: {kk: vv for kk, vv in v.items() if kk in ("type", "required", "description", "enum")}
                                 for k, v in t.input_schema.items()},
                      "output": t.output_description,
                      "executable_here": bool(ex), "n_models_here": len(ex)})
    return {"concepts": concepts, "tasks": tasks, "systems": sorted(onto.systems)}


def _validate_ids(items, allowed, kind, rejected):
    out = []
    for it in items or []:
        cid = it.get("id") if isinstance(it, dict) else it
        if cid in allowed:
            out.append(it)
        elif cid:
            rejected.append(f"{kind} '{cid}' is not in ChemistryAI's vocabulary and was ignored")
    return out


# ---------------------------------------------------------------- 1. intent understanding
INTENT_SYSTEM = """You map a researcher's computational chemistry or materials science request onto a fixed vocabulary.

You will be given ChemistryAI's complete vocabulary of scientific concepts and computational tasks. Your only job is to decide which of those concept ids the request is about, and what the request is about scientifically.

Rules you must follow:
- Use ONLY concept ids and system names from the vocabulary given to you. Never invent an id.
- Judge the underlying scientific objective, not the keywords. "Will this framework survive heating to 400 K" is thermal stability even though it never says "thermal stability".
- A request can touch several concepts. Include each one, with a confidence from 0 to 1.
- Include a concept even when the vocabulary marks it unavailable_here: ChemistryAI tells the user what is missing, and that needs the concept identified.
- Do not name or recommend any specific model, software package or method. You do not know which models exist, and choosing one is not your job.
- Do not state scientific facts or numbers. You are classifying a request, not answering it.
- If the request is not about computational chemistry or materials science at all, return an empty concepts list."""

INTENT_SCHEMA = {
    "type": "object",
    "properties": {
        "objective": {"type": "string", "description": "One sentence, in your own words, of what the researcher wants to find out scientifically."},
        "concepts": {
            "type": "array",
            "items": {"type": "object", "properties": {
                "id": {"type": "string"}, "confidence": {"type": "number"},
                "why": {"type": "string", "description": "Short reason this concept fits the request."}},
                "required": ["id", "confidence", "why"], "additionalProperties": False},
        },
        "systems": {"type": "array", "items": {"type": "string"},
                    "description": "Kinds of chemical system mentioned, from the vocabulary's system names."},
        "notes": {"type": "string", "description": "Anything ambiguous about the request, or an empty string."},
    },
    "required": ["objective", "concepts", "systems", "notes"],
    "additionalProperties": False,
}


def interpret_query(query: str, *, lexicon_concepts: list[str] | None = None) -> dict:
    """Map a free-text request onto registry concept ids. Returns {'ok': bool, ...}."""
    from .discovery import get_ontology

    vocab = _vocabulary()
    allowed = {c.id for c in get_ontology().concepts}
    prompt = (f"ChemistryAI vocabulary:\n{json.dumps({'concepts': vocab['concepts'], 'systems': vocab['systems']}, indent=1)}\n\n"
              f"The offline lexicon already matched these concept ids: {lexicon_concepts or []}\n\n"
              f"Researcher's request:\n<request>\n{query}\n</request>")
    try:
        data = _call(INTENT_SYSTEM, [{"role": "user", "content": prompt}], INTENT_SCHEMA, effort="low")
    except LLMError as e:
        return {"ok": False, "error": str(e)}
    rejected: list[str] = []
    concepts = _validate_ids(data.get("concepts"), allowed, "concept", rejected)
    systems = [s for s in data.get("systems", []) if s in vocab["systems"]]
    return {"ok": True, "objective": data.get("objective", ""), "concepts": concepts,
            "systems": systems, "notes": data.get("notes", ""), "rejected": rejected,
            "model": DEFAULT_MODEL}


# ---------------------------------------------------------------- 2. planning
PLAN_SYSTEM = """You are the planning step of ChemistryAI, a computational chemistry workspace.

You are given: the researcher's request, the conversation so far, what files they have uploaded, and the EXACT list of computational steps ChemistryAI can execute in this deployment (task ids with their input schemas and the models verified to run them). You turn the request into a plan over those steps.

Rules you must follow:
- Every step's `task` MUST be a task id from the list you were given, and every step's `model_id` MUST be one of that task's listed verified models. Never name a model that is not listed for that exact task. Never invent a task.
- Order steps so that each one's inputs exist: a step may take its structure from an earlier step's output by setting `structure_from_step`.
- Put only parameters that appear in the task's input schema into `params`.
- If a necessary parameter is missing and cannot be inferred from the conversation or the uploaded files, do NOT guess it. Add it to `missing` with a specific question. Never put a placeholder value in `params`.
- Do not ask for anything you can already infer. If the researcher uploaded one CIF and asks about "this structure", that is the structure.
- If part of the request cannot be done with the listed steps, say so in `unsupported`, specifically, and plan only the part that can. Never present an unsupported step as if it will run.
- Never promise a result. You are proposing calculations; ChemistryAI runs them and reports what actually comes back.
- Keep `summary` to two or three sentences a researcher would recognise as their own problem restated, and say plainly what the plan will and will not establish."""

PLAN_SCHEMA = {
    "type": "object",
    "properties": {
        "summary": {"type": "string"},
        "steps": {"type": "array", "items": {"type": "object", "properties": {
            "task": {"type": "string"},
            "model_id": {"type": "string"},
            "purpose": {"type": "string", "description": "What this step establishes, in one line."},
            "params": {"type": "object", "additionalProperties": True},
            "structure_from_step": {"type": ["integer", "null"],
                                    "description": "1-based index of an earlier step whose output structure is this step's input, or null."},
            "uses_upload": {"type": ["string", "null"], "description": "Name of the uploaded file this step uses, or null."},
        }, "required": ["task", "model_id", "purpose", "params", "structure_from_step", "uses_upload"],
            "additionalProperties": False}},
        "missing": {"type": "array", "items": {"type": "object", "properties": {
            "parameter": {"type": "string"}, "question": {"type": "string"},
            "applies_to_step": {"type": ["integer", "null"]},
            "options": {"type": "array", "items": {"type": "string"}},
        }, "required": ["parameter", "question", "applies_to_step", "options"], "additionalProperties": False}},
        "unsupported": {"type": "array", "items": {"type": "string"}},
        "clarification": {"type": ["string", "null"],
                          "description": "A single question to ask instead of running, when the request is too ambiguous to plan. Otherwise null."},
    },
    "required": ["summary", "steps", "missing", "unsupported", "clarification"],
    "additionalProperties": False,
}


def plan_workflow(request: str, *, catalogue: dict, history: list[dict], uploads: list[dict]) -> dict:
    """Propose an execution plan over verified, executable steps only.

    `catalogue` is built by chemistryai.agent from the registry: task id -> models that
    actually run that task here. Anything outside it is rejected after the call.
    """
    prompt = (f"Steps ChemistryAI can execute here:\n{json.dumps(catalogue, indent=1)}\n\n"
              f"Uploaded files:\n{json.dumps(uploads, indent=1)}\n\n"
              f"Conversation so far:\n{json.dumps(history[-12:], indent=1)}\n\n"
              f"Current request:\n<request>\n{request}\n</request>")
    try:
        data = _call(PLAN_SYSTEM, [{"role": "user", "content": prompt}], PLAN_SCHEMA)
    except LLMError as e:
        return {"ok": False, "error": str(e)}
    rejected: list[str] = []
    steps = []
    for s in data.get("steps", []):
        task, mid = s.get("task"), s.get("model_id")
        entry = catalogue.get(task)
        if not entry:
            rejected.append(f"step dropped: task '{task}' is not executable here")
            continue
        ids = [m["model_id"] for m in entry["models"]]
        if mid not in ids:
            if not ids:
                rejected.append(f"step dropped: no verified model runs '{task}' here")
                continue
            rejected.append(f"step '{task}': model '{mid}' is not verified for this task; using {ids[0]} instead")
            s["model_id"] = ids[0]
        allowed_params = set(entry.get("params", []))
        bad = [k for k in (s.get("params") or {}) if k not in allowed_params]
        for k in bad:
            s["params"].pop(k, None)
            rejected.append(f"step '{task}': parameter '{k}' is not in the task schema and was dropped")
        steps.append(s)
    return {"ok": True, "summary": data.get("summary", ""), "steps": steps,
            "missing": data.get("missing", []), "unsupported": data.get("unsupported", []),
            "clarification": data.get("clarification"), "rejected": rejected, "model": DEFAULT_MODEL}


# ---------------------------------------------------------------- 3. result interpretation
INTERPRET_SYSTEM = """You are the result-interpretation step of ChemistryAI, writing for a researcher.

You are given the completed (or failed) runs of registered computational models: the model, the task, the parameters used, the real outputs with units, the warnings the adapter attached, and the model's documented limitations. Explain what the results mean.

Rules you must follow, without exception:
- Use ONLY the numbers in the data given to you. Never state a number that is not there, never round away significance, and always carry the unit as given.
- Never invent an uncertainty. Report an error bar only where the data contains one, and say what kind it is if the data says.
- A model prediction is a prediction. Never call it measured, experimental or confirmed. Where you compare with a literature or experimental value you must say that the comparison is from your own knowledge of the literature, not from this calculation, and that it is approximate.
- Repeat the limitations and warnings that actually bear on the interpretation, in plain language. Do not soften them.
- If a run failed, say what failed and what the error means for the question. Do not substitute an estimate.
- Energies from different models are on different reference scales. Never compare absolute energies across models; differences within one model, and relaxed geometries, are comparable.
- If the results do not answer the researcher's question, say which part is unanswered and what would be needed.
- Be concise and quantitative. No marketing language, no restating the obvious."""


def interpret_results(question: str, runs: list[dict], *, history: list[dict] | None = None) -> dict:
    """Prose interpretation of real run outputs. Never produces numbers of its own."""
    prompt = (f"Researcher's question:\n<question>\n{question}\n</question>\n\n"
              f"Earlier conversation:\n{json.dumps((history or [])[-8:], indent=1)}\n\n"
              f"Completed runs and their real outputs:\n{json.dumps(runs, indent=1, default=str)}")
    try:
        text = _call(INTERPRET_SYSTEM, [{"role": "user", "content": prompt}], effort="medium")
    except LLMError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "text": text, "model": DEFAULT_MODEL}


# ---------------------------------------------------------------- 4. follow-up questions
FOLLOWUP_SYSTEM = """You answer a researcher's follow-up question about computations ChemistryAI has already run.

You are given the conversation, the runs with their real outputs, and the models' documented limitations. The same rules as result interpretation apply and are absolute: use only the numbers present in the data; never invent a number, an uncertainty or a result; never call a prediction a measurement; state plainly when the data does not answer the question.

You may explain mechanism, method and context from your own knowledge of computational chemistry, but you must mark it as general background rather than something this calculation showed. If answering the question properly needs another calculation, say which quantity would have to be computed."""


def answer_followup(question: str, *, runs: list[dict], history: list[dict]) -> dict:
    prompt = (f"Runs performed in this session and their real outputs:\n{json.dumps(runs, indent=1, default=str)}\n\n"
              f"Conversation:\n{json.dumps(history[-14:], indent=1)}\n\n"
              f"Follow-up question:\n<question>\n{question}\n</question>")
    try:
        text = _call(FOLLOWUP_SYSTEM, [{"role": "user", "content": prompt}])
    except LLMError as e:
        return {"ok": False, "error": str(e)}
    return {"ok": True, "text": text, "model": DEFAULT_MODEL}
