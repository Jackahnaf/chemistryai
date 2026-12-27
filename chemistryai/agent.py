"""The controlled agent loop.

    request
      → intent (lexicon, plus the LLM when a key is configured)
      → retrieval  (verified registry, by task — never by the model's own knowledge)
      → planning   (steps restricted to tasks that actually execute here)
      → clarification (missing required parameters, asked rather than guessed)
      → execution  (the existing adapters and runner, real weights)
      → interpretation (prose over real outputs only)

The invariants this module enforces, whatever the language model returns:

* a step may only name a task that this deployment can execute, and a model the registry
  verified for that exact task (`_catalogue`);
* a parameter not in the task's input schema is dropped; a *required* parameter that is
  missing becomes a question, never a default;
* nothing is fabricated: a result exists only if `Runner.run` returned it, and a failed
  run is reported as a failure.

The agent holds no model names of its own. Everything comes from `Registry`, so adding or
removing a model changes behaviour without a code change here.
"""
from __future__ import annotations

import json
import os
import re
import threading
import time
import uuid
from dataclasses import dataclass, field
from typing import Any

from . import llm as llm_mod
from .discovery import detect_inputs, get_ontology, recommend
from .registry import get_registry
from .runner import get_runner
from .tasks import TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SESSION_DIR = os.environ.get("CHEMISTRYAI_SESSIONS", os.path.join(ROOT, "var", "sessions"))
MAX_UPLOAD_BYTES = 8 * 1024 * 1024

#: tasks whose cost warrants an explicit go-ahead before they run
EXPENSIVE_TASKS = {"materials.adsorption", "atomistic.md"}


# --------------------------------------------------------------------------- session store
@dataclass
class Upload:
    name: str
    text: str
    format: str
    summary: dict = field(default_factory=dict)

    def to_dict(self, with_text=False):
        d = {"name": self.name, "format": self.format, "summary": self.summary, "bytes": len(self.text)}
        if with_text:
            d["text"] = self.text
        return d

    def inputs(self) -> dict:
        if self.format == "smiles":
            return {"smiles": self.text.strip()}
        if self.format == "reaction_smiles":
            return {"reaction_smiles": self.text.strip()}
        return {"structure": self.text, "format": self.format}


@dataclass
class Session:
    id: str
    created: float = field(default_factory=time.time)
    updated: float = field(default_factory=time.time)
    title: str = "New session"
    messages: list[dict] = field(default_factory=list)      # {role, text, ...} shown in the thread
    uploads: dict[str, Upload] = field(default_factory=dict)
    runs: list[dict] = field(default_factory=list)          # full RunResult dicts, newest last
    pending_plan: dict | None = None
    lock: threading.Lock = field(default_factory=threading.Lock, repr=False)

    # ---- serialisation (structures are kept; run outputs are kept whole) ----
    def to_dict(self, *, full=True):
        d = {"id": self.id, "created": self.created, "updated": self.updated, "title": self.title,
             "n_messages": len(self.messages), "n_runs": len([r for r in self.runs if r.get("ok")])}
        if full:
            d.update(messages=self.messages, uploads=[u.to_dict() for u in self.uploads.values()],
                     runs=self.runs, pending_plan=self.pending_plan)
        return d

    def persist(self):
        os.makedirs(SESSION_DIR, exist_ok=True)
        payload = {"id": self.id, "created": self.created, "updated": self.updated, "title": self.title,
                   "messages": self.messages, "runs": self.runs, "pending_plan": self.pending_plan,
                   "uploads": [u.to_dict(with_text=True) for u in self.uploads.values()]}
        tmp = os.path.join(SESSION_DIR, f".{self.id}.tmp")
        with open(tmp, "w") as fh:
            json.dump(payload, fh, default=str)
        os.replace(tmp, os.path.join(SESSION_DIR, f"{self.id}.json"))

    @classmethod
    def load(cls, path: str) -> "Session":
        with open(path) as fh:
            d = json.load(fh)
        s = cls(id=d["id"], created=d.get("created", 0), updated=d.get("updated", 0),
                title=d.get("title", "Session"), messages=d.get("messages", []), runs=d.get("runs", []),
                pending_plan=d.get("pending_plan"))
        for u in d.get("uploads", []):
            s.uploads[u["name"]] = Upload(u["name"], u.get("text", ""), u["format"], u.get("summary", {}))
        return s


class SessionStore:
    def __init__(self):
        self._mem: dict[str, Session] = {}
        self._lock = threading.Lock()

    def create(self) -> Session:
        s = Session(id=uuid.uuid4().hex[:12])
        with self._lock:
            self._mem[s.id] = s
        s.persist()
        return s

    def get(self, sid: str) -> Session:
        with self._lock:
            if sid in self._mem:
                return self._mem[sid]
        path = os.path.join(SESSION_DIR, f"{sid}.json")
        if os.path.exists(path):
            s = Session.load(path)
            with self._lock:
                self._mem[sid] = s
            return s
        raise KeyError(f"unknown session '{sid}'")

    def list(self, limit: int = 50) -> list[dict]:
        out: dict[str, dict] = {}
        if os.path.isdir(SESSION_DIR):
            for fn in os.listdir(SESSION_DIR):
                if not fn.endswith(".json"):
                    continue
                try:
                    with open(os.path.join(SESSION_DIR, fn)) as fh:
                        d = json.load(fh)
                except (OSError, ValueError):
                    continue
                out[d["id"]] = {"id": d["id"], "title": d.get("title", "Session"), "updated": d.get("updated", 0),
                                "created": d.get("created", 0), "n_messages": len(d.get("messages", [])),
                                "n_runs": len([r for r in d.get("runs", []) if r.get("ok")])}
        with self._lock:
            for s in self._mem.values():
                out[s.id] = s.to_dict(full=False)
        return sorted(out.values(), key=lambda x: -x["updated"])[:limit]

    def delete(self, sid: str) -> None:
        with self._lock:
            self._mem.pop(sid, None)
        path = os.path.join(SESSION_DIR, f"{sid}.json")
        if os.path.exists(path):
            os.remove(path)


_store: SessionStore | None = None


def get_store() -> SessionStore:
    global _store
    if _store is None:
        _store = SessionStore()
    return _store


# --------------------------------------------------------------------------- input handling
def sniff_upload_format(name: str, text: str) -> str:
    low_name, head = name.lower(), text.lstrip()
    low = head.lower()
    if low_name.endswith(".cif") or "_cell_length_a" in low or low.startswith("data_"):
        return "cif"
    if low_name.endswith((".xyz", ".extxyz")):
        return "xyz"
    if (low_name.endswith((".pdb", ".ent")) or low.startswith(("atom", "hetatm", "header", "cryst1"))
            or re.search(r"^(ATOM  |HETATM)", head, re.M)):   # REMARK/TITLE/MODEL-first files are PDB too
        return "pdb"
    if low_name.endswith((".vasp", ".poscar")) or "poscar" in low_name or low_name == "contcar":
        return "poscar"
    if low_name.endswith((".smi", ".smiles")):
        return "smiles"
    first = head.splitlines()[0].strip() if head.splitlines() else ""
    if first.isdigit():
        return "xyz"
    if ">>" in first and len(head.splitlines()) == 1:
        return "reaction_smiles"
    if len(head.splitlines()) == 1 and len(first) < 300:
        return "smiles"
    return "poscar"


def add_upload(session: Session, name: str, text: str) -> Upload:
    if len(text.encode("utf-8", "ignore")) > MAX_UPLOAD_BYTES:
        raise ValueError(f"'{name}' is larger than the {MAX_UPLOAD_BYTES // (1024 * 1024)} MB upload limit.")
    fmt = sniff_upload_format(name, text)
    up = Upload(name=name, text=text, format=fmt)
    if fmt in ("cif", "xyz", "poscar", "pdb"):
        res = get_runner().run("chemistryai-structure-tools", "structure.inspect", up.inputs())
        if res.ok:
            o = res.outputs
            up.summary = {"ok": True, "formula": o.get("formula"), "n_atoms": o.get("n_atoms"),
                          "periodic": o.get("periodic"), "structure_kind": o.get("structure_kind"),
                          "elements": o.get("elements"), "cell_lengths_angles": o.get("cell_lengths_angles"),
                          "density": o.get("density"), "organic_linkers": o.get("organic_linkers"),
                          "warnings": res.warnings, "xyz": (o.get("structure") or {}).get("xyz"),
                          "cif": (o.get("structure") or {}).get("cif")}
        else:
            up.summary = {"ok": False, "error": res.error}
    elif fmt in ("smiles", "reaction_smiles"):
        if fmt == "smiles":
            res = get_runner().run("util-depict", "util.depict", {"smiles": text.strip()})
            up.summary = ({"ok": True, "canonical_smiles": res.outputs["canonical_smiles"],
                           "depiction_svg": res.outputs["depiction_svg"]} if res.ok
                          else {"ok": False, "error": res.error})
        else:
            up.summary = {"ok": True, "reaction_smiles": text.strip()}
    session.uploads[name] = up
    session.updated = time.time()
    return up


def _resolve_inputs(session: Session, message: str, step: dict) -> tuple[dict, str | None, list[str]]:
    """Where does this step's structure/molecule come from? Uploads and context, never invention."""
    notes: list[str] = []
    schema = TASKS[step["task"]].input_schema
    named = step.get("uses_upload")
    if named and named in session.uploads and _upload_fits(session.uploads[named], schema):
        return session.uploads[named].inputs(), named, notes
    # Something typed into the message is only used when the task actually accepts that kind
    # of input, so a gas name like "CO2" is never mistaken for the structure to compute on.
    typed = detect_inputs(message)
    if typed.get("structure") and "structure" in schema:
        return {"structure": typed["structure"], "format": typed.get("format", "cif")}, None, ["using the structure you pasted"]
    if typed.get("reaction_smiles") and "reaction_smiles" in schema:
        return {"reaction_smiles": typed["reaction_smiles"]}, None, [f"using the reaction SMILES you gave: {typed['reaction_smiles']}"]
    if typed.get("smiles") and "smiles" in schema and not session.uploads:
        return {"smiles": typed["smiles"]}, None, [f"using the SMILES you gave: {typed['smiles']}"]
    structural = [u for u in session.uploads.values() if u.format in ("cif", "poscar", "xyz", "pdb")]
    molecular = [u for u in session.uploads.values() if u.format in ("smiles", "reaction_smiles")]
    wants_structure = "structure" in schema
    wants_smiles = "smiles" in schema or "reaction_smiles" in schema
    pool = [u for u in (structural if wants_structure else molecular if wants_smiles else []) if _upload_fits(u, schema)]
    if not pool and typed.get("smiles") and "smiles" in schema:
        return {"smiles": typed["smiles"]}, None, [f"using the SMILES you gave: {typed['smiles']}"]
    if len(pool) == 1:
        notes.append(f"using the file you uploaded, {pool[0].name}")
        return pool[0].inputs(), pool[0].name, notes
    if len(pool) > 1:
        last = pool[-1]
        notes.append(f"{len(pool)} files are uploaded; using the most recent, {last.name}")
        return last.inputs(), last.name, notes
    return {}, None, notes


# --------------------------------------------------------------------------- catalogue (registry only)
def _upload_fits(up: Upload, schema: dict) -> bool:
    if up.format in ("cif", "poscar", "xyz", "pdb"):
        return "structure" in schema
    if up.format == "smiles":
        return "smiles" in schema
    if up.format == "reaction_smiles":
        return "reaction_smiles" in schema
    return False


def _inputs_available(session: Session, message: str, task_id: str) -> bool:
    """Can this task's input be satisfied from the uploads or the message as it stands?"""
    schema = TASKS[task_id].input_schema
    if any(_upload_fits(u, schema) for u in session.uploads.values()):
        return True
    typed = detect_inputs(message)
    return bool((typed.get("structure") and "structure" in schema)
                or (typed.get("smiles") and "smiles" in schema)
                or (typed.get("reaction_smiles") and "reaction_smiles" in schema))


def _catalogue(task_ids: list[str] | None = None) -> dict:
    """Executable steps: task id -> verified models, the task's schema, and its parameters.

    This is the agent's entire notion of what exists. The LLM sees exactly this and is
    held to it; anything outside it is rejected in `chemistryai.llm.plan_workflow`.
    """
    reg = get_registry()
    out = {}
    for tid, task in TASKS.items():
        if task.category == "Utility":
            continue
        if task_ids and tid not in task_ids:
            continue
        models = reg.executable_for_task(tid)
        if not models:
            continue
        out[tid] = {
            "task_name": task.name,
            "description": task.description,
            "required_inputs": [k for k, v in task.input_schema.items() if v.get("required") and not v.get("param")],
            "params": [k for k, v in task.input_schema.items() if v.get("param")],
            "required_params": [k for k, v in task.input_schema.items() if v.get("param") and v.get("required")],
            "param_schema": {k: v for k, v in task.input_schema.items() if v.get("param")},
            "output": task.output_description,
            "models": [{"model_id": m.id, "name": m.name,
                        "systems": (m.raw.get("scope") or {}).get("systems", []),
                        "elements": (m.raw.get("scope") or {}).get("elements", "all"),
                        "max_atoms": (m.raw.get("scope") or {}).get("max_atoms"),
                        "description": m.description.strip().replace("\n", " ")[:220],
                        "limitations": m.limitations[:2]} for m in models],
        }
    return out


def _pick_model(task_id: str, session: Session, step_inputs: dict) -> tuple[str | None, list[str]]:
    """Deterministic model choice for a task: registry order, filtered by what the input is."""
    reg = get_registry()
    models = reg.executable_for_task(task_id)
    if not models:
        return None, []
    periodic = None
    if step_inputs.get("structure"):
        fmt = (step_inputs.get("format") or "").lower()
        if fmt in ("cif", "poscar"):
            periodic = True
        elif fmt in ("xyz", "pdb"):
            periodic = False
    elif step_inputs.get("smiles"):
        periodic = False
    reasons = []
    ok = []
    for m in models:
        kinds = (m.raw.get("scope") or {}).get("systems") or []
        if periodic is True and kinds and "crystal" not in kinds:
            continue
        if periodic is False and kinds and "molecule" not in kinds:
            continue
        ok.append(m)
    if not ok:
        return models[0].id, reasons
    if len(ok) > 1:
        reasons.append(f"{len(ok)} verified models run this task; using {ok[0].name}. "
                       f"Others: {', '.join(m.name for m in ok[1:4])}.")
    return ok[0].id, reasons


# --------------------------------------------------------------------------- deterministic planning
NUM = r"(-?\d+(?:\.\d+)?)"
GAS_WORDS = {"co2": "CO2", "carbon dioxide": "CO2", "ch4": "CH4", "methane": "CH4", "n2": "N2", "nitrogen": "N2",
             "h2": "H2", "hydrogen": "H2", "o2": "O2", "oxygen": "O2", "co": "CO", "h2s": "H2S",
             "argon": "Ar", "ar": "Ar", "krypton": "Kr", "xenon": "Xe", "ethane": "ethane", "propane": "propane"}


def extract_params(text: str, task_id: str) -> dict:
    """Pull parameters a task declares out of plain language, deterministically."""
    low = f" {text.lower()} "
    schema = TASKS[task_id].input_schema
    out: dict[str, Any] = {}
    if "gas" in schema:
        for word, gas in sorted(GAS_WORDS.items(), key=lambda kv: -len(kv[0])):
            if re.search(rf"[\s(]{re.escape(word)}[\s),.]", low):
                out["gas"] = gas
                break
    if "temperature_K" in schema:
        m = re.search(NUM + r"\s*(?:k\b|kelvin)", low) or re.search(r"at\s+" + NUM + r"\s*(?:°\s*)?c\b", low)
        if m:
            v = float(m.group(1))
            out["temperature_K"] = v if "k" in m.group(0)[-6:] else v + 273.15
        elif "room temperature" in low or "ambient" in low:
            out["temperature_K"] = 298.0
    if "pressure_bar" in schema:
        m = re.search(NUM + r"\s*bar", low)
        if m:
            out["pressure_bar"] = float(m.group(1))
        elif re.search(NUM + r"\s*(?:kpa)", low):
            out["pressure_bar"] = float(re.search(NUM + r"\s*kpa", low).group(1)) / 100
        elif "atmospheric" in low or re.search(r"\b1\s*atm\b", low):
            out["pressure_bar"] = 1.013
    if "n_remove" in schema:
        m = re.search(r"(?:remove|removing|delete|with|without)\s+(?:(\d+)|(one|two|three|four|a|an|the))\s+(?:\w+\s+){0,2}linker", low)
        if m:
            words = {"one": 1, "two": 2, "three": 3, "four": 4, "a": 1, "an": 1, "the": 1}
            out["n_remove"] = int(m.group(1)) if m.group(1) else words[m.group(2)]
    if "property" in schema:
        for name, key in (("band gap", "band_gap"), ("bandgap", "band_gap"), ("bulk modulus", "bulk_modulus"),
                          ("shear modulus", "shear_modulus"), ("poisson", "poisson_ratio"), ("fermi", "fermi_energy")):
            if name in low:
                out["property"] = key
                break
    if "relax_cell" in schema and ("cell" in low or "lattice" in low or "volume" in low):
        out["relax_cell"] = True
    return out


def plan_deterministic(session: Session, message: str, disc: dict) -> dict:
    """Fallback plan with no language model: the best direct executable task, one step.

    Used when no API key is configured, and whenever the LLM layer fails.
    """
    cat = _catalogue()
    candidates = [t for t in disc["intent"]["tasks_detected"] if t["id"] in cat]
    # Prefer a task whose input this session can actually supply, then a direct one.
    candidates.sort(key=lambda t: (not _inputs_available(session, message, t["id"]),
                                   0 if t["role"] == "direct" else 1 if t["role"] == "partial" else 2,
                                   -t["weight"]))
    if not candidates:
        return {"ok": True, "summary": "", "steps": [], "missing": [], "unsupported": [], "clarification": None,
                "source": "lexicon"}

    def mkstep(task_id, src=None):
        return {"task": task_id, "model_id": None, "purpose": TASKS[task_id].name,
                "params": extract_params(message, task_id), "structure_from_step": src, "uses_upload": None}

    # A structure transform mentioned together with a property is a two-step workflow:
    # build the structure, then compute the property on what came out.
    transform = next((t["id"] for t in candidates if t["id"].startswith("structure.")
                      and t["id"] != "structure.inspect"), None)
    target = next((t["id"] for t in candidates if not t["id"].startswith("structure.")), None)
    if transform and target:
        steps = [mkstep(transform), mkstep(target, src=1)]
        summary = f"Run {TASKS[transform].name}, then {TASKS[target].name} on the result."
    else:
        task_id = candidates[0]["id"]
        steps = [mkstep(task_id)]
        summary = f"Run {TASKS[task_id].name}."
    return {"ok": True, "summary": summary, "steps": steps, "missing": [],
            "unsupported": [], "clarification": None, "source": "lexicon"}


# --------------------------------------------------------------------------- validation
def validate_step(session: Session, message: str, step: dict, prior: list[dict]) -> dict:
    """Fill in the step's inputs, model and parameters; list what is genuinely missing."""
    task_id = step["task"]
    task = TASKS[task_id]
    notes: list[str] = []
    questions: list[dict] = []

    src = step.get("structure_from_step")
    inputs: dict[str, Any] = {}
    upload_name = None
    chained = bool(src) and 1 <= int(src) <= len(prior)
    if chained:
        notes.append(f"takes its structure from step {int(src)}")
    else:
        src = None
    if not chained:
        inputs, upload_name, n = _resolve_inputs(session, message, step)
        notes += n

    needs_input = any(v.get("required") and not v.get("param") for v in task.input_schema.values()) or "structure" in task.input_schema
    if needs_input and not inputs and not chained:
        want = "a structure file (CIF, POSCAR, XYZ or PDB)" if "structure" in task.input_schema else "a molecule (SMILES)"
        questions.append({"parameter": "input", "question": f"{task.name} needs {want}. Upload one, or paste it here.",
                          "applies_to_step": None, "options": []})

    params = dict(step.get("params") or {})
    params.update({k: v for k, v in extract_params(message, task_id).items() if k not in params})
    params = {k: v for k, v in params.items() if k in task.input_schema and task.input_schema[k].get("param")}
    for key, spec in task.input_schema.items():
        if spec.get("param") and spec.get("required") and key not in params:
            opts = spec.get("enum") or []
            if key == "gas":
                opts = ["CO2", "CH4", "N2", "H2", "O2", "Ar", "Kr", "Xe"]
            questions.append({"parameter": key, "question": f"{spec.get('description', key)}?",
                              "applies_to_step": None, "options": opts})

    model_id = step.get("model_id")
    reg = get_registry()
    verified = [m.id for m in reg.executable_for_task(task_id)]
    if model_id not in verified:
        hint = inputs if not chained else {"structure": "chained", "format": "cif"}
        model_id, mr = _pick_model(task_id, session, hint)
        notes += mr
    if model_id:
        m = reg.get(model_id)
        scope = m.raw.get("scope") or {}
        n_atoms = None
        if upload_name and session.uploads[upload_name].summary.get("n_atoms"):
            n_atoms = session.uploads[upload_name].summary["n_atoms"]
        if n_atoms and scope.get("max_atoms") and n_atoms > scope["max_atoms"]:
            alt = next((x.id for x in reg.executable_for_task(task_id)
                        if (x.raw.get("scope") or {}).get("max_atoms", 0) >= n_atoms), None)
            if alt:
                notes.append(f"{m.name} is limited to {scope['max_atoms']} atoms here and your structure has {n_atoms}; using {reg.get(alt).name} instead")
                model_id = alt
            else:
                questions.append({"parameter": "input",
                                  "question": (f"Your structure has {n_atoms} atoms, above the {scope['max_atoms']}-atom limit for "
                                               f"{TASKS[task_id].name} in this deployment. Use a smaller cell or a primitive-cell structure."),
                                  "applies_to_step": None, "options": []})
        elements = scope.get("elements")
        if upload_name and isinstance(elements, list):
            have = session.uploads[upload_name].summary.get("elements") or []
            bad = [e for e in have if e not in elements]
            if bad:
                alt = next((x.id for x in reg.executable_for_task(task_id)
                            if not isinstance((x.raw.get("scope") or {}).get("elements"), list)), None)
                if alt:
                    notes.append(f"{m.name} does not cover {', '.join(bad)}; using {reg.get(alt).name} instead")
                    model_id = alt
                else:
                    questions.append({"parameter": "input",
                                      "question": f"No model for {TASKS[task_id].name} here supports the element(s) {', '.join(bad)}.",
                                      "applies_to_step": None, "options": []})
    return {"task": task_id, "model_id": model_id, "purpose": step.get("purpose") or task.name,
            "inputs": inputs, "upload": upload_name, "params": params, "notes": notes,
            "questions": questions, "structure_from_step": src,
            "expensive": task_id in EXPENSIVE_TASKS}


def plan_card(steps: list[dict]) -> list[dict]:
    """What the UI shows for a plan: no inputs, no file contents."""
    reg = get_registry()
    out = []
    for i, s in enumerate(steps, 1):
        m = reg.get(s["model_id"]) if s.get("model_id") else None
        out.append({"index": i, "task": s["task"], "task_name": TASKS[s["task"]].name, "purpose": s["purpose"],
                    "model_id": s.get("model_id"), "model_name": m.name if m else None,
                    "model_version": m.version if m else None, "params": s["params"],
                    "input_source": ("step " + str(s["structure_from_step"])) if s.get("structure_from_step")
                                    else s.get("upload") or ("pasted in the message" if s.get("inputs") else None),
                    "notes": s.get("notes", []), "expensive": s.get("expensive", False),
                    "status": "ready"})
    return out


# --------------------------------------------------------------------------- execution
def run_steps(session: Session, steps: list[dict]) -> list[dict]:
    """Execute a validated plan through the existing runner. No fabrication, ever."""
    runner = get_runner()
    results: list[dict] = []
    for i, step in enumerate(steps, 1):
        src = step.get("structure_from_step")
        inputs = dict(step["inputs"])
        if src and 1 <= int(src) <= len(results):
            prev = results[int(src) - 1]
            if not prev.get("ok"):
                results.append({"step": i, "task": step["task"], "model_id": step["model_id"], "ok": False,
                                "skipped": True,
                                "error": {"kind": "dependency_failed",
                                          "message": f"step {src} failed, so this step could not run"}})
                continue
            st = (prev.get("outputs") or {}).get("structure") or {}
            if st.get("cif"):
                inputs = {"structure": st["cif"], "format": "cif"}
            elif st.get("xyz"):
                inputs = {"structure": st["xyz"], "format": "xyz"}
        res = runner.run(step["model_id"], step["task"], inputs, step["params"])
        d = res.to_dict()
        d.update(step=i, purpose=step["purpose"], task_name=TASKS[step["task"]].name,
                 upload=step.get("upload"), notes=step.get("notes", []))
        m = get_registry().get(step["model_id"])
        d["model_limitations"] = m.limitations
        d["input_summary"] = {k: (f"{len(v)} characters of {inputs.get('format', 'text')}" if k == "structure" else v)
                              for k, v in inputs.items() if k != "format"}
        results.append(d)
        session.runs.append(d)
    return results


def _runs_for_llm(runs: list[dict]) -> list[dict]:
    """Trim run records for the interpretation prompt: keep every number, drop the bulk."""
    out = []
    for r in runs:
        o = dict(r.get("outputs") or {})
        o.pop("depiction_svg", None)
        for key in ("structure", "initial_structure"):
            if isinstance(o.get(key), dict):
                o[key] = {k: v for k, v in o[key].items() if k in ("formula", "n_atoms", "cell_lengths_angles", "volume_A3", "pbc")}
        if isinstance(o.get("forces"), dict):
            f = o["forces"].get("value") or []
            o["forces"] = {"unit": o["forces"].get("unit"), "n_atoms": len(f),
                           "note": "per-atom force vectors omitted from this summary; max_force is given"}
        if isinstance(o.get("trajectory"), dict):
            t = o["trajectory"]
            o["trajectory"] = {k: (v[:8] + ["…"] if isinstance(v, list) and len(v) > 8 else v) for k, v in t.items()}
        for key in ("on_bits", "energy_trajectory", "conformer_energies_relative", "magmoms"):
            if isinstance(o.get(key), dict) and isinstance(o[key].get("value"), list) and len(o[key]["value"]) > 12:
                o[key] = {**o[key], "value": o[key]["value"][:12] + ["…"]}
            elif isinstance(o.get(key), list) and len(o[key]) > 12:
                o[key] = o[key][:12] + ["…"]
        out.append({"step": r.get("step"), "model": r.get("model_name"), "model_version": r.get("model_version"),
                    "model_id": r.get("model_id"), "task": r.get("task_name"), "ok": r.get("ok"),
                    "parameters_used": r.get("params"), "inputs": r.get("input_summary"),
                    "outputs": o if r.get("ok") else None, "error": r.get("error"),
                    "warnings": r.get("warnings"), "model_limitations": r.get("model_limitations"),
                    "timing_s": (r.get("timing") or {}).get("total_s")})
    return out


# --------------------------------------------------------------------------- deterministic prose
def describe_results(runs: list[dict]) -> str:
    """Factual summary with no language model: values, units, warnings, failures."""
    lines = []
    for r in runs:
        head = f"**{r.get('task_name')}** — {r.get('model_name')} {r.get('model_version', '')}".rstrip()
        if not r.get("ok"):
            lines.append(f"{head}: failed. {(r.get('error') or {}).get('message', '')}")
            continue
        parts = []
        for key, val in (r.get("outputs") or {}).items():
            if isinstance(val, dict) and "value" in val and isinstance(val["value"], (int, float)):
                unit = val.get("unit", "")
                err = f" ± {val['stderr']}" if "stderr" in val else ""
                parts.append(f"{key.replace('_', ' ')} = {val['value']}{err} {unit}".strip())
        if not parts:
            parts.append("completed; see the full output below")
        lines.append(f"{head}: " + "; ".join(parts[:8]))
        for w in r.get("warnings", [])[:3]:
            lines.append(f"  - {w}")
    lines.append("\nThese are model predictions, not measurements. Each result card carries the model's "
                 "declared limitations and the exact parameters used.")
    return "\n".join(lines)


# --------------------------------------------------------------------------- the turn
def handle_message(session: Session, message: str, *, confirm: bool | None = None,
                   use_llm: bool | None = None) -> dict:
    """One conversational turn. Returns the blocks the UI renders, in order."""
    if use_llm is None:
        use_llm = llm_mod.llm_available()
    with session.lock:
        session.messages.append({"role": "user", "text": message, "at": time.time()})
        if session.title == "New session" and message.strip():
            session.title = (message.strip().splitlines()[0])[:70]
        blocks: list[dict] = []

        # ---- a plan is waiting for a go-ahead ----
        pending = session.pending_plan
        if pending and confirm is None:
            confirm = bool(re.match(r"^\s*(yes|yep|yeah|ok|okay|go|run it|do it|proceed|confirm|sure|please do)\b",
                                    message.strip().lower()))
        if pending:
            if confirm:
                steps = pending["steps"]
                session.pending_plan = None
                blocks.append({"type": "plan", "steps": plan_card(steps), "state": "running",
                               "summary": pending.get("summary", "")})
                results = run_steps(session, steps)
                blocks.append({"type": "results", "runs": results})
                blocks += _interpret(session, pending.get("request", message), results, use_llm)
                session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
                session.updated = time.time()
                session.persist()
                return {"session_id": session.id, "blocks": blocks}
            if re.match(r"^\s*(no|nope|cancel|stop|don'?t|abort)\b", message.strip().lower()):
                session.pending_plan = None
                blocks.append({"type": "message", "text": "Cancelled. Nothing was run."})
                session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
                session.persist()
                return {"session_id": session.id, "blocks": blocks}
            # anything else: answers to the questions, re-plan with them in context
            message = (pending.get("request", "") + "\n" + message).strip()
            session.pending_plan = None

        # ---- intent + retrieval ----
        disc = recommend(message, limit=6, use_llm=use_llm)
        intent_block = {"type": "intent", "intent": disc["intent"], "task": disc.get("task"),
                        "gaps": disc.get("gaps", []), "models_considered": disc["recommendations"][:4]}

        # ---- a question about results already in this session ----
        if _is_followup(message) and session.runs:
            if use_llm:
                r = llm_mod.answer_followup(message, runs=_runs_for_llm(session.runs[-6:]),
                                            history=_history(session))
                if r.get("ok"):
                    blocks.append({"type": "message", "text": r["text"], "source": "llm",
                                   "grounding": [x.get("model_id") for x in session.runs[-6:]]})
                    session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
                    session.persist()
                    return {"session_id": session.id, "blocks": blocks}
            blocks.append({"type": "message", "text": describe_results(session.runs[-3:]),
                           "source": "deterministic",
                           "note": ("Set ANTHROPIC_API_KEY to have ChemistryAI discuss results in prose; "
                                    "without it, results are reported as values with their units and warnings.")})
            session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
            session.persist()
            return {"session_id": session.id, "blocks": blocks}

        if not disc["intent"]["concepts"]:
            blocks.append(intent_block | {"type": "intent"})
            blocks.append({"type": "message", "text": disc["message"]})
            session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
            session.persist()
            return {"session_id": session.id, "blocks": blocks}

        # ---- planning ----
        matched = [t["id"] for t in disc["intent"]["tasks_detected"]]
        plan = None
        if use_llm:
            res = llm_mod.plan_workflow(message, catalogue=_catalogue(), history=_history(session),
                                        uploads=[u.to_dict() for u in session.uploads.values()])
            if res.get("ok"):
                plan = res | {"source": "llm"}
            else:
                blocks.append({"type": "notice", "level": "warning",
                               "text": f"The language-model planner could not be reached ({res.get('error')}). "
                                       "Falling back to the offline planner."})
        if plan is None:
            plan = plan_deterministic(session, message, disc)

        if plan.get("clarification") and not plan.get("steps"):
            blocks.append(intent_block)
            blocks.append({"type": "question", "questions": [{"parameter": "clarification",
                                                              "question": plan["clarification"], "options": []}],
                           "ambiguous": disc.get("ambiguous", "")})
            session.pending_plan = {"request": message, "steps": [], "summary": plan.get("summary", "")}
            session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
            session.persist()
            return {"session_id": session.id, "blocks": blocks}

        # ---- validation and clarification ----
        validated, questions = [], []
        for step in plan.get("steps", []):
            if step.get("task") not in TASKS:
                continue
            v = validate_step(session, message, step, validated)
            questions += v.pop("questions")
            validated.append(v)
        if not validated:
            plan["unsupported"] = list(plan.get("unsupported", []))

        # A gap is only worth reporting if the plan does not already cover that concept.
        planned_tasks = {s["task"] for s in validated}
        onto = get_ontology().by_id
        unsupported = list(plan.get("unsupported", []))
        for g in disc.get("gaps", []):
            covering = set(onto[g["concept"]].tasks) & planned_tasks
            if covering and not onto[g["concept"]].gap:
                continue
            note = f"{g['label']}: {g['reason']}"
            if g.get("alternatives"):
                note += f" Closest available here: {g['alternatives']}"
            unsupported.append(note)
        # The intent card shows the same filtered list, so the UI never contradicts the plan.
        intent_block["gaps"] = [g for g in disc.get("gaps", [])
                                if not (set(onto[g["concept"]].tasks) & planned_tasks) or onto[g["concept"]].gap]

        blocks.append(intent_block)
        if not validated:
            blocks.append({"type": "message",
                           "text": ("\n\n".join(unsupported) if unsupported else disc.get("message") or
                                    "I could not turn that into a calculation this deployment can run."),
                           "unsupported": unsupported})
            session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
            session.persist()
            return {"session_id": session.id, "blocks": blocks}

        questions += [q for q in plan.get("missing", []) if q.get("parameter") not in {x["parameter"] for x in questions}]
        if questions:
            blocks.append({"type": "plan", "steps": plan_card(validated), "state": "blocked",
                           "summary": plan.get("summary", ""), "unsupported": unsupported})
            blocks.append({"type": "question", "questions": questions, "ambiguous": disc.get("ambiguous", "")})
            session.pending_plan = {"request": message, "steps": validated, "summary": plan.get("summary", "")}
            session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
            session.updated = time.time()
            session.persist()
            return {"session_id": session.id, "blocks": blocks}

        # ---- confirmation for costly work ----
        if confirm is not True and any(s["expensive"] for s in validated):
            names = ", ".join(TASKS[s["task"]].name for s in validated if s["expensive"])
            blocks.append({"type": "plan", "steps": plan_card(validated), "state": "awaiting_confirmation",
                           "summary": plan.get("summary", ""), "unsupported": unsupported,
                           "confirm_reason": f"{names} can take minutes of CPU time. Run it?"})
            session.pending_plan = {"request": message, "steps": validated, "summary": plan.get("summary", "")}
            session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
            session.updated = time.time()
            session.persist()
            return {"session_id": session.id, "blocks": blocks}

        # ---- execution ----
        blocks.append({"type": "plan", "steps": plan_card(validated), "state": "running",
                       "summary": plan.get("summary", ""), "unsupported": unsupported})
        results = run_steps(session, validated)
        blocks.append({"type": "results", "runs": results})
        blocks += _interpret(session, message, results, use_llm)
        session.messages.append({"role": "assistant", "blocks": blocks, "at": time.time()})
        session.updated = time.time()
        session.persist()
        return {"session_id": session.id, "blocks": blocks}


def _interpret(session: Session, question: str, results: list[dict], use_llm: bool) -> list[dict]:
    if use_llm:
        r = llm_mod.interpret_results(question, _runs_for_llm(results), history=_history(session))
        if r.get("ok"):
            return [{"type": "interpretation", "text": r["text"], "source": "llm", "model": r.get("model"),
                     "grounding": [x.get("model_id") for x in results if x.get("ok")],
                     "disclaimer": ("Written by a language model from the numbers above. Every value it quotes comes "
                                    "from those runs; it cannot add results of its own.")}]
        return [{"type": "interpretation", "text": describe_results(results), "source": "deterministic",
                 "note": f"The language model could not be reached ({r.get('error')}); values are reported directly."}]
    return [{"type": "interpretation", "text": describe_results(results), "source": "deterministic",
             "note": "Set ANTHROPIC_API_KEY for a written interpretation of these numbers."}]


def _is_followup(message: str) -> bool:
    low = message.strip().lower()
    if len(low) > 400:
        return False
    cues = ("why ", "why's", "what does that", "what does this", "explain", "how come", "is that",
            "what do these", "what do those", "interpret", "compare the results", "which one is better",
            "does that mean", "what about the result", "tell me more", "elaborate")
    return any(low.startswith(c) or f" {c}" in f" {low}" for c in cues)


def _history(session: Session) -> list[dict]:
    out = []
    for m in session.messages[-16:]:
        if m.get("role") == "user":
            out.append({"role": "user", "text": m.get("text", "")[:2000]})
        else:
            texts = [b.get("text") for b in m.get("blocks", []) if b.get("type") in ("message", "interpretation")]
            qs = [q["question"] for b in m.get("blocks", []) if b.get("type") == "question" for q in b.get("questions", [])]
            if texts or qs:
                out.append({"role": "assistant", "text": " ".join(filter(None, texts + qs))[:2000]})
    return out
