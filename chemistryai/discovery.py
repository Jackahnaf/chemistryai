"""Model discovery: natural-language query interpretation + structured filtering.

Deliberately dependency-free and deterministic: the query is parsed into a
structured intent (task, input type, domain, chemistry) with explicit evidence,
then scored against registry metadata. Every recommendation carries the reasons
that produced it, so a researcher can see why a model was suggested rather than
trusting an opaque ranking.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

from .registry import Model, get_registry
from .tasks import TASKS

# --------------------------------------------------------------------------- lexicon
# phrase -> (task_id, weight). Longer phrases score higher and are matched first.
TASK_PHRASES: list[tuple[str, str, float]] = [
    ("formation energy", "materials.formation_energy", 5),
    ("energy above hull", "materials.formation_energy", 4),
    ("thermodynamic stability", "materials.formation_energy", 4),
    ("stability of a crystal", "materials.formation_energy", 4),
    ("convex hull", "materials.formation_energy", 4),
    ("band gap", "materials.property_prediction", 5),
    ("bulk modulus", "materials.property_prediction", 4),
    ("elastic", "materials.property_prediction", 3),
    ("dielectric", "materials.property_prediction", 3),
    ("crystal property", "materials.property_prediction", 4),
    ("adsorption", "materials.adsorption", 5),
    ("gas uptake", "materials.adsorption", 5),
    ("uptake", "materials.adsorption", 3),
    ("co2 capture", "materials.adsorption", 5),
    ("carbon capture", "materials.adsorption", 5),
    ("isotherm", "materials.adsorption", 4),
    ("henry coefficient", "materials.adsorption", 4),
    ("working capacity", "materials.adsorption", 4),
    ("catalyst", "materials.catalysis", 4),
    ("catalysis", "materials.catalysis", 4),
    ("adsorption energy", "materials.catalysis", 4),
    ("surface", "materials.catalysis", 2),
    ("pore size", "materials.structure_descriptors", 5),
    ("pore limiting diameter", "materials.structure_descriptors", 5),
    ("surface area", "materials.structure_descriptors", 4),
    ("void fraction", "materials.structure_descriptors", 4),
    ("porosity", "materials.structure_descriptors", 4),
    ("magnetic moment", "materials.magmom", 5),
    ("magmom", "materials.magmom", 5),
    ("magnetism", "materials.magmom", 4),
    ("energy and forces", "atomistic.single_point", 5),
    ("forces", "atomistic.single_point", 3),
    ("single point", "atomistic.single_point", 5),
    ("stress", "atomistic.single_point", 3),
    ("potential energy", "atomistic.single_point", 3),
    ("interatomic potential", "atomistic.single_point", 4),
    ("relax", "atomistic.relax", 5),
    ("optimize the geometry", "atomistic.relax", 5),
    ("optimise the geometry", "atomistic.relax", 5),
    ("geometry optimization", "atomistic.relax", 5),
    ("geometry optimisation", "atomistic.relax", 5),
    ("structure optimization", "atomistic.relax", 5),
    ("minimise the energy", "atomistic.relax", 4),
    ("minimize the energy", "atomistic.relax", 4),
    ("lattice parameter", "atomistic.relax", 3),
    ("molecular dynamics", "atomistic.md", 5),
    (" md ", "atomistic.md", 3),
    ("simulate", "atomistic.md", 2),
    ("trajectory", "atomistic.md", 3),
    ("solubility", "molecule.solubility", 5),
    ("logs", "molecule.solubility", 3),
    ("how soluble", "molecule.solubility", 5),
    ("dissolve", "molecule.solubility", 3),
    ("toxic", "molecule.toxicity", 5),
    ("toxicity", "molecule.toxicity", 5),
    ("mutagen", "molecule.toxicity", 4),
    ("ames", "molecule.toxicity", 4),
    ("herg", "molecule.toxicity", 4),
    ("ld50", "molecule.toxicity", 4),
    ("safety", "molecule.toxicity", 2),
    ("admet", "molecule.admet", 5),
    ("pharmacokinetic", "molecule.admet", 4),
    ("bioavailability", "molecule.admet", 4),
    ("clearance", "molecule.admet", 4),
    ("absorption", "molecule.admet", 3),
    ("metabolism", "molecule.admet", 4),
    ("cyp", "molecule.admet", 4),
    ("blood brain", "molecule.admet", 4),
    ("descriptor", "molecule.descriptors", 4),
    ("logp", "molecule.descriptors", 4),
    ("tpsa", "molecule.descriptors", 4),
    ("molecular weight", "molecule.descriptors", 4),
    ("lipinski", "molecule.descriptors", 4),
    ("physicochemical", "molecule.descriptors", 4),
    ("drug-like", "molecule.druglikeness", 5),
    ("drug like", "molecule.druglikeness", 5),
    ("druglike", "molecule.druglikeness", 5),
    ("qed", "molecule.druglikeness", 5),
    ("embedding", "molecule.embedding", 5),
    ("fingerprint", "molecule.embedding", 5),
    ("representation", "molecule.embedding", 4),
    ("featuriz", "molecule.embedding", 4),
    ("similar", "molecule.similarity", 4),
    ("tanimoto", "molecule.similarity", 5),
    ("conformer", "molecule.conformer_optimization", 5),
    ("3d structure", "molecule.conformer_optimization", 4),
    ("force field", "molecule.conformer_optimization", 3),
    ("atom map", "reaction.atom_mapping", 5),
    ("atom-map", "reaction.atom_mapping", 5),
    ("mapping", "reaction.atom_mapping", 3),
    ("retrosynthe", "reaction.retrosynthesis", 5),
    ("synthesis route", "reaction.retrosynthesis", 5),
    ("how do i make", "reaction.retrosynthesis", 4),
    ("precursor", "reaction.retrosynthesis", 4),
    ("product of", "reaction.forward_prediction", 4),
    ("predict the product", "reaction.forward_prediction", 5),
    ("forward prediction", "reaction.forward_prediction", 5),
    ("what will this make", "reaction.forward_prediction", 4),
    ("yield", "reaction.yield_prediction", 5),
    ("reaction condition", "reaction.condition_prediction", 5),
    ("which solvent", "reaction.condition_prediction", 4),
    ("which catalyst", "reaction.condition_prediction", 4),
]

DOMAIN_PHRASES = {
    "metal-organic frameworks": ["mof", "metal-organic", "metal organic framework"],
    "zeolites": ["zeolite"],
    "inorganic crystals": ["crystal", "cif", "perovskite", "oxide", "alloy", "solid", "lattice", "unit cell", "metal oxide"],
    "batteries": ["battery", "cathode", "anode", "li-ion", "lithium"],
    "organic molecules": ["molecule", "smiles", "organic", "small molecule", "ligand"],
    "drug-like small molecules": ["drug", "pharma", "medicinal", "compound library", "lead"],
    "heterogeneous catalysis": ["catalyst", "catalysis", "slab", "electrocatalys"],
    "organic reactions": ["reaction", "synthesis", "retrosynthesis", "reagent"],
}

INPUT_PHRASES = {
    "SMILES": ["smiles", "molecule", "compound", "drug", "ligand"],
    "CIF": ["cif", "crystal", "unit cell", "framework", "mof", "zeolite", "perovskite"],
    "XYZ": ["xyz", "coordinates", "conformer", "cluster"],
    "reaction SMILES": ["reaction smiles", "reaction", "retrosynthesis", "yield"],
}

SMILES_RE = re.compile(r"(?<![\w])((?=[^\s]*[A-Za-z])[A-Za-z0-9@+\-\[\]\(\)=#$%/\\\.]{4,})(?![\w])")
RXN_RE = re.compile(r"\S+>>\S+")


@dataclass
class Intent:
    text: str
    tasks: list[tuple[str, float]] = field(default_factory=list)
    domains: list[str] = field(default_factory=list)
    input_types: list[str] = field(default_factory=list)
    detected_inputs: dict = field(default_factory=dict)
    evidence: list[str] = field(default_factory=list)

    @property
    def primary_task(self) -> str | None:
        return self.tasks[0][0] if self.tasks else None


def parse_query(text: str) -> Intent:
    low = f" {text.lower()} "
    intent = Intent(text=text)

    scores: dict[str, float] = {}
    for phrase, task, weight in TASK_PHRASES:
        if phrase in low:
            scores[task] = scores.get(task, 0) + weight * (1 + 0.05 * len(phrase.split()))
            intent.evidence.append(f"matched '{phrase.strip()}' -> {TASKS[task].name}")
    intent.tasks = sorted(scores.items(), key=lambda kv: -kv[1])

    for dom, kws in DOMAIN_PHRASES.items():
        if any(k in low for k in kws):
            intent.domains.append(dom)
    for itype, kws in INPUT_PHRASES.items():
        if any(k in low for k in kws):
            intent.input_types.append(itype)

    rxn = RXN_RE.search(text)
    if rxn:
        intent.detected_inputs["reaction_smiles"] = rxn.group(0)
        intent.evidence.append("found a reaction SMILES in the query")
        if "reaction SMILES" not in intent.input_types:
            intent.input_types.append("reaction SMILES")
    elif "smiles" in low:
        for cand in SMILES_RE.findall(text):
            if cand.lower() in {"smiles", "string", "molecule", "predict", "solubility"}:
                continue
            if any(c in cand for c in "()=#[]") or re.fullmatch(r"[CNOSPFIBrcnosp0-9]{4,}", cand):
                intent.detected_inputs["smiles"] = cand
                intent.evidence.append(f"found a candidate SMILES in the query: {cand}")
                break
    if "cif" in low:
        intent.evidence.append("query mentions CIF, so periodic-structure models are preferred")
    return intent


@dataclass
class Recommendation:
    model: Model
    task: str
    score: float
    reasons: list[str]

    def to_dict(self):
        t = TASKS[self.task]
        m = self.model
        return {
            "model_id": m.id, "name": m.name, "version": m.version, "status": m.status,
            "runnable_here": m.runnable and self.task in m.execution.get("tasks", []),
            "status_detail": m.status_detail,
            "task": self.task, "task_name": t.name, "score": round(self.score, 2),
            "why": self.reasons,
            "inputs_required": m.inputs,
            "outputs": m.outputs,
            "benchmarks": [b.__dict__ for b in m.benchmarks],
            "limitations": m.limitations,
            "license": m.license, "paper": m.paper, "code": m.code,
            "category": m.category, "domain": m.domain,
        }


def recommend(query: str, *, limit: int = 8, registry=None, only_runnable: bool = False) -> dict:
    reg = registry or get_registry()
    intent = parse_query(query)
    if not intent.tasks:
        return {"query": query, "intent": _intent_dict(intent),
                "recommendations": [],
                "message": ("No scientific task could be identified in that request. Try naming what you want to "
                            "predict (for example 'formation energy', 'aqueous solubility', 'atom mapping', "
                            "'relax this crystal') or browse by filters."),
                "task_options": [{"id": t.id, "name": t.name, "category": t.category} for t in TASKS.values() if t.category != "Utility"]}

    top = intent.tasks[0][1]
    recs: list[Recommendation] = []
    for task_id, tscore in intent.tasks[:3]:
        rel = tscore / top
        for m in reg.for_task(task_id):
            if m.category == "Utility":
                continue
            runnable = m.runnable and task_id in m.execution.get("tasks", [])
            if only_runnable and not runnable:
                continue
            score, reasons = 0.0, []
            score += 10 * rel
            reasons.append(f"Implements {TASKS[task_id].name}, which matches the request" +
                           ("" if rel == 1 else " (secondary interpretation of the query)"))
            if runnable:
                score += 6
                reasons.append("Executable inside ChemistryAI on this deployment")
            elif m.status == "partial":
                score += 1.5
                reasons.append(f"Partially integrated: {m.status_detail.strip().splitlines()[0] if m.status_detail else 'limited here'}")
            else:
                reasons.append("Catalog entry: documentation and an external execution pathway only")
            for d in intent.domains:
                if any(d.lower() in x.lower() or x.lower() in d.lower() for x in m.domain):
                    score += 2.5
                    reasons.append(f"Covers the {d} domain mentioned in the request")
                    break
            for it in intent.input_types:
                if it.lower() in [i.lower() for i in m.inputs]:
                    score += 1.5
                    reasons.append(f"Accepts {it} input")
                    break
            if m.benchmarks:
                score += 1.0
                b = m.benchmarks[0]
                reasons.append(f"Has a sourced benchmark: {b.metric} = {b.value} on {b.dataset} ({b.evidence})")
            if m.weights.get("pretrained"):
                score += 0.5
            recs.append(Recommendation(m, task_id, score, reasons))

    best: dict[str, Recommendation] = {}
    for r in recs:
        if r.model.id not in best or r.score > best[r.model.id].score:
            best[r.model.id] = r
    out = sorted(best.values(), key=lambda r: -r.score)[:limit]

    primary = intent.primary_task
    comparable = [r.model.id for r in out if r.task == primary and r.model.runnable and primary in r.model.execution.get("tasks", [])]
    task = TASKS[primary]
    return {
        "query": query,
        "intent": _intent_dict(intent),
        "task": {"id": task.id, "name": task.name, "category": task.category,
                 "description": task.description, "input_schema": task.input_schema,
                 "output_description": task.output_description,
                 "comparison_caveat": task.comparison_caveat},
        "recommendations": [r.to_dict() for r in out],
        "comparable_now": comparable,
        "message": ("No model for this task can be executed on this deployment: none is registered for it yet." if not out else None)
                   if not out or any(r["runnable_here"] for r in [x.to_dict() for x in out]) else
                   ("No model for this task can be executed on this deployment. The entries below are documented "
                    "with their real execution pathway (install command, weights location and hardware needs), and "
                    "the reason each one cannot run here is stated on its card."),
    }


def _intent_dict(i: Intent) -> dict:
    return {"tasks_detected": [{"id": t, "name": TASKS[t].name, "score": round(s, 2)} for t, s in i.tasks],
            "domains": i.domains, "input_types": i.input_types,
            "detected_inputs": i.detected_inputs, "evidence": i.evidence}
