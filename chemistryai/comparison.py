"""Multi-model comparison with explicit scientific compatibility checks.

The rule this module enforces: two results are only compared when the task says
the field is comparable AND the runs agree on every piece of context the field
depends on (same geometry, same gas and conditions, same DFT reference, ...).
Where that fails, the pair is reported as not comparable, with the reason.
"""
from __future__ import annotations

import hashlib
import json
import statistics
from typing import Any

from .registry import get_registry
from .runner import RunResult, get_runner
from .tasks import TASKS


def _dig(d: Any, path: str):
    cur = d
    for part in path.split("."):
        if isinstance(cur, dict) and part in cur:
            cur = cur[part]
        else:
            return None
    return cur


def _geometry_key(result: RunResult) -> str:
    """Hash of the input the run actually used, so 'same geometry' is checkable.

    'Geometry' is the chemistry name for it; for a biological task the same role is played by the
    structure, the sequence or the receptor, and for a physics task by the named reference problem.
    All of them are hashed here so one context key covers every discipline.
    """
    inp = result.inputs or {}
    basis = (inp.get("structure") or inp.get("smiles") or inp.get("reaction_smiles")
             or inp.get("sequence") or inp.get("receptor") or inp.get("problem")
             or inp.get("system") or inp.get("model") or inp.get("sbml") or "")
    extra = f"{inp.get('format','')}|{inp.get('charge',0)}|{inp.get('unpaired_electrons',0)}|{inp.get('chain','')}"
    return hashlib.sha256((str(basis).strip() + "|" + extra).encode()).hexdigest()[:16]


def _context(result: RunResult, keys: tuple[str, ...]) -> dict:
    """Values of the context keys a comparable field requires."""
    reg = get_registry()
    model = reg.get(result.model_id)
    ctx: dict[str, Any] = {}
    for k in keys:
        if k == "geometry":
            ctx[k] = _geometry_key(result)
        elif k == "reference_dft":
            ctx[k] = model.comparison_group.get("reference_dft", "unspecified")
        elif k == "smiles":
            ctx[k] = (result.inputs or {}).get("smiles")
        elif k == "reaction_smiles":
            ctx[k] = (result.inputs or {}).get("reaction_smiles")
        elif k == "fingerprint":
            ctx[k] = json.dumps(result.params or {}, sort_keys=True)
        elif k in (result.outputs or {}):
            # Context the adapter itself reports: a mesh hash, the dimensions actually used, the
            # material constants it resolved from defaults. Taking these from the outputs rather
            # than the request is what makes two runs comparable when one of them relied on a default.
            ctx[k] = (result.outputs or {})[k]
        else:
            ctx[k] = (result.params or {}).get(k, (result.inputs or {}).get(k))
    return ctx


def compare(task: str, results: list[RunResult]) -> dict:
    if task not in TASKS:
        raise KeyError(f"unknown task {task!r}")
    t = TASKS[task]
    reg = get_registry()
    ok = [r for r in results if r.ok]
    failed = [{"model_id": r.model_id, "model_name": r.model_name, "error": r.error} for r in results if not r.ok]

    rows = []
    for r in ok:
        m = reg.get(r.model_id)
        rows.append({
            "run_id": r.run_id, "model_id": r.model_id, "model_name": r.model_name,
            "model_version": r.model_version, "package_versions": r.versions,
            "timing": r.timing, "warnings": r.warnings,
            "benchmarks": [b.__dict__ for b in m.benchmarks],
            "limitations": m.limitations,
            "reference": m.comparison_group.get("reference_dft", "unspecified"),
            "outputs": r.outputs,
        })

    fields = []
    for cf in t.comparable:
        entries = []
        for r in ok:
            v = _dig(r.outputs or {}, cf.path)
            if v is None:
                continue
            entries.append({"model_id": r.model_id, "model_name": r.model_name,
                            "value": v, "context": _context(r, cf.requires_same)})
        if len(entries) < 1:
            continue

        groups: dict[str, list[dict]] = {}
        for e in entries:
            groups.setdefault(json.dumps(e["context"], sort_keys=True, default=str), []).append(e)

        incompatible = []
        if len(groups) > 1:
            for key, members in groups.items():
                incompatible.append({"context": json.loads(key), "models": [m["model_name"] for m in members]})

        field = {
            "path": cf.path, "label": cf.label, "unit": cf.unit, "kind": cf.kind,
            "requires_same": list(cf.requires_same), "note": cf.note,
            "values": [{k: e[k] for k in ("model_id", "model_name", "value")} for e in entries],
            "comparable": len(groups) <= 1 and len(entries) > 1,
            "groups": incompatible,
        }
        if field["comparable"] and cf.kind == "scalar":
            vals = [e["value"] for e in entries if isinstance(e["value"], (int, float))]
            if len(vals) > 1:
                field["spread"] = {
                    "min": min(vals), "max": max(vals), "range": max(vals) - min(vals),
                    "mean": statistics.fmean(vals),
                    "stdev": statistics.stdev(vals) if len(vals) > 2 else None,
                    "max_pairwise_difference": max(vals) - min(vals),
                }
        elif len(groups) > 1:
            field["not_comparable_reason"] = (
                "The runs differ in " + ", ".join(cf.requires_same) +
                ", which this quantity depends on, so the numbers are not on the same footing.")
        fields.append(field)

    notes = []
    if t.comparison_caveat:
        notes.append(t.comparison_caveat)
    refs = {row["reference"] for row in rows}
    if len(refs) > 1:
        notes.append("These models were trained against different reference levels of theory ("
                     + ", ".join(sorted(refs)) + "), so absolute values are on different scales even where the units match.")
    notes.append("Agreement between models is not evidence of accuracy: models trained on overlapping data make "
                 "correlated errors. Validate against experiment or a higher level of theory.")

    return {"task": {"id": t.id, "name": t.name, "description": t.description,
                     "output_description": t.output_description},
            "models": rows, "failed": failed, "fields": fields, "notes": notes}


def run_and_compare(model_ids: list[str], task: str, inputs: dict, params: dict | None = None) -> dict:
    runner = get_runner()
    results = [runner.run(mid, task, inputs, params) for mid in model_ids]
    out = compare(task, results)
    out["runs"] = [r.to_dict() for r in results]
    return out
