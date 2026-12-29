"""Benchmarks: run several models on the same scientific problem and measure what came out.

A benchmark is a task, a few cases, and for each case a reference the answer can be checked
against. The reference is never another model in the comparison. It is one of:

  closed form   a solution the problem has analytically, evaluated at the same points. The
                adapters already compute it for the reference problems they solve, and the
                benchmark checks that every model evaluated the same one before using it.
  measured      a published experimental constant, quoted with its source and not re-measured here.
  constructed   a quantity the input was built to have, so the right answer is known exactly:
                an ideal helix built at phi = -57 deg, a sequence built to hold two reading frames.
  none          some comparisons have no ground truth. Then only the differences between the
                models and their cost are reported, and the report says why there is no accuracy
                column rather than inventing one.

Execution is the workflow engine: a benchmark becomes a set of independent steps, one per model
and case, which already gives parallel execution, per-step status, persistence, downloads, the
run record and resume on a rerun. Compatibility is the existing one in dataflow.py; which models
may be compared is the registry's own answer to "who executes this task".
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
from dataclasses import dataclass, field

import yaml

from . import metrics as metrics_mod
from .comparison import compare
from .registry import get_registry
from .runner import RunResult
from .tasks import TASKS
from .workflows import Workflow, WorkflowError

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BENCHMARK_DIR = os.path.join(ROOT, "benchmarks")

#: How a reference value was arrived at. Shown verbatim next to every accuracy number.
REFERENCE_KINDS = {
    "closed_form": "The exact solution of the stated problem, evaluated at the same points as the "
                   "model's answer. It comes from the mathematics of the problem, not from a model.",
    "measured": "A published experimental value, quoted here with its source. It was not re-measured "
                "in this deployment.",
    "constructed": "A value the input was built to have, so it is known exactly by construction.",
    "none": "This comparison has no ground truth. Only differences between the models and their cost "
            "are reported.",
}


class BenchmarkError(Exception):
    pass


@dataclass
class Case:
    id: str
    description: str
    inputs: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    prediction: dict = field(default_factory=dict)     # how to read the predicted quantity
    reference: dict = field(default_factory=dict)      # how to get the reference value
    quantity: str = ""
    unit: str = ""
    note: str = ""

    def to_dict(self) -> dict:
        return {"id": self.id, "description": self.description, "inputs": self.inputs, "params": self.params,
                "prediction": self.prediction, "reference": self.reference, "quantity": self.quantity,
                "unit": self.unit, "note": self.note}


@dataclass
class Benchmark:
    id: str
    name: str
    task: str
    description: str
    reference_kind: str
    source: dict
    license: dict
    metrics: list[str]
    cases: list[Case]
    difference_metrics: list[str] = field(default_factory=list)
    limitations: list[str] = field(default_factory=list)
    no_ground_truth_reason: str = ""

    @property
    def discipline(self) -> str:
        return TASKS[self.task].discipline if self.task in TASKS else ""

    def case(self, case_id: str) -> Case | None:
        return next((c for c in self.cases if c.id == case_id), None)

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name, "task": self.task,
                "task_name": TASKS[self.task].name if self.task in TASKS else self.task,
                "discipline": self.discipline, "description": self.description,
                "reference_kind": self.reference_kind,
                "reference_kind_description": REFERENCE_KINDS.get(self.reference_kind, ""),
                "source": self.source, "license": self.license, "metrics": self.metrics,
                "difference_metrics": self.difference_metrics, "limitations": self.limitations,
                "no_ground_truth_reason": self.no_ground_truth_reason,
                "cases": [c.to_dict() for c in self.cases]}


def parse(doc: dict) -> Benchmark:
    for key in ("id", "name", "task", "description", "reference_kind", "source", "license", "metrics", "cases"):
        if key not in doc:
            raise BenchmarkError(f"a benchmark needs '{key}'")
    if doc["task"] not in TASKS:
        raise BenchmarkError(f"unknown task '{doc['task']}'")
    if doc["reference_kind"] not in REFERENCE_KINDS:
        raise BenchmarkError(f"reference_kind must be one of {sorted(REFERENCE_KINDS)}")
    bad = [m for m in doc["metrics"] if m not in metrics_mod.METRICS]
    if bad:
        raise BenchmarkError(f"unknown metric(s) {bad}; known: {sorted(metrics_mod.METRICS)}")
    if doc["reference_kind"] == "none":
        if doc["metrics"]:
            raise BenchmarkError("a benchmark with no ground truth cannot declare accuracy metrics")
        if not doc.get("no_ground_truth_reason"):
            raise BenchmarkError("say why this comparison has no ground truth")
    elif any(metrics_mod.METRICS[m].family != "accuracy" for m in doc["metrics"]):
        raise BenchmarkError("'metrics' holds the accuracy metrics; put model-to-model ones in "
                             "'difference_metrics'")
    cases = [Case(id=str(c["id"]), description=str(c.get("description", "")), inputs=dict(c.get("inputs") or {}),
                  params=dict(c.get("params") or {}), prediction=dict(c.get("prediction") or {}),
                  reference=dict(c.get("reference") or {}), quantity=str(c.get("quantity", "")),
                  unit=str(c.get("unit", "")), note=str(c.get("note", "")))
             for c in doc["cases"]]
    if not cases:
        raise BenchmarkError("a benchmark needs at least one case")
    return Benchmark(id=str(doc["id"]), name=str(doc["name"]), task=str(doc["task"]),
                     description=str(doc["description"]), reference_kind=str(doc["reference_kind"]),
                     source=dict(doc["source"]), license=dict(doc["license"]),
                     metrics=list(doc["metrics"]), cases=cases,
                     difference_metrics=list(doc.get("difference_metrics") or []),
                     limitations=list(doc.get("limitations") or []),
                     no_ground_truth_reason=str(doc.get("no_ground_truth_reason", "")))


def load_all(directory: str = BENCHMARK_DIR) -> list[Benchmark]:
    out = []
    if not os.path.isdir(directory):
        return out
    for fn in sorted(os.listdir(directory)):
        if fn.endswith((".yaml", ".yml")):
            with open(os.path.join(directory, fn)) as fh:
                for doc in yaml.safe_load_all(fh):
                    if doc:
                        out.append(parse(doc))
    return out


def get(benchmark_id: str) -> Benchmark:
    for b in load_all():
        if b.id == benchmark_id:
            return b
    raise KeyError(benchmark_id)


def eligible_models(bench: Benchmark) -> list[dict]:
    """The models that execute this benchmark's task here. This is the only definition of
    'comparable models' in the product: the registry's own record of who implements the task."""
    reg = get_registry()
    return [{"id": m.id, "name": m.name, "version": m.version, "environment": m.execution.get("env"),
             "reference_level": m.comparison_group.get("reference_dft", "unspecified"),
             "limitations": m.limitations}
            for m in reg.executable_for_task(bench.task)]


# --------------------------------------------------------------------------- building the run


_SLUG = re.compile(r"[^a-z0-9]+")


def step_id(case_id: str, model_id: str, taken: set[str]) -> str:
    base = f"{_SLUG.sub('_', case_id.lower())}_{_SLUG.sub('_', model_id.lower())}".strip("_")[:31]
    sid = base if base and base[0].isalpha() else f"s_{base}"[:31]
    n = 1
    while sid in taken:
        suffix = f"_{n}"
        sid = sid[:31 - len(suffix)] + suffix
        n += 1
    taken.add(sid)
    return sid


def build_workflow(bench: Benchmark, model_ids: list[str], case_ids: list[str] | None = None) -> tuple[Workflow, dict]:
    """One independent step per (case, model). The workflow engine runs them and keeps the results.

    Returns the workflow and the map from step id back to (case, model), which the report needs.
    """
    reg = get_registry()
    executable = {m.id for m in reg.executable_for_task(bench.task)}
    unknown = [m for m in model_ids if m not in executable]
    if unknown:
        raise BenchmarkError(
            f"{', '.join(unknown)} {'does' if len(unknown) == 1 else 'do'} not execute "
            f"'{TASKS[bench.task].name}' here, so {'it' if len(unknown) == 1 else 'they'} cannot be "
            f"compared on it. Models that do: {', '.join(sorted(executable)) or 'none'}.")
    if not model_ids:
        raise BenchmarkError("choose at least one model to run.")
    if len(set(model_ids)) != len(model_ids):
        raise BenchmarkError("a model was chosen twice.")
    cases = [c for c in bench.cases if case_ids is None or c.id in case_ids]
    if not cases:
        raise BenchmarkError("none of the chosen cases is in this benchmark.")

    steps, index, taken = [], {}, set()
    for case in cases:
        for mid in model_ids:
            sid = step_id(case.id, mid, taken)
            index[sid] = {"case": case.id, "model_id": mid}
            steps.append({"id": sid, "task": bench.task, "model": mid,
                          "inputs": dict(case.inputs), "params": dict(case.params),
                          "note": f"{case.description or case.id} — {mid}"})
    from .workflows import parse as parse_workflow
    wf = parse_workflow({"id": f"benchmark-{bench.id}", "name": f"{bench.name}", "description": bench.description,
                         "steps": steps}, source="inline", max_steps=64)
    return wf, index


# --------------------------------------------------------------------------- reading a quantity


def _dig(node, path: str):
    for part in path.split("."):
        if not isinstance(node, dict) or part not in node:
            return None
        node = node[part]
    return node


def _positions(outputs: dict) -> list[list[float]]:
    pos = _dig(outputs, "structure.positions")
    if not isinstance(pos, list) or not pos:
        raise metrics_mod.MetricError("this run did not return atomic positions, so no distance or "
                                      "angle can be read from it")
    return pos


def read_quantity(spec: dict, outputs: dict):
    """Read the quantity a case is about out of a finished run.

    Everything here is a reading of what the model returned: a value at a path, or exact arithmetic
    on the coordinates it wrote. Nothing is predicted, fitted or filled in.
    """
    kind = spec.get("kind", "path")
    if kind == "path":
        v = _dig(outputs, spec["path"])
        if v is None:
            raise metrics_mod.MetricError(f"this run has no '{spec['path']}'")
        return v
    if kind == "distance":
        i, j = spec["atoms"]
        p = _positions(outputs)
        if max(i, j) >= len(p):
            raise metrics_mod.MetricError(f"this run returned {len(p)} atoms; atoms {i} and {j} were asked for")
        return math.dist(p[i], p[j])
    if kind == "angle":
        i, j, k = spec["atoms"]
        p = _positions(outputs)
        if max(i, j, k) >= len(p):
            raise metrics_mod.MetricError(f"this run returned {len(p)} atoms; atoms {i}, {j} and {k} were asked for")
        a = [p[i][d] - p[j][d] for d in range(3)]
        b = [p[k][d] - p[j][d] for d in range(3)]
        na, nb = math.dist(a, [0, 0, 0]), math.dist(b, [0, 0, 0])
        if na == 0 or nb == 0:
            raise metrics_mod.MetricError("two of the atoms are at the same position")
        cos = max(-1.0, min(1.0, sum(x * y for x, y in zip(a, b)) / (na * nb)))
        return math.degrees(math.acos(cos))
    if kind == "record_column":
        rows = _dig(outputs, spec["path"])
        if not isinstance(rows, list):
            raise metrics_mod.MetricError(f"this run has no list at '{spec['path']}'")
        col = spec["column"]
        return [r[col] for r in rows if isinstance(r, dict) and isinstance(r.get(col), (int, float))]
    if kind == "record_set":
        rows = _dig(outputs, spec["path"])
        if not isinstance(rows, list):
            raise metrics_mod.MetricError(f"this run has no list at '{spec['path']}'")
        keys = spec["keys"]
        return [tuple(r.get(k) for k in keys) for r in rows if isinstance(r, dict)]
    raise BenchmarkError(f"unknown way of reading a quantity: '{kind}'")


def read_reference(case: Case, bench: Benchmark, runs: dict[str, dict]):
    """The reference value for a case, and the record of where it came from.

    For a closed form the adapters evaluate it themselves. That is only usable as a shared ground
    truth if every model evaluated the same one, so that is checked here rather than assumed.
    """
    spec = case.reference
    kind = spec.get("kind", bench.reference_kind)
    if kind == "none" or not spec:
        return None, {"kind": "none", "description": REFERENCE_KINDS["none"]}
    if kind in ("literal", "measured", "constructed"):
        value = spec["value"]
        if spec.get("repeat_to_match"):
            value = [value]
        return value, {"kind": bench.reference_kind, "value": spec["value"],
                       "description": REFERENCE_KINDS[bench.reference_kind],
                       "source": spec.get("source") or bench.source}
    if kind == "from_output":
        path = spec["path"]
        seen = {}
        for mid, run in runs.items():
            v = _dig(run.get("outputs") or {}, path)
            if v is None:
                raise metrics_mod.MetricError(f"{mid} did not report '{path}', so there is no reference to "
                                              "check it against")
            seen[mid] = v
        first = next(iter(seen.values()))
        for mid, v in seen.items():
            if not _same(v, first):
                raise metrics_mod.MetricError(
                    "the models did not evaluate the reference solution at the same points "
                    f"({mid} differs), so there is no shared ground truth for this case")
        return first, {"kind": "closed_form", "path": path, "description": REFERENCE_KINDS["closed_form"],
                       "source": spec.get("source") or bench.source,
                       "agreed_across_models": sorted(seen)}
    raise BenchmarkError(f"unknown reference kind '{kind}'")


def _digest(obj) -> str:
    return hashlib.sha256(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()


def _input_digest(run: dict) -> str:
    """A checksum of the scientific input a run was actually given, after normalisation.

    Two models are only being compared on the same problem if this is the same for both, so it is
    computed and checked rather than assumed. Solver settings are checksummed separately: a network
    solver's iteration count and a mesh solver's refinement are different knobs on the same problem,
    so a difference there is reported but does not mean the two answered different questions.
    """
    return _digest(run.get("inputs") or {})


def _setting_digest(run: dict) -> str:
    return _digest(run.get("params") or {})


def _same(a, b, tol: float = 1e-9) -> bool:
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(_same(x, y, tol) for x, y in zip(a, b))
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return abs(a - b) <= tol * max(1.0, abs(a), abs(b))
    return a == b


def _broadcast(ref, pred):
    """A single reference value stands for every point of a prediction that is a series."""
    if isinstance(pred, list) and not isinstance(ref, list):
        return [ref] * len(pred)
    return ref


# --------------------------------------------------------------------------- the report


def evaluate(bench: Benchmark, job: dict, index: dict) -> dict:
    """Turn a finished benchmark job into the report a researcher reads."""
    steps = job.get("steps") or {}
    model_ids, case_ids = [], []
    for sid, ref in index.items():
        if ref["model_id"] not in model_ids:
            model_ids.append(ref["model_id"])
        if ref["case"] not in case_ids:
            case_ids.append(ref["case"])

    reg = get_registry()
    models = []
    for mid in model_ids:
        m = reg.get(mid)
        runtimes = [(steps.get(sid) or {}).get("run", {}).get("timing", {}).get("total_s")
                    for sid, ref in index.items() if ref["model_id"] == mid]
        runtimes = [t for t in runtimes if isinstance(t, (int, float))]
        done = [sid for sid, ref in index.items() if ref["model_id"] == mid
                and (steps.get(sid) or {}).get("status") in ("succeeded", "reused")]
        models.append({
            "id": mid, "name": m.name, "version": m.version, "environment": m.execution.get("env"),
            "package_versions": next((s["run"]["versions"] for sid, s in steps.items()
                                      if index.get(sid, {}).get("model_id") == mid and s.get("run")), {}),
            "reference_level": m.comparison_group.get("reference_dft", "unspecified"),
            "limitations": m.limitations,
            "cases_completed": len(done), "cases_attempted": sum(1 for r in index.values() if r["model_id"] == mid),
            "runtime_s": {"total": round(sum(runtimes), 3) if runtimes else None,
                          "mean": round(sum(runtimes) / len(runtimes), 3) if runtimes else None,
                          "note": "Wall-clock time in this deployment on CPU. A faster model is not a "
                                  "better one; this is here so cost can be weighed, and it is never scored."},
        })

    cases_out = []
    # errors are only ever averaged within one unit: a mean over an angstrom and a degree is a
    # number with no meaning, and the whole point of this report is not to produce one
    per_model_errors: dict[tuple[str, str], list[float]] = {}
    for case_id in case_ids:
        case = bench.case(case_id)
        runs = {}
        for sid, ref in index.items():
            if ref["case"] != case_id:
                continue
            st = steps.get(sid) or {}
            if st.get("status") in ("succeeded", "reused") and st.get("run", {}).get("ok"):
                runs[ref["model_id"]] = st["run"]
        digests = {mid: _input_digest(run) for mid, run in runs.items()}
        shared = len(set(digests.values())) <= 1
        settings = {mid: _setting_digest(run) for mid, run in runs.items()}
        same_settings = len(set(settings.values())) <= 1
        entry = {"case": case_id, "description": case.description, "quantity": case.quantity,
                 "inputs_identical_across_models": shared,
                 "input_digest": next(iter(digests.values()), None) if shared else None,
                 "input_digests": digests,
                 "settings_identical_across_models": same_settings,
                 "settings_per_model": {mid: run.get("params") or {} for mid, run in runs.items()}
                                       if not same_settings else {},
                 "unit": case.unit, "note": case.note, "inputs": case.inputs, "params": case.params,
                 "predictions": [], "accuracy": [], "differences": [], "reference": None, "problems": []}
        for sid, ref in index.items():
            if ref["case"] != case_id:
                continue
            st = steps.get(sid) or {}
            if ref["model_id"] not in runs:
                entry["problems"].append({"model_id": ref["model_id"], "step": sid,
                                          "message": (st.get("error") or {}).get("message", "this model did not "
                                                                                 "produce a result for this case")})

        if not shared:
            entry["problems"].append({"message": "The models did not run on the same input after "
                                      "normalisation, so their numbers are not on the same footing: "
                                      + ", ".join(f"{m} -> {d[:8]}" for m, d in sorted(digests.items()))})
        if not same_settings:
            entry["problems"].append({"severity": "note",
                                      "message": ("The models solved the same problem with different solver "
                                                  "settings, which is sometimes unavoidable because they expose "
                                                  "different knobs. The settings each one used are recorded with "
                                                  "the case.")})
        predicted: dict[str, object] = {}
        for mid, run in runs.items():
            try:
                predicted[mid] = read_quantity(case.prediction, run.get("outputs") or {})
            except metrics_mod.MetricError as e:
                entry["problems"].append({"model_id": mid, "message": str(e)})
        entry["predictions"] = [{"model_id": mid, "value": v, "runtime_s": runs[mid].get("timing", {}).get("total_s"),
                                 "step": next(s for s, r in index.items() if r["case"] == case_id and r["model_id"] == mid)}
                                for mid, v in predicted.items()]

        if bench.reference_kind != "none" and predicted:
            try:
                reference, provenance = read_reference(case, bench, runs)
            except metrics_mod.MetricError as e:
                reference, provenance = None, None
                entry["problems"].append({"message": str(e)})
            if reference is not None:
                entry["reference"] = {"value": reference, **provenance}
                for mid, pred in predicted.items():
                    row = {"model_id": mid, "results": []}
                    for metric_id in bench.metrics:
                        row["results"].append(metrics_mod.compute(metric_id, pred, _broadcast(reference, pred),
                                                                  case.unit))
                    err = next((r["value"] for r in row["results"] if r["metric"] == "mae" and r.get("ok")), None)
                    if err is not None:
                        per_model_errors.setdefault((mid, case.unit), []).append(err)
                    entry["accuracy"].append(row)

        pairs = sorted(predicted)
        for i, a in enumerate(pairs):
            for b in pairs[i + 1:]:
                row = {"models": [a, b], "results": []}
                for metric_id in bench.difference_metrics:
                    row["results"].append(metrics_mod.compute(metric_id, predicted[a], predicted[b], case.unit))
                if row["results"]:
                    entry["differences"].append(row)

        # the existing comparison engine, for the comparable fields of the task itself
        results = [RunResult(**{k: v for k, v in run.items() if k in RunResult.__dataclass_fields__})
                   for run in runs.values()]
        if len(results) > 1:
            entry["field_comparison"] = compare(bench.task, results)
        cases_out.append(entry)

    summary = []
    if bench.reference_kind != "none":
        for (mid, unit), errs in sorted(per_model_errors.items()):
            summary.append({
                "model_id": mid, "unit": unit,
                "cases_with_a_reference": len(errs),
                "mean_absolute_error": sum(errs) / len(errs) if errs else None,
                "worst_case_absolute_error": max(errs) if errs else None,
                "note": f"Averaged over the {len(errs)} case"
                        f"{'s' if len(errs) != 1 else ''} measured in {unit or 'these units'}. "
                        "Cases in other units are summarised separately, because a mean over unlike "
                        "quantities would mean nothing.",
            })

    notes = [
        "Accuracy here is distance from the reference described above, which does not come from any "
        "model in this comparison.",
        "Agreement between two models is not evidence that either is right: models trained on "
        "overlapping data make correlated errors.",
        "No overall score is given. A model that is better on one quantity can be worse on another, "
        "and adding unlike numbers together would hide that.",
    ]
    if bench.reference_kind == "none":
        notes.insert(0, bench.no_ground_truth_reason)
    if len({m["reference_level"] for m in models}) > 1:
        notes.append("These models were fitted against different reference levels of theory ("
                     + ", ".join(sorted({m["reference_level"] for m in models}))
                     + "), so absolute values sit on different scales even where the units match.")
    return {"benchmark": bench.to_dict(), "models": models, "cases": cases_out,
            "summary": summary,
            "summary_note": ("The summary averages the mean absolute error over the cases that share a "
                             "unit. Cases whose metric is not an error in a unit -- a precision and "
                             "recall, for instance -- are not in it; read those per case."
                             if summary else
                             "No summary row is given: this benchmark's metrics do not average into one "
                             "error per model. Read the per-case results."),
            "notes": notes + bench.limitations,
            "metric_definitions": [metrics_mod.METRICS[m].to_dict()
                                   for m in bench.metrics + bench.difference_metrics
                                   if m in metrics_mod.METRICS]}
