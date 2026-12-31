"""ChemistryAI HTTP API (FastAPI)."""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException, UploadFile
from fastapi import File as FileParam
from fastapi import Form
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .agent import add_upload, get_store, handle_message
from . import benchmarks as bench_mod
from . import dataflow
from . import inputs as inputs_mod
from . import metrics as metrics_mod
from . import provision
from . import workflows as wf_mod
from .comparison import compare, run_and_compare
from .discovery import get_ontology, recommend
from .guidance import parked_alternatives
from .jobs import JobRejected, get_jobs
from .llm import llm_status
from .registry import PENDING_STATUS, STATUSES, get_registry
from .runner import get_runner
from .tasks import CATEGORIES, DISCIPLINES, TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")

app = FastAPI(title="SciCore", version=__version__,
              description="A unified, queryable registry and execution layer for computational chemistry and materials models.")


class RunRequest(BaseModel):
    model_id: str
    task: str
    inputs: dict = Field(default_factory=dict)
    params: dict = Field(default_factory=dict)


class CompareRequest(BaseModel):
    model_ids: list[str]
    task: str
    inputs: dict = Field(default_factory=dict)
    params: dict = Field(default_factory=dict)


class JobRequest(BaseModel):
    task: str
    model_ids: list[str]
    inputs: dict = Field(default_factory=dict)
    params: dict = Field(default_factory=dict)


class PreflightRequest(BaseModel):
    task: str
    inputs: dict = Field(default_factory=dict)
    params: dict = Field(default_factory=dict)


class QueryRequest(BaseModel):
    query: str
    limit: int = 8
    only_runnable: bool = False
    use_llm: bool | None = None


class ChatRequest(BaseModel):
    message: str
    session_id: str | None = None
    confirm: bool | None = None
    use_llm: bool | None = None


@app.get("/api/health")
def health():
    reg, runner = get_registry(), get_runner()
    return {"status": "ok", "version": __version__, "registry": reg.stats(),
            "environments": runner.available_envs(), "assistant": llm_status()}


@app.get("/api/meta")
def meta():
    reg = get_registry()
    models = reg.all()
    return {
        "version": __version__,
        "stats": reg.stats(),
        "statuses": STATUSES,
        "disciplines": [{"id": d, "description": desc,
                         "stats": reg.stats()["by_discipline"].get(d, {}),
                         "categories": sorted({t.category for t in TASKS.values() if t.discipline == d})}
                        for d, desc in DISCIPLINES.items()],
        "pending_status": PENDING_STATUS,
        "assistant": llm_status(),
        "concepts": [{"id": c.id, "label": c.label, "tasks": c.tasks, "unavailable": bool(c.gap)}
                     for c in get_ontology().concepts],
        "pending_models": [{"id": p["id"], "name": p["name"], "tasks": p.get("tasks", []),
                            "why": p.get("status_detail", ""), "paper": p.get("paper", {}),
                            "code": p.get("code", {}), "category": p.get("category", ""),
                            "discipline": _pending_discipline(p),
                            "alternatives": parked_alternatives(p)} for p in reg.pending],
        "categories": CATEGORIES,
        "tasks": [{"id": t.id, "name": t.name, "category": t.category, "discipline": t.discipline,
                   "description": t.description,
                   "input_schema": t.input_schema, "output_description": t.output_description,
                   "comparison_caveat": t.comparison_caveat,
                   "n_models": len(reg.for_task(t.id)), "n_executable": len(reg.executable_for_task(t.id))}
                  for t in TASKS.values()],
        "input_types": sorted({i for m in models for i in m.inputs}),
        "domains": sorted({d for m in models for d in m.domain}),
        "licenses": sorted({(m.license.get("spdx") or "unspecified") for m in models}),
    }


def _pending_discipline(p: dict) -> str:
    """A parked record's discipline: declared, else derived from the tasks it would serve."""
    if p.get("discipline"):
        return p["discipline"] if isinstance(p["discipline"], str) else p["discipline"][0]
    for t in p.get("tasks", []):
        if t in TASKS:
            return TASKS[t].discipline
    return "chemistry"


@app.get("/api/models")
def list_models(task: str | None = None, category: str | None = None, status: str | None = None,
                discipline: str | None = None, input_type: str | None = None, domain: str | None = None,
                runnable: bool | None = None, license_type: str | None = None, text: str | None = None):
    reg = get_registry()
    if discipline and discipline not in DISCIPLINES:
        raise HTTPException(400, f"unknown discipline '{discipline}'; use one of {sorted(DISCIPLINES)}")
    ms = reg.filter(task=task, category=category, status=status, discipline=discipline, input_type=input_type,
                    domain=domain, runnable=runnable, license_type=license_type, text=text)
    return {"count": len(ms), "models": [_summary(m) for m in ms]}


def _summary(m):
    return {"id": m.id, "name": m.name, "version": m.version, "category": m.category,
            "discipline": m.discipline, "disciplines": m.disciplines, "status": m.status,
            "runnable": m.runnable, "tasks": m.tasks, "executable_tasks": m.execution.get("tasks", []),
            "description": m.description, "inputs": m.inputs, "outputs": m.outputs, "domain": m.domain,
            "license": m.license.get("spdx"), "paper_year": m.paper.get("year"),
            "paper_url": m.paper.get("url"), "repo": m.code.get("repo"),
            "n_benchmarks": len(m.benchmarks), "pretrained": m.weights.get("pretrained"),
            "status_detail": m.status_detail, "limitations": m.limitations, "is_tool": m.is_tool,
            "scope": m.raw.get("scope") or {}, "audit": m.audit,
            "environment": m.execution.get("env"), "readiness": provision.readiness(m),
            "task_names": [TASKS[t].name for t in m.tasks if t in TASKS],
            "output_description": [TASKS[t].output_description for t in m.tasks if t in TASKS][:1]}


@app.get("/api/models/{model_id}")
def get_model(model_id: str):
    reg = get_registry()
    try:
        m = reg.get(model_id)
    except KeyError:
        raise HTTPException(404, f"unknown model '{model_id}'") from None
    d = m.to_dict()
    d["task_details"] = [{"id": t, "name": TASKS[t].name, "category": TASKS[t].category,
                          "input_schema": TASKS[t].input_schema,
                          "executable_here": m.runnable and t in m.execution.get("tasks", [])} for t in m.tasks]
    d["alternatives"] = [_summary(x) for t in m.tasks for x in reg.for_task(t) if x.id != m.id][:12]
    return d


@app.post("/api/query")
def query(req: QueryRequest):
    return recommend(req.query, limit=req.limit, only_runnable=req.only_runnable, use_llm=req.use_llm)


# ----------------------------------------------------------------- conversational workspace
@app.post("/api/chat")
def chat(req: ChatRequest):
    store = get_store()
    try:
        session = store.get(req.session_id) if req.session_id else store.create()
    except KeyError:
        raise HTTPException(404, f"unknown session '{req.session_id}'") from None
    if not req.message.strip():
        raise HTTPException(400, "message is empty")
    return handle_message(session, req.message, confirm=req.confirm, use_llm=req.use_llm)


@app.get("/api/sessions")
def list_sessions():
    return {"sessions": get_store().list()}


@app.get("/api/sessions/{session_id}")
def get_session(session_id: str):
    try:
        return get_store().get(session_id).to_dict()
    except KeyError:
        raise HTTPException(404, f"unknown session '{session_id}'") from None


@app.post("/api/sessions")
def new_session():
    return get_store().create().to_dict()


@app.delete("/api/sessions/{session_id}")
def delete_session(session_id: str):
    get_store().delete(session_id)
    return {"deleted": session_id}


@app.post("/api/sessions/{session_id}/upload")
async def upload(session_id: str, file: UploadFile = FileParam(...)):
    try:
        session = get_store().get(session_id)
    except KeyError:
        raise HTTPException(404, f"unknown session '{session_id}'") from None
    raw = await file.read()
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError:
        raise HTTPException(400, "only text structure files are accepted (CIF, XYZ, POSCAR, PDB, SMILES)") from None
    try:
        up = add_upload(session, os.path.basename(file.filename or "upload"), text)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    session.persist()
    return {"session_id": session.id, "upload": up.to_dict()}


@app.post("/api/sessions/{session_id}/paste")
def paste(session_id: str, name: str = Form(...), text: str = Form(...)):
    try:
        session = get_store().get(session_id)
    except KeyError:
        raise HTTPException(404, f"unknown session '{session_id}'") from None
    try:
        up = add_upload(session, name, text)
    except ValueError as e:
        raise HTTPException(400, str(e)) from None
    session.persist()
    return {"session_id": session.id, "upload": up.to_dict()}


@app.post("/api/run")
def run(req: RunRequest):
    if req.task not in TASKS:
        raise HTTPException(400, f"unknown task '{req.task}'")
    try:
        get_registry().get(req.model_id)
    except KeyError:
        raise HTTPException(404, f"unknown model '{req.model_id}'") from None
    res = get_runner().run(req.model_id, req.task, req.inputs, req.params)
    return JSONResponse(res.to_dict(), status_code=200 if res.ok else 422)


@app.get("/api/readiness")
def readiness():
    """Which models this server can run right now, and what an administrator would do for the rest."""
    return provision.report()


@app.post("/api/preflight")
def preflight(req: PreflightRequest):
    """Check a form before submitting it: every wrong field at once, and what each file was recognised as."""
    if req.task not in TASKS:
        raise HTTPException(400, f"unknown task '{req.task}'")
    detected = {k: info for k, v in {**req.inputs, **req.params}.items()
                if isinstance(v, str) and v.strip() and (info := inputs_mod.detect(k, v))}
    try:
        inputs_mod.prepare(req.task, req.inputs, req.params)
    except inputs_mod.InputProblem as e:
        return {"ok": False, "fields": e.fields, "detected": detected}
    return {"ok": True, "fields": {}, "detected": detected}


@app.post("/api/jobs", status_code=202)
def submit_job(req: JobRequest):
    """Queue a run (one model) or a comparison (several). Poll GET /api/jobs/{id} for the outcome."""
    try:
        return get_jobs().submit(req.task, req.model_ids, req.inputs, req.params)
    except JobRejected as e:
        return JSONResponse(e.detail, status_code=e.status)


@app.get("/api/jobs/{job_id}")
def job_status(job_id: str):
    v = get_jobs().view(job_id)
    if v is None:
        raise HTTPException(404, "No such job. Results are kept for a limited time.")
    return v


@app.get("/api/jobs/{job_id}/files/{name}")
def job_file(job_id: str, name: str):
    path = get_jobs().file_path(job_id, name)
    if path is None:
        raise HTTPException(404, "No such file for this job.")
    return FileResponse(path, filename=name)


# ----------------------------------------------------------------- workflows
class WorkflowRunRequest(BaseModel):
    workflow: dict | None = None
    workflow_id: str | None = None
    overrides: dict = Field(default_factory=dict)


class WorkflowSaveRequest(BaseModel):
    workflow: dict


def _workflow_from(req: WorkflowRunRequest | WorkflowSaveRequest):
    doc = getattr(req, "workflow", None)
    if doc:
        try:
            return wf_mod.parse(doc, source="inline")
        except wf_mod.WorkflowError as e:
            raise HTTPException(400, str(e)) from None
    wid = getattr(req, "workflow_id", None)
    if not wid:
        raise HTTPException(400, "give either a 'workflow' definition or a 'workflow_id'")
    try:
        return wf_mod.get_store().get(wid)
    except KeyError:
        raise HTTPException(404, f"unknown workflow '{wid}'") from None


@app.get("/api/workflows")
def list_workflows():
    """The workflows this deployment ships with, and the ones saved here, each already validated."""
    store = wf_mod.get_store()
    out = []
    for w in store.all():
        report = wf_mod.validate(w)
        out.append({**w.to_dict(), "runnable": report["ok"],
                    "problems": report["general"] + [p for s in report["steps"] for p in s["problems"]],
                    "order": report["order"]})
    return {"count": len(out), "workflows": out}


@app.get("/api/workflows/compatibility")
def workflow_compatibility(task: str | None = None, after: str | None = None):
    """Which outputs can feed which inputs, and why a connection is refused when it is.

    `after=<task id>` answers the question the builder asks: what can come next?
    """
    if after and after not in TASKS:
        raise HTTPException(404, f"unknown task '{after}'")
    if task and task not in TASKS:
        raise HTTPException(404, f"unknown task '{task}'")
    if after:
        return {"after": after, "next": dataflow.next_steps(after)}
    g = dataflow.graph()
    if task:
        return {"kinds": g["kinds"], "converters": g["converters"], "refusals": g["refusals"],
                "tasks": {task: g["tasks"][task]}}
    return g


@app.post("/api/workflows/validate")
def validate_workflow(req: WorkflowSaveRequest):
    """Check a definition without running it: every problem at once, and every hand-over it allows."""
    return wf_mod.validate(_workflow_from(req))


@app.post("/api/workflows", status_code=201)
def save_workflow(req: WorkflowSaveRequest):
    wf = _workflow_from(req)
    report = wf_mod.validate(wf)
    try:
        wf_mod.get_store().save(wf)
    except wf_mod.WorkflowError as e:
        raise HTTPException(409, str(e)) from None
    return {**wf.to_dict(), "runnable": report["ok"], "validation": report}


@app.delete("/api/workflows/{workflow_id}")
def delete_workflow(workflow_id: str):
    if not wf_mod.get_store().delete(workflow_id):
        raise HTTPException(404, f"no saved workflow '{workflow_id}'")
    return {"deleted": workflow_id}


@app.post("/api/workflows/run", status_code=202)
def run_workflow(req: WorkflowRunRequest):
    """Queue a workflow. Poll GET /api/jobs/{id} for per-step and overall status."""
    wf = _workflow_from(req)
    try:
        return get_jobs().submit_workflow(wf, req.overrides)
    except JobRejected as e:
        return JSONResponse(e.detail, status_code=e.status)


@app.post("/api/jobs/{job_id}/rerun", status_code=202)
def rerun_workflow(job_id: str, req: WorkflowRunRequest | None = None):
    """Run a workflow job again, keeping the steps that already succeeded and are unchanged."""
    try:
        return get_jobs().rerun_workflow(job_id, (req.overrides if req else None))
    except JobRejected as e:
        return JSONResponse(e.detail, status_code=e.status)


# ----------------------------------------------------------------- reproducibility
class ReproduceRequest(BaseModel):
    acknowledge_differences: bool = False


@app.get("/api/jobs/{job_id}/provenance")
def job_provenance(job_id: str):
    """Everything recorded about an execution: model, checkpoint, checksums, versions, machine."""
    man = get_jobs().provenance(job_id)
    if man is None:
        raise HTTPException(404, "No such job. Results are kept for a limited time.")
    return man


@app.get("/api/jobs/{job_id}/reproducibility")
def job_reproducibility(job_id: str):
    """Whether this execution can be run again here, and what differs if it can't be run as recorded."""
    state = get_jobs().reproducibility(job_id)
    if state is None:
        raise HTTPException(404, "No such job. Results are kept for a limited time.")
    return state


@app.post("/api/jobs/{job_id}/reproduce", status_code=202)
def reproduce_job(job_id: str, req: ReproduceRequest | None = None):
    """Run a recorded execution again from its own record, as a new run linked to the original."""
    try:
        return get_jobs().reproduce(job_id, bool(req.acknowledge_differences) if req else False)
    except JobRejected as e:
        return JSONResponse(e.detail, status_code=e.status)


# ----------------------------------------------------------------- benchmarks
class BenchmarkRunRequest(BaseModel):
    benchmark_id: str
    model_ids: list[str] = Field(default_factory=list)
    cases: list[str] | None = None


@app.get("/api/benchmarks")
def list_benchmarks(discipline: str | None = None):
    """The benchmarks this deployment ships with, and which models can be compared on each."""
    out = []
    for b in bench_mod.load_all():
        if discipline and b.discipline != discipline:
            continue
        out.append({**b.to_dict(), "eligible_models": bench_mod.eligible_models(b)})
    return {"count": len(out), "benchmarks": out,
            "reference_kinds": bench_mod.REFERENCE_KINDS,
            "metric_families": metrics_mod.FAMILIES}


@app.get("/api/benchmarks/metrics")
def list_metrics():
    """Every metric this deployment can compute, what it measures and when it means anything."""
    return {"families": metrics_mod.FAMILIES, "metrics": metrics_mod.catalogue()}


@app.get("/api/benchmarks/{benchmark_id}")
def get_benchmark(benchmark_id: str):
    try:
        b = bench_mod.get(benchmark_id)
    except KeyError:
        raise HTTPException(404, f"unknown benchmark '{benchmark_id}'") from None
    return {**b.to_dict(), "eligible_models": bench_mod.eligible_models(b),
            "metric_definitions": [metrics_mod.METRICS[m].to_dict()
                                   for m in b.metrics + b.difference_metrics if m in metrics_mod.METRICS]}


@app.post("/api/benchmarks/run", status_code=202)
def run_benchmark(req: BenchmarkRunRequest):
    """Run the chosen models on a benchmark. Poll GET /api/jobs/{id}; the report is in result.benchmark."""
    try:
        b = bench_mod.get(req.benchmark_id)
    except KeyError:
        raise HTTPException(404, f"unknown benchmark '{req.benchmark_id}'") from None
    try:
        wf, index = bench_mod.build_workflow(b, req.model_ids, req.cases)
    except (bench_mod.BenchmarkError, wf_mod.WorkflowError) as e:
        return JSONResponse({"message": str(e), "kind": "invalid_comparison"}, status_code=422)
    spec = {"benchmark_id": b.id, "model_ids": req.model_ids, "cases": req.cases, "index": index}
    try:
        return get_jobs().submit_workflow(wf, benchmark=spec)
    except JobRejected as e:
        return JSONResponse(e.detail, status_code=e.status)


@app.post("/api/compare")
def compare_models(req: CompareRequest):
    if req.task not in TASKS:
        raise HTTPException(400, f"unknown task '{req.task}'")
    if not 1 <= len(req.model_ids) <= 6:
        raise HTTPException(400, "choose between 1 and 6 models to compare")
    return run_and_compare(req.model_ids, req.task, req.inputs, req.params)


@app.get("/api/audit")
def audit():
    """The Phase 2 model audit: every check, per model, with its reference."""
    path = os.path.join(ROOT, "registry", "verification", "audit.json")
    if not os.path.exists(path):
        raise HTTPException(404, "no audit report; run scripts/audit_models.py")
    return FileResponse(path, media_type="application/json")


@app.get("/api/tasks/{task_id}")
def task_detail(task_id: str):
    if task_id not in TASKS:
        raise HTTPException(404, f"unknown task '{task_id}'")
    t, reg = TASKS[task_id], get_registry()
    return {"id": t.id, "name": t.name, "category": t.category, "discipline": t.discipline,
            "description": t.description,
            "input_schema": t.input_schema, "output_description": t.output_description,
            "provide_one_of": inputs_mod.provide_one_of(t.id),
            "publishes": [p.to_dict() for p in dataflow.ports_for(task_id)],
            "accepts_from_other_steps": [s.to_dict() for s in dataflow.sinks(task_id)],
            "comparable_fields": [c.__dict__ for c in t.comparable],
            "comparison_caveat": t.comparison_caveat,
            "models": [_summary(m) for m in reg.for_task(task_id)],
            "executable": [m.id for m in reg.executable_for_task(task_id)],
            "reference_runtime": {m.id: rt for m in reg.executable_for_task(task_id)
                                  if (rt := provision.reference_runtimes().get((m.id, task_id)))}}


@app.get("/api/examples")
def examples():
    """Ready-made inputs so the demo can be driven without hunting for a structure."""
    ex, bio = {}, {}
    d = os.path.join(ROOT, "examples")
    for fn in sorted(os.listdir(d)):
        path = os.path.join(d, fn)
        if fn.endswith((".cif", ".xyz")):
            with open(path) as fh:
                ex[fn] = fh.read()
        elif fn.endswith((".pdb", ".fasta", ".msh", ".xml")):
            with open(path) as fh:
                bio[fn] = fh.read()
    return {"structures": ex, "biological": bio, "smiles": {
        "ethanol": "CCO", "aspirin": "CC(=O)Oc1ccccc1C(=O)O", "caffeine": "Cn1cnc2c1c(=O)n(C)c(=O)n2C",
        "benzene": "c1ccccc1", "paracetamol": "CC(=O)Nc1ccc(O)cc1", "imatinib fragment": "Cc1ccc(Nc2nccc(-c3cccnc3)n2)cc1"},
        "reactions": {"thioether formation (RXNMapper example)":
                      "CC(C)S.CN(C)C=O.Fc1cccnc1F.O=C([O-])[O-].[K+].[K+]>>CC(C)Sc1ncccc1F",
                      "esterification": "CCO.CC(=O)O>>CCOC(C)=O"}}


if os.path.isdir(WEB):
    app.mount("/static", StaticFiles(directory=WEB), name="static")

    @app.get("/")
    def index():
        return FileResponse(os.path.join(WEB, "index.html"))
