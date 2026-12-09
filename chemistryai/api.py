"""ChemistryAI HTTP API (FastAPI)."""
from __future__ import annotations

import os

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from . import __version__
from .comparison import compare, run_and_compare
from .discovery import recommend
from .registry import EVIDENCE, STATUSES, get_registry
from .runner import get_runner
from .tasks import CATEGORIES, TASKS

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
WEB = os.path.join(ROOT, "web")

app = FastAPI(title="ChemistryAI", version=__version__,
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


class QueryRequest(BaseModel):
    query: str
    limit: int = 8
    only_runnable: bool = False


@app.get("/api/health")
def health():
    reg, runner = get_registry(), get_runner()
    return {"status": "ok", "version": __version__, "registry": reg.stats(), "environments": runner.available_envs()}


@app.get("/api/meta")
def meta():
    reg = get_registry()
    models = reg.all()
    return {
        "version": __version__,
        "stats": reg.stats(),
        "statuses": STATUSES,
        "evidence_classes": EVIDENCE,
        "categories": CATEGORIES,
        "tasks": [{"id": t.id, "name": t.name, "category": t.category, "description": t.description,
                   "input_schema": t.input_schema, "output_description": t.output_description,
                   "comparison_caveat": t.comparison_caveat,
                   "n_models": len(reg.for_task(t.id)), "n_executable": len(reg.executable_for_task(t.id))}
                  for t in TASKS.values()],
        "input_types": sorted({i for m in models for i in m.inputs}),
        "domains": sorted({d for m in models for d in m.domain}),
        "licenses": sorted({(m.license.get("spdx") or "unspecified") for m in models}),
    }


@app.get("/api/models")
def list_models(task: str | None = None, category: str | None = None, status: str | None = None,
                input_type: str | None = None, domain: str | None = None, runnable: bool | None = None,
                license_type: str | None = None, text: str | None = None):
    reg = get_registry()
    ms = reg.filter(task=task, category=category, status=status, input_type=input_type,
                    domain=domain, runnable=runnable, license_type=license_type, text=text)
    return {"count": len(ms), "models": [_summary(m) for m in ms]}


def _summary(m):
    return {"id": m.id, "name": m.name, "version": m.version, "category": m.category, "status": m.status,
            "runnable": m.runnable, "tasks": m.tasks, "executable_tasks": m.execution.get("tasks", []),
            "description": m.description, "inputs": m.inputs, "outputs": m.outputs, "domain": m.domain,
            "license": m.license.get("spdx"), "paper_year": m.paper.get("year"),
            "paper_url": m.paper.get("url"), "repo": m.code.get("repo"),
            "n_benchmarks": len(m.benchmarks), "pretrained": m.weights.get("pretrained"),
            "status_detail": m.status_detail}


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
    return recommend(req.query, limit=req.limit, only_runnable=req.only_runnable)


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


@app.post("/api/compare")
def compare_models(req: CompareRequest):
    if req.task not in TASKS:
        raise HTTPException(400, f"unknown task '{req.task}'")
    if not 1 <= len(req.model_ids) <= 6:
        raise HTTPException(400, "choose between 1 and 6 models to compare")
    return run_and_compare(req.model_ids, req.task, req.inputs, req.params)


@app.get("/api/tasks/{task_id}")
def task_detail(task_id: str):
    if task_id not in TASKS:
        raise HTTPException(404, f"unknown task '{task_id}'")
    t, reg = TASKS[task_id], get_registry()
    return {"id": t.id, "name": t.name, "category": t.category, "description": t.description,
            "input_schema": t.input_schema, "output_description": t.output_description,
            "comparable_fields": [c.__dict__ for c in t.comparable],
            "comparison_caveat": t.comparison_caveat,
            "models": [_summary(m) for m in reg.for_task(task_id)],
            "executable": [m.id for m in reg.executable_for_task(task_id)]}


@app.get("/api/examples")
def examples():
    """Ready-made inputs so the demo can be driven without hunting for a structure."""
    ex = {}
    d = os.path.join(ROOT, "examples")
    for fn in sorted(os.listdir(d)):
        if fn.endswith((".cif", ".xyz")):
            with open(os.path.join(d, fn)) as fh:
                ex[fn] = fh.read()
    return {"structures": ex, "smiles": {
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
