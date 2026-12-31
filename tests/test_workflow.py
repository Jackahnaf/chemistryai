"""The researcher's workflow, end to end, through the HTTP API the website uses.

Discover a model by objective, read what it needs, check an input, submit a job, watch its status,
read the result and download the files. Models really execute: the physics and biology cases run
their real solvers, the chemistry case runs RDKit. A case skips only when the environment it needs
is not built on the machine running the tests.

Three tests simulate something that cannot be produced on demand (a model environment that is not
installed, a server restart), and say so in their docstrings. No test replaces a model's output.
"""
import json
import os
import re
import sys
import time

import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai import inputs as inputs_mod  # noqa: E402
from chemistryai import jobs as jobs_mod  # noqa: E402
from chemistryai import provision, runner as runner_mod  # noqa: E402
from chemistryai.agent import sniff_upload_format  # noqa: E402
from chemistryai.api import app  # noqa: E402
from chemistryai.registry import get_registry  # noqa: E402
from chemistryai.runner import env_available  # noqa: E402

HELIX = open(os.path.join(ROOT, "examples", "ideal_helix_20.pdb")).read()
ORF = open(os.path.join(ROOT, "examples", "example_orf.fasta")).read()
MPNN_WEIGHTS = os.path.join(ROOT, "weights", "proteinmpnn", "vanilla", "v_48_020.pt")

needs_physics = pytest.mark.skipif(not env_available("physics"), reason="'physics' environment not built")
needs_bio = pytest.mark.skipif(not env_available("bio"), reason="'bio' environment not built")
needs_chem = pytest.mark.skipif(not env_available("chem"), reason="'chem' environment not built")
needs_mpnn = pytest.mark.skipif(not (env_available("torchsci") and os.path.exists(MPNN_WEIGHTS)),
                                reason="ProteinMPNN environment or weights missing")
needs_torch = pytest.mark.skipif(not env_available("torchsci"), reason="'torchsci' environment not built")


@pytest.fixture
def manager(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMISTRYAI_CACHE", str(tmp_path / "cache"))
    mgr = jobs_mod.JobManager(root=str(tmp_path / "jobs"), max_running=2, max_queued=2, ttl_days=14)
    monkeypatch.setattr(jobs_mod, "_manager", mgr)
    yield mgr
    mgr.shutdown()


@pytest.fixture
def client(manager):
    return TestClient(app)


def wait(client, job_id, timeout=180):
    end = time.time() + timeout
    while time.time() < end:
        v = client.get(f"/api/jobs/{job_id}").json()
        if v["status"] in ("succeeded", "failed"):
            return v
        time.sleep(0.15)
    raise AssertionError(f"job {job_id} did not finish: {v}")


def submit(client, task, models, inputs=None, params=None):
    r = client.post("/api/jobs", json={"task": task, "model_ids": models, "inputs": inputs or {}, "params": params or {}})
    return r


def download(client, job, name):
    r = client.get(f"/api/jobs/{job['id']}/files/{name}")
    assert r.status_code == 200, (name, r.status_code)
    return r.content


# =========================================================================== discover -> run -> results
@needs_physics
def test_physics_researcher_workflow_from_objective_to_downloaded_csv(client):
    # 1. Discover by scientific objective, not model name
    q = client.post("/api/query", json={"query": "solve the poisson equation on a domain"}).json()
    rec = next(r for r in q["recommendations"] if r["model_id"] == "scikit-fem")
    assert rec["runnable_here"] and rec["task"] == "physics.pde_solve"

    # 2. Select: capabilities, requirements, availability and a measured reference runtime
    detail = client.get(f"/api/tasks/{rec['task']}").json()
    assert "scikit-fem" in detail["executable"]
    model = next(m for m in detail["models"] if m["id"] == "scikit-fem")
    assert model["readiness"]["ready"] and model["limitations"]
    assert detail["reference_runtime"]["scikit-fem"]["seconds"] is not None
    assert detail["input_schema"]["problem"]["required"]

    # 3. Configure: the server checks the form before anything runs
    pre = client.post("/api/preflight", json={"task": rec["task"], "inputs": {"problem": "poisson_1d"},
                                              "params": {"resolution": "21"}}).json()
    assert pre["ok"], pre

    # 4. Execute through the job queue; status is real
    r = submit(client, rec["task"], ["scikit-fem"], {"problem": "poisson_1d"}, {"resolution": "21"})
    assert r.status_code == 202
    first = r.json()
    assert first["status"] in ("queued", "running", "succeeded") and first["id"]
    job = wait(client, first["id"])

    # 5. Results: numbers, units, timings, files
    assert job["status"] == "succeeded", job["error"]
    out = job["result"]["outputs"]
    assert out["l2_error"]["value"] < 1e-6 and len(out["solution"]["value"]) == 21
    assert job["running_s"] >= 0 and job["started_at"] and job["finished_at"]
    names = {f["name"] for f in job["files"]}
    assert {"result.json", "summary.txt", "series.csv"} <= names
    rows = download(client, job, "series.csv").decode().strip().splitlines()
    assert len(rows) == 22 and rows[0].startswith("solution")
    assert "l2_error" in download(client, job, "summary.txt").decode()
    assert json.loads(download(client, job, "result.json"))["model_id"] == "scikit-fem"


@needs_bio
def test_biology_fasta_upload_is_recognised_then_run(client):
    pre = client.post("/api/preflight", json={"task": "bio.sequence_analysis", "inputs": {"sequence": ORF}}).json()
    assert pre["ok"] and pre["detected"]["sequence"]["format"] == "fasta"
    assert "sequence" in pre["detected"]["sequence"]["summary"]

    job = wait(client, submit(client, "bio.sequence_analysis", ["biopython-sequence"], {"sequence": ORF},
                              {"min_orf_length": "4"}).json()["id"])
    assert job["status"] == "succeeded", job["error"]
    assert job["result"]["outputs"]["n_open_reading_frames"]["value"] >= 2
    assert "open_reading_frames.csv" in {f["name"] for f in job["files"]}, "the ORF table is a downloadable CSV"


@needs_bio
def test_protein_structure_analysis_from_a_pdb_file(client):
    pre = client.post("/api/preflight", json={"task": "bio.structure_analysis", "inputs": {"structure": HELIX}}).json()
    assert pre["detected"]["structure"]["format"] == "pdb"
    assert "20" in pre["detected"]["structure"]["summary"] or "80 atoms" in pre["detected"]["structure"]["summary"]
    job = wait(client, submit(client, "bio.structure_analysis", ["biopython-structure"], {"structure": HELIX}).json()["id"])
    assert job["status"] == "succeeded", job["error"]
    assert job["result"]["outputs"]["helix_fraction"]["value"] > 0.9


@needs_chem
def test_chemistry_smiles_run(client):
    job = wait(client, submit(client, "molecule.descriptors", ["rdkit-descriptors"],
                              {"smiles": "CC(=O)Oc1ccccc1C(=O)O\r\n"}).json()["id"])
    assert job["status"] == "succeeded", job["error"]
    assert 179 < job["result"]["outputs"]["molecular_weight"]["value"] < 181, "aspirin is 180.16 g/mol"
    assert download(client, job, "depiction.svg").startswith(b"<?xml"), "the drawing is a downloadable SVG"


@needs_bio
def test_image_result_is_a_real_png_file(client):
    job = wait(client, submit(client, "bio.cell_segmentation", ["scikit-image-segmentation"],
                              {"example_image": "synthetic_nuclei"}).json()["id"])
    assert job["status"] == "succeeded", job["error"]
    png = download(client, job, "overlay.png")
    assert png[:8] == b"\x89PNG\r\n\x1a\n"
    assert "objects.csv" in {f["name"] for f in job["files"]}


@needs_mpnn
def test_designed_sequences_download_as_fasta(client):
    job = wait(client, submit(client, "bio.protein_design", ["proteinmpnn-v48-020"], {"structure": HELIX},
                              {"n_sequences": "3", "seed": "0"}).json()["id"])
    assert job["status"] == "succeeded", job["error"]
    fasta = download(client, job, "designed_sequences.fasta").decode()
    assert fasta.count(">design_") == 3 and all(len(s) == 20 for s in fasta.split("\n")[1::2] if s)


@needs_physics
@needs_torch
def test_comparison_runs_as_one_job_with_per_model_files(client):
    job = wait(client, submit(client, "physics.pde_solve", ["scikit-fem", "deepxde-pinn"], {"problem": "poisson_1d"}).json()["id"])
    assert job["kind"] == "compare" and job["status"] == "succeeded", job["error"]
    assert len(job["result"]["runs"]) == 2
    names = {f["name"] for f in job["files"]}
    assert "comparison.json" in names and "scikit-fem__summary.txt" in names and "deepxde-pinn__summary.txt" in names
    field = next(f for f in job["result"]["fields"] if f["path"] == "l2_error.value")
    assert field["comparable"] and len(field["values"]) == 2


# =========================================================================== input checking
def test_every_wrong_field_is_reported_at_once_and_nothing_is_queued(client, manager):
    r = submit(client, "bio.sequence_analysis", ["biopython-sequence"], {"sequence": ""},
               {"min_orf_length": "lots", "no_such_setting": 1})
    assert r.status_code == 422
    fields = r.json()["fields"]
    assert set(fields) == {"sequence", "min_orf_length", "no_such_setting"}
    assert "required" in fields["sequence"] and "not a number" in fields["min_orf_length"]
    assert manager._jobs == {}, "an invalid submission must not occupy the queue"


def test_a_file_of_the_wrong_kind_is_explained_in_plain_words():
    cif = "data_x\n_cell_length_a 5.0\n_cell_length_b 5.0\n"
    for task, field, value, expect in [
        ("molecule.descriptors", "smiles", cif, "not a SMILES"),
        ("bio.protein_design", "structure", "CCO", "SMILES string"),
        ("bio.sequence_analysis", "sequence", HELIX, "structure file, not a sequence"),
        ("bio.systems_simulation", "sbml", "this is not xml", "SBML"),
    ]:
        with pytest.raises(inputs_mod.InputProblem) as e:
            inputs_mod.prepare(task, {field: value}, {})
        assert expect in e.value.fields[field], (task, e.value.fields)


def test_form_values_are_coerced_to_the_types_the_task_declares():
    i, p, _ = inputs_mod.prepare("bio.sequence_analysis", {"sequence": "\ufeff>x\r\nATGC   \r\n", "molecule": "DNA"},
                                 {"min_orf_length": " 12 "})
    assert p == {"min_orf_length": 12} and isinstance(p["min_orf_length"], int)
    assert i["molecule"] == "dna", "an enum is matched without regard to case"
    assert i["sequence"] == ">x\nATGC\n", "BOM, Windows line endings and trailing blanks are removed"
    with pytest.raises(inputs_mod.InputProblem) as e:
        inputs_mod.prepare("bio.sequence_analysis", {"sequence": "ATGC"}, {"min_orf_length": "2.5"})
    assert "whole number" in e.value.fields["min_orf_length"]


def test_tasks_that_take_one_of_several_inputs_say_so(client):
    d = client.get("/api/tasks/atomistic.single_point").json()
    assert d["provide_one_of"] == ["structure", "smiles"]
    with pytest.raises(inputs_mod.InputProblem) as e:
        inputs_mod.prepare("atomistic.single_point", {}, {})
    assert "at least one of: structure, smiles" in e.value.fields["_request"]
    assert client.get("/api/tasks/bio.sequence_analysis").json()["provide_one_of"] == []
    # built-in examples have defaults, so a researcher can press Run with nothing to see how a task behaves
    for t in ("bio.cell_segmentation", "bio.single_cell", "bio.systems_simulation"):
        assert client.get(f"/api/tasks/{t}").json()["provide_one_of"] == []
        inputs_mod.prepare(t, {}, {})


def test_oversized_input_is_refused_with_its_limit():
    big = "A" * (inputs_mod.MAX_FIELD_BYTES + 10)
    with pytest.raises(inputs_mod.InputProblem) as e:
        inputs_mod.prepare("bio.sequence_analysis", {"sequence": big}, {})
    assert "MB" in e.value.fields["sequence"]


def test_pdb_files_that_start_with_remarks_are_still_recognised():
    assert sniff_upload_format("model.txt", HELIX) == "pdb"
    assert sniff_upload_format("x.cif", "data_NaCl\n_cell_length_a 5.6\n") == "cif"


# =========================================================================== availability
def test_a_catalogue_only_model_cannot_be_run_and_offers_alternatives(client, manager):
    r = submit(client, "physics.pde_solve", ["openfoam"], {"problem": "poisson_1d"})
    assert r.status_code == 409
    b = r.json()
    assert b["kind"] == "not_executable" and "cannot run on this server" in b["message"]
    assert b["why"], "the specific reason is given"
    assert b["alternatives"], "an executable model for the same task is suggested"
    assert manager._jobs == {}
    assert submit(client, "bio.protein_design", ["not-a-model"], {}).status_code == 404


def test_parked_models_list_what_runs_instead(client):
    meta = client.get("/api/meta").json()
    parked = {p["id"]: p for p in meta["pending_models"]}
    assert parked["esm2"]["alternatives"] == [] or all("id" in a for a in parked["esm2"]["alternatives"])
    assert any(p["alternatives"] for p in parked.values()), "at least one catalogue entry has an executable stand-in"
    for p in parked.values():
        for a in p["alternatives"]:
            assert get_registry().get(a["id"]).runnable


def test_missing_environment_is_a_server_problem_in_plain_words(client, manager, monkeypatch):
    """Environment availability is simulated here (the physics env is real but reported absent); no model runs."""
    monkeypatch.setattr(runner_mod, "env_available", lambda env: False)
    r = submit(client, "physics.pde_solve", ["scikit-fem"], {"problem": "poisson_1d"})
    assert r.status_code == 409
    b = r.json()
    assert b["kind"] == "env_missing"
    assert "server setup issue, not a problem with your data" in b["message"]
    assert "setup_envs" not in b["message"] and "setup_envs" in b["for_administrator"], \
        "installation steps are for the administrator, never the primary message"
    assert manager._jobs == {}


def test_readiness_reports_environment_and_weights_per_model(client):
    rep = client.get("/api/readiness").json()
    assert rep["total"] == len(get_registry().all()) and set(rep["models"]) == {m.id for m in get_registry().all()}
    for mid, r in rep["models"].items():
        assert r["ready"] == (r["environment_installed"] and r["weights"] != "missing")
        if not r["ready"]:
            assert r["admin_action"], f"{mid} is not ready but says nothing about why"
    assert rep["models"]["biopython-sequence"]["weights"] == "included"


def test_first_use_weights_become_cached_once_a_run_has_completed(tmp_path, monkeypatch):
    """Registry-level check of the cache marker; no model is run."""
    monkeypatch.setenv("CHEMISTRYAI_CACHE", str(tmp_path))
    first_use = next(m for m in get_registry().all() if provision.weights_state(m)[0] == "first_use")
    assert provision.weights_state(first_use)[0] == "first_use"
    provision.mark_warm(first_use.id)
    assert provision.weights_state(first_use)[0] == "cached"


@needs_physics
def test_workers_keep_downloaded_weights_in_the_server_cache(tmp_path, monkeypatch):
    monkeypatch.setenv("CHEMISTRYAI_CACHE", str(tmp_path / "c"))
    env = provision.worker_cache_env()
    assert env["XDG_CACHE_HOME"].startswith(str(tmp_path)) and env["TORCH_HOME"].startswith(str(tmp_path))
    monkeypatch.setenv("TORCH_HOME", "/operator/choice")
    assert "TORCH_HOME" not in provision.worker_cache_env(), "an operator's own setting is never overridden"


def test_a_registered_weight_file_that_is_absent_stops_the_run_early(monkeypatch, tmp_path):
    m = get_registry().get("proteinmpnn-v48-020")
    monkeypatch.setattr(provision, "ROOT", str(tmp_path))      # an empty server: no weights/ directory
    state, detail = provision.weights_state(m)
    assert state == "missing" and "fetch_weights" in detail
    with pytest.raises(runner_mod.ExecutionError) as e:
        monkeypatch.setattr(runner_mod, "env_available", lambda env: True)
        runner_mod.Runner().check(m, "bio.protein_design")
    assert e.value.kind == "weights_missing"


# =========================================================================== reliability
@needs_torch
def test_a_run_past_the_time_limit_is_stopped_and_explained(client, monkeypatch):
    monkeypatch.setattr(jobs_mod, "DEFAULT_TIMEOUT", 3)
    job = wait(client, submit(client, "physics.pde_solve", ["deepxde-pinn"], {"problem": "poisson_2d_square"}).json()["id"], timeout=60)
    assert job["status"] == "failed"
    err = job["result"]["error"]
    assert err["kind"] == "timeout" and "time limit" in err["message"] and "smaller" in err["what_to_do"]
    assert err["technical"], "the exact runner message stays available"
    runner_mod.get_runner().worker("torchsci").kill()


@needs_physics
def test_a_run_that_fails_inside_the_model_reports_the_models_own_reason(client):
    job = wait(client, submit(client, "physics.pde_solve", ["scikit-fem"], {"problem": "poisson_1d"},
                              {"resolution": 1}).json()["id"])
    assert job["status"] == "failed"
    assert job["result"]["error"]["kind"] == "invalid_input" and job["result"]["error"]["message"]
    # no result files are invented for a run that produced nothing; the record of the attempt is kept
    assert {f["name"] for f in job["files"]} == {"provenance.json", "reproducibility.md"}


@needs_physics
def test_full_queue_says_busy_instead_of_piling_up(tmp_path, monkeypatch):
    if not env_available("torchsci"):
        pytest.skip("needs a slow job to hold the workers")
    mgr = jobs_mod.JobManager(root=str(tmp_path / "j"), max_running=1, max_queued=1)
    monkeypatch.setattr(jobs_mod, "_manager", mgr)
    c = TestClient(app)
    try:
        slow = submit(c, "physics.pde_solve", ["deepxde-pinn"], {"problem": "poisson_2d_square"})
        assert slow.status_code == 202
        waiting = submit(c, "physics.pde_solve", ["scikit-fem"], {"problem": "poisson_1d"})
        assert waiting.status_code == 202 and waiting.json()["status"] == "queued"
        assert waiting.json()["queue_position"] == 1
        refused = submit(c, "physics.pde_solve", ["scikit-fem"], {"problem": "poisson_1d"})
        assert refused.status_code == 429 and refused.json()["kind"] == "queue_full"
    finally:
        runner_mod.get_runner().worker("torchsci").kill()
        mgr.shutdown()


@needs_physics
def test_results_survive_a_restart_and_interrupted_jobs_are_reported_honestly(tmp_path):
    """The restart is simulated by building a second manager over the same directory."""
    root = str(tmp_path / "jobs")
    m1 = jobs_mod.JobManager(root=root)
    v = m1.submit("physics.pde_solve", ["scikit-fem"], {"problem": "poisson_1d"}, {})
    end = time.time() + 60
    while m1.view(v["id"])["status"] not in ("succeeded", "failed") and time.time() < end:
        time.sleep(0.1)
    # a job that was mid-run when the server went down
    ghost = {"id": "abcdef012345", "kind": "run", "task": "physics.pde_solve", "task_name": "x", "model_ids": ["scikit-fem"],
             "status": "running", "submitted_at": time.time(), "started_at": time.time(), "finished_at": None,
             "notes": [], "inputs": {}, "params": {}, "result": None, "files": [], "error": None}
    os.makedirs(os.path.join(root, ghost["id"]))
    with open(os.path.join(root, ghost["id"], "job.json"), "w") as fh:
        json.dump(ghost, fh)
    m1.shutdown()

    m2 = jobs_mod.JobManager(root=root)
    again = m2.view(v["id"])
    assert again["status"] == "succeeded" and again["result"]["outputs"]["l2_error"]["value"] < 1e-6
    assert m2.file_path(v["id"], "summary.txt") and os.path.exists(m2.file_path(v["id"], "summary.txt"))
    lost = m2.view(ghost["id"])
    assert lost["status"] == "failed" and lost["error"]["kind"] == "interrupted" and "submit it again" in lost["error"]["message"].lower()
    m2.shutdown()


def test_old_jobs_are_removed_after_their_retention_period(tmp_path):
    root = tmp_path / "jobs"
    old = root / "0123456789ab"
    old.mkdir(parents=True)
    (old / "job.json").write_text(json.dumps({"id": "0123456789ab", "status": "succeeded",
                                              "submitted_at": time.time() - 40 * 86400, "finished_at": time.time() - 40 * 86400}))
    jobs_mod.JobManager(root=str(root), ttl_days=14).shutdown()
    assert not old.exists()


@needs_physics
def test_only_files_a_job_produced_can_be_downloaded(client):
    job = wait(client, submit(client, "physics.pde_solve", ["scikit-fem"], {"problem": "poisson_1d"}).json()["id"])
    base = f"/api/jobs/{job['id']}"
    assert client.get(f"{base}/files/summary.txt").status_code == 200
    for bad in ("job.json", "..%2Fjob.json", "%2e%2e%2f%2e%2e%2fetc%2fpasswd", "nothing.csv", ".hidden"):
        assert client.get(f"{base}/files/{bad}").status_code == 404, bad
    assert client.get("/api/jobs/..%2F..%2Fetc").status_code == 404
    assert client.get("/api/jobs/aaaaaaaaaaaa").status_code == 404
    assert client.get("/api/jobs/not-an-id/files/summary.txt").status_code == 404


@needs_physics
def test_a_memory_ceiling_is_enforced_when_the_operator_sets_one(monkeypatch):
    monkeypatch.setattr(runner_mod, "MAX_MEMORY_GB", 0.15)     # far too small for Python + SciPy
    tight = runner_mod.Runner()
    res = tight.run("scikit-fem", "physics.pde_solve", {"problem": "poisson_1d"}, {})
    tight.shutdown()
    assert not res.ok and res.error["kind"] in ("worker_start_failed", "worker_crashed", "resource_limit", "internal_error")
    monkeypatch.setattr(runner_mod, "MAX_MEMORY_GB", 0)
    roomy = runner_mod.Runner()
    assert roomy.run("scikit-fem", "physics.pde_solve", {"problem": "poisson_1d"}, {}).ok
    roomy.shutdown()


# =========================================================================== structure of the system
def test_the_compute_backend_is_a_swappable_contract(monkeypatch):
    assert runner_mod.BACKENDS["local"] is runner_mod.Runner and runner_mod.Runner.name == "local"
    for method in ("check", "run", "available_envs", "shutdown"):
        assert callable(getattr(runner_mod.Runner, method))
    monkeypatch.setattr(runner_mod, "_runner", None)
    monkeypatch.setenv("CHEMISTRYAI_BACKEND", "slurm")
    with pytest.raises(RuntimeError, match="Compute backends"):
        runner_mod.get_runner()
    monkeypatch.setattr(runner_mod, "_runner", None)


def test_the_frontend_never_leads_with_installation_instructions():
    for fn in os.listdir(os.path.join(ROOT, "web", "js")):
        src = open(os.path.join(ROOT, "web", "js", fn)).read()
        assert not re.search(r"pip install|uv pip|setup_envs|fetch_weights", src), fn


def test_the_run_view_uses_jobs_and_has_no_run_button_for_unavailable_models():
    src = open(os.path.join(ROOT, "web", "js", "run.js")).read()
    assert "api.submitJob" in src and "api.job(" in src
    assert "box.disabled = true" in src, "a model that is not ready gets a disabled selector"
    reg_src = open(os.path.join(ROOT, "web", "js", "registry.js")).read()
    parked = reg_src[reg_src.index("Known models this deployment cannot run"):]
    assert "Run this" not in parked.split("load();")[0], "catalogue-only cards offer no Run button"
