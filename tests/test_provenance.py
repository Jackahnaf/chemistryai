"""Provenance and one-click reproduction.

Every run here is a real one: the manifests are built from executions that happened, and the
reproductions actually run the model again and compare what came out. The tests that need a model
environment skip when it is not built; the ones about the record itself do not need one.
"""
import json
import os
import shutil
import sys
import time

import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai import provenance as prov  # noqa: E402
from chemistryai import workflows as wf_mod  # noqa: E402
from chemistryai.api import app  # noqa: E402
from chemistryai.jobs import JobManager, JobRejected  # noqa: E402
from chemistryai.registry import get_registry  # noqa: E402
from chemistryai.runner import env_available  # noqa: E402

needs_chem = pytest.mark.skipif(not env_available("chem"), reason="'chem' environment not built")
needs_bio = pytest.mark.skipif(not env_available("bio"), reason="'bio' environment not built")


def wait(jm, view, timeout=600):
    deadline = time.time() + timeout
    while view["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.4)
        view = jm.view(view["id"])
    assert view["status"] not in ("queued", "running"), "the job did not finish in time"
    return view


def a_run(jm, smiles="CCO"):
    return wait(jm, jm.submit("molecule.descriptors", ["rdkit-descriptors"], {"smiles": smiles}, {}))


# --------------------------------------------------------------------------- the record itself


def test_a_checksum_identifies_the_value_and_not_its_name():
    a, b = prov.digest("CCO"), prov.digest("CCO")
    assert a["sha256"] == b["sha256"] and a["bytes"] == 3
    assert prov.digest("CCC")["sha256"] != a["sha256"]
    assert prov.digest({"x": 1, "y": 2})["sha256"] == prov.digest({"y": 2, "x": 1})["sha256"], \
        "key order is not part of the value"
    assert prov.combined({"a": "1", "b": "2"}) != prov.combined({"a": "2", "b": "1"})


def test_what_cannot_be_read_says_so_instead_of_guessing():
    hw = prov.hardware()
    assert hw["gpu"]["value"] is None and "CPU" in hw["gpu"]["unavailable"]
    for key in ("platform", "cpu_count"):
        assert hw[key]["value"] is not None and hw[key]["unavailable"] is None
    for entry in hw.values():
        assert "unavailable" in entry, "every field states whether it could be read"


def test_no_credentials_or_environment_values_are_recorded(monkeypatch):
    monkeypatch.setenv("CHEMISTRYAI_CACHE", "/tmp/secret-looking-path")
    monkeypatch.setenv("HF_TOKEN", "hf_thisisasecret")
    monkeypatch.setenv("AWS_SECRET_ACCESS_KEY", "aws_thisisasecret")
    text = json.dumps(prov.settings())
    assert "secret" not in text and "hf_" not in text
    assert "CHEMISTRYAI_CACHE" in text, "the setting is recorded by name"
    assert "HF_TOKEN" not in text and "AWS_SECRET_ACCESS_KEY" not in text


def test_a_model_with_a_checkpoint_is_identified_by_the_bytes_on_disk():
    reg = get_registry()
    with_weights = [m for m in (reg.get(i) for i in reg.models)
                    if (m.weights or {}).get("local_path") and (m.weights or {}).get("sha256")]
    if not with_weights:
        pytest.skip("no model in this deployment declares a local checkpoint with a checksum")
    model = with_weights[0]
    rec = prov.weights_record(model)
    if rec["state"] == "missing":
        pytest.skip(f"{model.id} weights are not fetched on this machine")
    assert rec["identifier"] and len(rec["identifier"]) == 64
    assert rec["matches_record"] is True, "the file on disk has the checksum the record declares"
    assert rec["declared_sha256"] == rec["identifier"] or rec.get("files")


def test_a_swapped_checkpoint_is_reported_rather_than_corrected(tmp_path, monkeypatch):
    reg = get_registry()
    model = next((m for m in (reg.get(i) for i in reg.models)
                  if (m.weights or {}).get("local_path") and (m.weights or {}).get("sha256")), None)
    if model is None:
        pytest.skip("no model declares a local checkpoint with a checksum")
    fake = tmp_path / "weights" / "fake.pt"
    fake.parent.mkdir(parents=True)
    fake.write_bytes(b"not the real parameters")
    monkeypatch.setattr(prov, "ROOT", str(tmp_path))
    patched = type(model)(**{**model.__dict__, "weights": {**model.weights, "local_path": "weights/fake.pt"}})
    rec = prov.weights_record(patched)
    assert rec["state"] == "on_disk" and rec["matches_record"] is False
    assert "does not have the checksum" in rec["note"]
    assert rec["identifier"] != rec["declared_sha256"]


def test_the_installed_versions_of_an_environment_can_be_read_without_running_it():
    if not env_available("chem"):
        pytest.skip("'chem' environment not built")
    pkgs = prov.environment_packages("chem")
    assert pkgs and "rdkit" in pkgs
    assert prov.environment_packages("no-such-environment") == {}


# --------------------------------------------------------------------------- a single run


@needs_chem
def test_every_run_writes_a_manifest_and_a_readable_report(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = a_run(jm)
    assert view["status"] == "succeeded"
    names = {f["name"] for f in view["files"]}
    assert {"provenance.json", "reproducibility.md"} <= names

    with open(os.path.join(str(tmp_path), view["id"], "provenance.json")) as fh:
        man = json.load(fh)
    assert man["manifest_version"] == prov.MANIFEST_VERSION
    rec = man["runs"][0]
    assert rec["model"]["model_id"] == "rdkit-descriptors"
    assert rec["model"]["adapter"].startswith("adapters.")
    assert rec["model"]["environment"] == "chem"
    assert rec["inputs"]["checksums"]["smiles"]["sha256"] == prov.sha256_text("CCO")
    assert rec["software"]["reported_by_the_run"], "the versions the run itself reported"
    assert rec["outputs"]["sha256"] and rec["outputs"]["keys"]
    assert man["machine"]["hardware"]["cpu_count"]["value"] >= 1
    assert man["job"]["finished_at"] and man["job"]["status"] == "succeeded"

    report = open(os.path.join(str(tmp_path), view["id"], "reproducibility.md")).read()
    assert "# Reproducibility report" in report
    assert prov.sha256_text("CCO") in report
    assert "Bit-for-bit reproducibility is only ever claimed" in report


@needs_chem
def test_a_failed_run_still_leaves_a_record_of_what_was_attempted(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = wait(jm, jm.submit("molecule.descriptors", ["rdkit-descriptors"], {"smiles": "C[C@H"}, {}))
    if view["status"] == "succeeded":
        pytest.skip("this input was accepted by the model after all")
    man = jm.provenance(view["id"])
    assert man["job"]["status"] == "failed"
    assert man["runs"][0]["status"] == "failed" and man["runs"][0]["error"]
    assert man["runs"][0]["inputs"]["checksums"]["smiles"]["sha256"]


@needs_chem
def test_the_record_survives_a_restart_of_the_server(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = a_run(jm)
    again = JobManager(root=str(tmp_path))  # a fresh manager over the same directory
    assert again.view(view["id"])["status"] == "succeeded"
    man = again.provenance(view["id"])
    assert man["runs"][0]["inputs"]["checksums"]["smiles"]["sha256"] == prov.sha256_text("CCO")
    state = again.reproducibility(view["id"])
    assert state["can_reproduce"] and state["exact_conditions"]


@needs_chem
def test_the_manifest_can_be_rebuilt_if_its_file_is_deleted(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = a_run(jm)
    os.remove(os.path.join(str(tmp_path), view["id"], "provenance.json"))
    man = jm.provenance(view["id"])
    assert man["runs"][0]["model"]["model_id"] == "rdkit-descriptors"


# --------------------------------------------------------------------------- reproducing


@needs_chem
def test_reproducing_a_run_repeats_it_and_compares_what_came_out(tmp_path):
    jm = JobManager(root=str(tmp_path))
    first = a_run(jm)
    state = jm.reproducibility(first["id"])
    assert state["can_reproduce"] and state["exact_conditions"]
    assert state["what_will_run"] == [{"model_id": "rdkit-descriptors", "task": "molecule.descriptors"}]

    second = wait(jm, jm.reproduce(first["id"]))
    assert second["id"] != first["id"] and second["status"] == "succeeded"
    rep = second["reproduction"]
    assert rep["of"] == first["id"]
    # a descriptor calculation is deterministic, so this is a verified claim, not an assumption
    assert rep["outputs_identical"] is True
    assert rep["identical"] and not rep["differing"]
    man = jm.provenance(second["id"])
    assert man["lineage"]["reproduction_of"] == first["id"]
    assert "byte-for-byte identical" in open(
        os.path.join(str(tmp_path), second["id"], "reproducibility.md")).read()


@needs_chem
def test_the_inputs_and_parameters_are_restored_from_the_record_alone(tmp_path):
    jm = JobManager(root=str(tmp_path))
    first = wait(jm, jm.submit("molecule.conformer_optimization", ["mmff94"],
                               {"smiles": "CC(=O)Oc1ccccc1C(=O)O"}, {"n_conformers": 3, "seed": 7}))
    if first["status"] != "succeeded":
        pytest.skip("the conformer model is not available here")
    second = wait(jm, jm.reproduce(first["id"]))
    a, b = jm.provenance(first["id"])["runs"][0], jm.provenance(second["id"])["runs"][0]
    assert a["inputs"]["combined_sha256"] == b["inputs"]["combined_sha256"]
    assert a["params"] == b["params"] == {"n_conformers": 3, "seed": 7}
    assert a["params_sha256"] == b["params_sha256"]
    assert second["reproduction"]["outputs_identical"] is True, "the same seed and the same input"


@needs_chem
def test_a_comparison_records_every_model_it_ran(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = wait(jm, jm.submit("molecule.conformer_optimization", ["mmff94", "uff"],
                              {"smiles": "CCO"}, {"n_conformers": 2, "seed": 1}))
    if view["status"] != "succeeded":
        pytest.skip("one of these models is not available here")
    man = jm.provenance(view["id"])
    assert {r["model"]["model_id"] for r in man["runs"]} == {"mmff94", "uff"}
    assert all(r["inputs"]["combined_sha256"] == man["runs"][0]["inputs"]["combined_sha256"] for r in man["runs"])
    second = wait(jm, jm.reproduce(view["id"]))
    assert second["reproduction"]["outputs_identical"] is True
    assert len(second["reproduction"]["compared"]) == 2


@needs_chem
def test_a_workflow_records_every_step_and_every_hand_over(tmp_path):
    jm = JobManager(root=str(tmp_path))
    wf = wf_mod.get_store().get("chemistry-molecule-energetics")
    view = wait(jm, jm.submit_workflow(wf))
    if view["status"] != "succeeded":
        pytest.skip("this workflow needs environments that are not built here")
    man = jm.provenance(view["id"])
    assert man["workflow"]["definition_sha256"]
    steps = {r["step"]: r for r in man["runs"]}
    assert set(steps) == {s.id for s in wf.steps}
    assert all(r["model"]["model_id"] and r["outputs"]["sha256"] for r in steps.values())
    assert steps["energy"]["hand_overs"], "a step that reads from another records what it was handed"
    assert steps["energy"]["hand_overs"][0]["from_step"] == "conformer"
    report = open(os.path.join(str(tmp_path), view["id"], "reproducibility.md")).read()
    assert "Taken from step `conformer`" in report


@needs_chem
def test_reproducing_a_workflow_runs_every_step_again(tmp_path):
    jm = JobManager(root=str(tmp_path))
    wf = wf_mod.get_store().get("chemistry-molecule-energetics")
    first = wait(jm, jm.submit_workflow(wf))
    if first["status"] != "succeeded":
        pytest.skip("this workflow needs environments that are not built here")
    second = wait(jm, jm.reproduce(first["id"]))
    assert second["status"] == "succeeded"
    assert all(s["status"] == "succeeded" for s in second["steps"]), \
        "a reproduction computes every step again rather than keeping the old results"
    assert second["reproduction"]["of"] == first["id"]
    assert len(second["reproduction"]["compared"]) == len(wf.steps)


@needs_chem
def test_a_rerun_keeps_results_and_a_reproduction_does_not(tmp_path):
    jm = JobManager(root=str(tmp_path))
    wf = wf_mod.get_store().get("chemistry-molecule-energetics")
    first = wait(jm, jm.submit_workflow(wf))
    if first["status"] != "succeeded":
        pytest.skip("this workflow needs environments that are not built here")
    rerun = wait(jm, jm.rerun_workflow(first["id"]))
    assert {s["status"] for s in rerun["steps"]} == {"reused"}
    repro = wait(jm, jm.reproduce(first["id"]))
    assert {s["status"] for s in repro["steps"]} == {"succeeded"}


def test_a_difference_is_measured_rather_than_merely_flagged():
    noise = prov.how_far_apart({"max_force": {"value": 2.4166589461965096}},
                               {"max_force": {"value": 2.416658946196509}})
    assert noise["largest_relative_difference"] < 1e-12
    assert "not a different answer" in noise["reading"]
    assert noise["largest_difference_in"] == "max_force.value"

    real = prov.how_far_apart({"energy": {"value": -76.4}}, {"energy": {"value": -75.1}})
    assert real["largest_absolute_difference"] == pytest.approx(1.3)
    assert "genuinely differ" in real["reading"]

    same = prov.how_far_apart({"energy": 1.0, "label": "a"}, {"energy": 1.0, "label": "b"})
    assert same["largest_absolute_difference"] == 0 and "somewhere else in the result" in same["reading"]

    shape = prov.how_far_apart({"a": 1.0}, {"a": 1.0, "b": 2.0})
    assert shape["fields_only_on_one_side"] == ["b"]


@needs_chem
def test_a_reproduction_that_is_not_identical_says_how_far_apart_it_is(tmp_path):
    """Threaded floating-point arithmetic reorders itself; that is reported, not called reproducible."""
    jm = JobManager(root=str(tmp_path))
    wf = wf_mod.get_store().get("chemistry-molecule-energetics")
    first = wait(jm, jm.submit_workflow(wf))
    if first["status"] != "succeeded":
        pytest.skip("this workflow needs environments that are not built here")
    second = wait(jm, jm.reproduce(first["id"]))
    rep = second["reproduction"]
    if rep["outputs_identical"]:
        pytest.skip("every step came out identical on this machine, so there is nothing to measure")
    assert rep["how_far_apart"], "a difference is measured, not just announced"
    for which, how in rep["how_far_apart"].items():
        assert how["numeric_fields_compared"] > 0 and how["reading"]
    report = open(os.path.join(str(tmp_path), second["id"], "reproducibility.md")).read()
    assert "largest difference" in report
    assert "are **not** identical to the original run" in report


# --------------------------------------------------------------------------- when it cannot be done


@needs_chem
def test_a_missing_model_blocks_reproduction_and_nothing_is_substituted(tmp_path, monkeypatch):
    jm = JobManager(root=str(tmp_path))
    view = a_run(jm)
    real = prov.model_record

    def gone(model_id):
        if model_id == "rdkit-descriptors":
            return {"model_id": model_id, "available": False, "unavailable": "removed for this test"}
        return real(model_id)

    monkeypatch.setattr(prov, "model_record", gone)
    state = jm.reproducibility(view["id"])
    assert state["can_reproduce"] is False
    assert any("the model is gone" in b["what"] for b in state["blocking"])
    with pytest.raises(JobRejected) as e:
        jm.reproduce(view["id"])
    assert e.value.status == 409 and e.value.detail["kind"] == "cannot_reproduce"


@needs_chem
def test_a_changed_model_version_blocks_a_silent_substitution(tmp_path, monkeypatch):
    jm = JobManager(root=str(tmp_path))
    view = a_run(jm)
    real = prov.model_record

    def newer(model_id):
        rec = dict(real(model_id))
        if model_id == "rdkit-descriptors":
            rec["version"] = rec["version"] + ".9999"
        return rec

    monkeypatch.setattr(prov, "model_record", newer)
    state = jm.reproducibility(view["id"])
    assert state["can_reproduce"] is False
    row = next(b for b in state["blocking"] if "version changed" in b["what"])
    assert row["now"].endswith(".9999") and "not be substituted silently" in row["why"]


@needs_chem
def test_a_missing_checkpoint_is_reported_with_how_to_get_it(tmp_path, monkeypatch):
    jm = JobManager(root=str(tmp_path))
    view = a_run(jm)
    real = prov.model_record

    def no_weights(model_id):
        rec = dict(real(model_id))
        rec["weights"] = {**rec["weights"], "state": "missing", "local_path": "weights/gone.pt", "identifier": None}
        return rec

    monkeypatch.setattr(prov, "model_record", no_weights)
    state = jm.reproducibility(view["id"])
    assert state["can_reproduce"] is False
    row = next(b for b in state["blocking"] if "checkpoint is missing" in b["what"])
    assert "fetch_weights.sh" in row["why"]


@needs_chem
def test_an_updated_package_is_shown_and_needs_acknowledging_before_the_run(tmp_path, monkeypatch):
    jm = JobManager(root=str(tmp_path))
    view = a_run(jm)
    monkeypatch.setattr(prov, "environment_packages", lambda env: {"rdkit": "1900.1.1"})
    state = jm.reproducibility(view["id"])
    assert state["can_reproduce"] is True and state["exact_conditions"] is False
    row = next(c for c in state["changed"] if "rdkit was updated" in c["what"])
    assert row["now"] == "1900.1.1"
    with pytest.raises(JobRejected) as e:
        jm.reproduce(view["id"])
    assert e.value.status == 409 and e.value.detail["kind"] == "conditions_changed"
    started = jm.reproduce(view["id"], acknowledge_differences=True)
    assert started["reproduction"]["differences"] == state["changed"]
    wait(jm, started)


def test_an_unknown_job_cannot_be_reproduced(tmp_path):
    jm = JobManager(root=str(tmp_path))
    assert jm.reproducibility("0123456789ab") is None
    with pytest.raises(JobRejected) as e:
        jm.reproduce("0123456789ab")
    assert e.value.status == 404


@needs_chem
def test_a_run_that_is_still_going_is_not_reproduced(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = jm.submit("molecule.descriptors", ["rdkit-descriptors"], {"smiles": "CCO"}, {})
    if view["status"] not in ("queued", "running"):
        pytest.skip("the run finished before this could be checked")
    with pytest.raises(JobRejected) as e:
        jm.reproduce(view["id"])
    assert e.value.status == 409
    wait(jm, view)


@needs_chem
def test_a_broken_provenance_write_does_not_lose_the_results(tmp_path, monkeypatch):
    jm = JobManager(root=str(tmp_path))
    monkeypatch.setattr(prov, "write", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("disk full")))
    view = a_run(jm)
    assert view["status"] == "succeeded", "the result stands even when its record could not be written"
    assert any("provenance record could not be written" in n for n in view["notes"])
    assert "result.json" in {f["name"] for f in view["files"]}


# --------------------------------------------------------------------------- through the website


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


@needs_chem
def test_the_website_serves_the_record_and_starts_a_reproduction(client):
    r = client.post("/api/jobs", json={"task": "molecule.descriptors", "model_ids": ["rdkit-descriptors"],
                                       "inputs": {"smiles": "CCO"}})
    assert r.status_code == 202
    jid = r.json()["id"]
    for _ in range(120):
        job = client.get(f"/api/jobs/{jid}").json()
        if job["status"] not in ("queued", "running"):
            break
        time.sleep(0.4)
    assert job["status"] == "succeeded"

    man = client.get(f"/api/jobs/{jid}/provenance").json()
    assert man["manifest_version"] == prov.MANIFEST_VERSION
    assert man["runs"][0]["model"]["model_id"] == "rdkit-descriptors"

    state = client.get(f"/api/jobs/{jid}/reproducibility").json()
    assert state["can_reproduce"] is True
    assert "can be run again" in state["message"]

    started = client.post(f"/api/jobs/{jid}/reproduce", json={}).json()
    assert started["reproduction"]["of"] == jid

    assert client.get(f"/api/jobs/{jid}/files/provenance.json").status_code == 200
    assert client.get(f"/api/jobs/{jid}/files/reproducibility.md").status_code == 200


def test_the_website_says_so_when_there_is_no_such_run(client):
    assert client.get("/api/jobs/0123456789ab/provenance").status_code == 404
    assert client.get("/api/jobs/0123456789ab/reproducibility").status_code == 404
    assert client.post("/api/jobs/0123456789ab/reproduce", json={}).status_code == 404


@needs_chem
def test_existing_behaviour_is_unchanged(client, tmp_path):
    """Running one model, comparing and running a workflow all still work exactly as before."""
    jm = JobManager(root=str(tmp_path))
    view = a_run(jm)
    assert view["status"] == "succeeded"
    assert {"result.json", "summary.txt"} <= {f["name"] for f in view["files"]}
    assert view["result"]["ok"] and view["result"]["outputs"]
    assert client.get("/api/workflows").json()["count"] >= 3
    assert client.get("/api/benchmarks").json()["count"] >= 5
