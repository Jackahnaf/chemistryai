"""Multi-step workflows: what may be connected, what may not, and what happens when they run.

The execution tests run the real models in their real environments and assert on the numbers they
produce; a case skips only when the environment it needs is not built on this machine. The
compatibility tests need no environment at all, because deciding whether one model's output can
feed another is a judgement about the data, not about the machine.

Nothing here replaces a model's output with a stand-in.
"""
import json
import os
import sys
import time

import pytest
import yaml
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai import dataflow  # noqa: E402
from chemistryai import workflows as wf_mod  # noqa: E402
from chemistryai.api import app  # noqa: E402
from chemistryai.jobs import JobManager, JobRejected  # noqa: E402
from chemistryai.runner import env_available  # noqa: E402

WEIGHTS = os.path.join(ROOT, "weights", "proteinmpnn", "vanilla", "v_48_020.pt")
needs_chem = pytest.mark.skipif(not env_available("chem"), reason="'chem' environment not built")
needs_bio = pytest.mark.skipif(not env_available("bio"), reason="'bio' environment not built")
needs_physics = pytest.mark.skipif(not env_available("physics"), reason="'physics' environment not built")
needs_mpnn = pytest.mark.skipif(not (env_available("torchsci") and os.path.exists(WEIGHTS)),
                                reason="ProteinMPNN environment or weights missing")

WATER = open(os.path.join(ROOT, "examples", "water_dimer.xyz")).read()
NACL = open(os.path.join(ROOT, "examples", "NaCl.cif")).read()
HELIX = open(os.path.join(ROOT, "examples", "ideal_helix_20.pdb")).read()


def builtin(name):
    with open(os.path.join(ROOT, "workflows", name)) as fh:
        return wf_mod.parse(yaml.safe_load(fh), source="builtin")


def run_to_completion(jm, wf, overrides=None, timeout=900):
    view = jm.submit_workflow(wf, overrides)
    deadline = time.time() + timeout
    while view["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(1)
        view = jm.view(view["id"])
    assert view["status"] not in ("queued", "running"), "the workflow did not finish in time"
    return view


def step_of(view, step_id):
    return next(s for s in view["steps"] if s["id"] == step_id)


# --------------------------------------------------------------------------- what the data is


def test_facts_read_the_value_not_the_extension():
    f = dataflow.facts("structure.atomic", WATER)
    assert f["n_atoms"] == 6 and f["periodic"] is False and f["elements"] == ["H", "O"]
    c = dataflow.facts("structure.atomic", NACL)
    assert c["periodic"] is True and c["representation"] == "cif"
    p = dataflow.facts("structure.protein", HELIX)
    assert p["has_backbone"] is True and "A" in p["chains"]


def test_facts_reject_a_value_that_is_not_what_it_claims():
    with pytest.raises(dataflow.DataProblem, match="atom count"):
        dataflow.facts("structure.atomic", "not a structure at all")
    with pytest.raises(dataflow.DataProblem, match="ATOM"):
        dataflow.facts("structure.protein", WATER)
    with pytest.raises(dataflow.DataProblem, match="declares 3 atoms"):
        dataflow.facts("structure.atomic", "3\ncomment\nO 0 0 0\n")
    with pytest.raises(dataflow.DataProblem, match="MeshFormat"):
        dataflow.facts("mesh.tri2d", "1 2 3")


def test_a_protein_sequence_of_only_alanine_is_not_mistaken_for_dna():
    """The letters cannot settle what a sequence is; the port that published it can."""
    f = dataflow.facts("sequence.protein", "A" * 20)
    assert f["molecule"] == "protein" and f["letters_also_read_as_nucleotide"] is True


def test_element_coverage_is_only_enforced_when_the_record_states_symbols():
    assert dataflow.declared_elements("H, C, N, O, F, P, S, Cl, Br, I") == {"H", "C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
    assert dataflow.declared_elements("Z = 1-86") is None
    assert dataflow.declared_elements("Elements covered by MMFF94 parameters") is None


# --------------------------------------------------------------------------- what may be connected


def test_a_molecular_conformer_cannot_feed_a_task_that_needs_a_crystal():
    out = dataflow.port("molecule.conformer_optimization", "structure")
    dest = dataflow.sink("materials.structure_descriptors", "structure")
    c = dataflow.compatible(out, dest)
    assert not c.ok and "periodic" in c.reason


def test_a_relaxed_structure_may_feed_a_crystal_task_but_is_checked_when_it_runs():
    out = dataflow.port("atomistic.relax", "structure")
    c = dataflow.compatible(out, dataflow.sink("structure.supercell", "structure"))
    assert c.ok and any("unit cell" in x for x in c.checked_at_run_time)


def test_coordinates_are_never_turned_back_into_a_smiles():
    c = dataflow.compatible(dataflow.port("atomistic.relax", "structure"),
                            dataflow.sink("molecule.descriptors", "smiles"))
    assert not c.ok
    assert "guess" in c.reason and "bond" in c.reason
    assert "same declared molecule" in c.instead


def test_a_smiles_is_not_silently_embedded_into_a_structure():
    conformer_step = next(r for r in dataflow.REFUSALS if r.from_kind == "smiles" and r.to_kind == "structure.atomic")
    assert "conformer" in conformer_step.instead and "molecule.conformer_optimization" in conformer_step.instead


def test_a_plain_atomic_structure_cannot_be_redesigned_as_a_protein():
    c = dataflow.compatible(dataflow.port("atomistic.relax", "structure"),
                            dataflow.sink("bio.protein_design", "structure"))
    assert not c.ok and "backbone" in c.reason


def test_a_protein_structure_can_give_up_its_sequence():
    out = dataflow.port("bio.structure_prediction", "structure")
    c = dataflow.compatible(out, dataflow.sink("bio.sequence_analysis", "sequence", "sequence.protein"))
    assert c.ok and c.converter == "read the chain's sequence"
    conv = dataflow.hand_over(out, dataflow.sink("bio.sequence_analysis", "sequence", "sequence.protein"),
                              HELIX, dataflow.facts("structure.protein", HELIX))
    assert conv.inputs["sequence"].strip().endswith("A" * 20)
    assert "No residue was added" in conv.note


def test_next_steps_lists_only_hand_overs_that_make_sense():
    nxt = {n["task"] for n in dataflow.next_steps("molecule.conformer_optimization")}
    assert "atomistic.single_point" in nxt and "structure.inspect" in nxt
    assert "materials.adsorption" not in nxt and "structure.supercell" not in nxt


# --------------------------------------------------------------------------- the definition


def test_the_three_shipped_workflows_are_valid_and_cover_the_three_disciplines():
    store = wf_mod.WorkflowStore(root="/tmp/scicore-wf-empty")
    shipped = store.builtins()
    assert {d for w in shipped for d in w.disciplines} == {"chemistry", "physics", "biology"}
    for w in shipped:
        report = wf_mod.validate(w)
        assert report["ok"], (w.id, report["general"], [s["problems"] for s in report["steps"]])
        assert report["parallel"], f"{w.id} has no two steps that run together"


def test_validation_names_every_problem_at_once():
    wf = wf_mod.parse({"name": "broken", "steps": [
        {"id": "a", "task": "molecule.descriptors", "model": "rdkit-descriptors"},
        {"id": "b", "task": "not.a.task", "model": "rdkit-descriptors"},
        {"id": "c", "task": "molecule.solubility", "model": "scikit-fem"},
        {"id": "d", "task": "atomistic.relax", "model": "gfn2-xtb",
         "sources": {"structure": {"step": "a", "port": "nope"}}},
    ]})
    r = wf_mod.validate(wf)
    assert not r["ok"]
    by = {s["id"]: " ".join(s["problems"]) for s in r["steps"]}
    assert "smiles is required" in by["a"]
    assert "not a task" in by["b"]
    assert "does not execute" in by["c"]
    assert "publishes no output called 'nope'" in by["d"]


def test_a_circular_workflow_is_refused():
    wf = wf_mod.parse({"name": "loop", "steps": [
        {"id": "a", "task": "atomistic.relax", "model": "gfn2-xtb",
         "sources": {"structure": {"step": "b", "port": "structure"}}},
        {"id": "b", "task": "atomistic.relax", "model": "gfn2-xtb",
         "sources": {"structure": {"step": "a", "port": "structure"}}},
    ]})
    r = wf_mod.validate(wf)
    assert not r["ok"] and "circle" in " ".join(r["general"])


def test_a_setting_cannot_be_taken_from_another_model():
    wf = wf_mod.parse({"name": "x", "steps": [
        {"id": "a", "task": "physics.fem_static", "model": "scikit-fem", "inputs": {"problem": "heat_conduction"}},
        {"id": "b", "task": "atomistic.md", "model": "gfn2-xtb", "inputs": {"smiles": "CCO"},
         "sources": {"temperature_K": {"step": "a", "port": "peak_value"}}},
    ]})
    r = wf_mod.validate(wf)
    assert "is a setting" in " ".join(next(s["problems"] for s in r["steps"] if s["id"] == "b"))


def test_dependency_order_puts_independent_steps_in_one_level():
    wf = builtin("chemistry_molecule_energetics.yaml")
    assert wf_mod.plan(wf) == [["conformer", "descriptors"], ["energy", "relax"], ["geometry"]]


def test_saving_and_deleting_a_workflow(tmp_path):
    store = wf_mod.WorkflowStore(root=str(tmp_path))
    wf = wf_mod.parse({"id": "mine", "name": "Mine", "steps": [
        {"id": "a", "task": "molecule.descriptors", "model": "rdkit-descriptors", "inputs": {"smiles": "CCO"}}]})
    store.save(wf)
    assert store.get("mine").name == "Mine"
    assert store.delete("mine") and not store.delete("mine")
    with pytest.raises(wf_mod.WorkflowError, match="built-in"):
        store.save(wf_mod.parse({"id": "chemistry-molecule-energetics", "name": "clash", "steps": [
            {"id": "a", "task": "molecule.descriptors", "model": "rdkit-descriptors", "inputs": {"smiles": "CCO"}}]}))


# --------------------------------------------------------------------------- execution


@needs_chem
def test_chemistry_workflow_runs_end_to_end(tmp_path):
    """SMILES -> MMFF94 conformer -> GFN2-xTB energy and relaxation -> geometry of the result."""
    jm = JobManager(root=str(tmp_path))
    view = run_to_completion(jm, builtin("chemistry_molecule_energetics.yaml"))
    assert view["status"] == "succeeded", view["error"]
    assert [s["status"] for s in view["steps"]] == ["succeeded"] * 5

    conformer = step_of(view, "conformer")["run"]["outputs"]
    energy = step_of(view, "energy")
    relax = step_of(view, "relax")["run"]["outputs"]
    geometry = step_of(view, "geometry")["run"]["outputs"]

    # the geometry really travelled: the same atoms arrive at every later step
    assert geometry["formula"] == "C9H8O4" and geometry["n_atoms"] == conformer["structure"]["n_atoms"] == 21
    assert geometry["periodic"] is False
    # a relaxation from that conformer lowers the energy and converges
    assert relax["relaxation_energy"]["value"] < 0 and relax["converged"] is True
    assert relax["max_force"]["value"] <= 0.05
    # the single point is the unrelaxed geometry, so its forces are larger than the relaxed ones
    assert energy["run"]["outputs"]["max_force"]["value"] > relax["max_force"]["value"]

    # what was done to the data is recorded with the step that received it
    hand = energy["hand_overs"][0]
    assert hand["from_step"] == "conformer" and hand["kind"] == "structure.atomic"
    assert hand["units"] == "Angstrom" and "unchanged" in hand["what_was_done"]


@needs_chem
def test_an_independent_branch_does_not_wait_for_the_chain(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = run_to_completion(jm, builtin("chemistry_molecule_energetics.yaml"))
    descriptors = step_of(view, "descriptors")
    geometry = step_of(view, "geometry")
    assert descriptors["run"]["ok"] and descriptors["run"]["outputs"]["molecular_weight"]["value"] == pytest.approx(180.16, abs=0.1)
    # the descriptor branch reads the SMILES directly, so it finishes before the chain does
    assert descriptors["finished_at"] <= geometry["finished_at"]


@needs_physics
def test_physics_workflow_solves_two_materials_on_the_very_same_mesh(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = run_to_completion(jm, builtin("physics_multiphysics_mesh.yaml"))
    assert view["status"] == "succeeded", view["error"]
    heat, steel, alu = (step_of(view, s)["run"]["outputs"] for s in ("heat", "steel", "aluminium"))

    # the mesh was passed on, not rebuilt: identical element and vertex counts, identical hash
    assert steel["mesh"] == alu["mesh"] == heat["mesh"]
    assert steel["mesh_hash"] == alu["mesh_hash"] != heat["mesh_hash"]   # a hash of the file, not of the recipe
    # and the physics is the physics: the stiffer material stores less energy under its own weight
    assert steel["strain_energy"]["value"] > 0 and alu["strain_energy"]["value"] > 0
    assert heat["peak_value"]["unit"] == "K" and steel["peak_value"]["unit"] == "m"
    assert steel["peak_von_mises_stress"]["value"] > alu["peak_von_mises_stress"]["value"]

    hand = step_of(view, "steel")["hand_overs"][0]
    assert hand["kind"] == "mesh.tri2d" and hand["units"] == "metre"
    assert hand["data"]["n_elements"] == heat["mesh"]["n_elements"]


@needs_bio
@needs_mpnn
def test_biology_workflow_designs_a_sequence_and_checks_it(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = run_to_completion(jm, builtin("biology_design_and_check.yaml"))
    assert view["status"] == "succeeded", view["error"]
    design = step_of(view, "design")["run"]["outputs"]
    props = step_of(view, "designed_properties")["run"]["outputs"]
    align = step_of(view, "design_vs_native")["run"]["outputs"]

    best = design["best_sequence"]
    assert len(best) == design["n_residues"] == 20
    # the sequence the later steps analysed is the one the design model wrote, letter for letter
    assert props["length"]["value"] == len(best) and props["molecule"] == "protein"
    assert align["lengths"] == {"sequence_a": len(best), "sequence_b": len(design["native_sequence"])}
    assert 0 <= align["percent_identity"]["value"] <= 100


@needs_chem
def test_the_run_record_is_enough_to_repeat_the_work(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = run_to_completion(jm, builtin("chemistry_molecule_energetics.yaml"))
    with open(os.path.join(str(tmp_path), view["id"], "workflow.json")) as fh:
        record = json.load(fh)
    assert {s["id"] for s in record["steps"]} == {"conformer", "descriptors", "energy", "relax", "geometry"}
    for s in record["steps"]:
        assert s["model_id"] and s["model_version"] and s["environment"]
        assert s["software_versions"], "the package versions a step ran with are part of the record"
        assert s["inputs"] is not None and s["params"] is not None
    # the definition in the record is itself a runnable workflow
    again = wf_mod.parse(record["workflow"])
    assert wf_mod.validate(again)["ok"]
    assert {f["name"] for f in view["files"]} >= {"workflow.json", "relax__structure.xyz", "energy__summary.txt"}


@needs_chem
def test_an_override_changes_the_molecule_without_editing_the_workflow(tmp_path):
    jm = JobManager(root=str(tmp_path))
    view = run_to_completion(jm, builtin("chemistry_molecule_energetics.yaml"),
                             overrides={"conformer": {"inputs": {"smiles": "CCO"}},
                                        "descriptors": {"inputs": {"smiles": "CCO"}}})
    assert view["status"] == "succeeded", view["error"]
    assert step_of(view, "geometry")["run"]["outputs"]["formula"] == "C2H6O"


# --------------------------------------------------------------------------- failure and resume


MOLECULE_INTO_CRYSTAL = {
    "id": "test-molecule-into-crystal", "name": "A molecule handed to a crystal task",
    "steps": [
        {"id": "read", "task": "structure.inspect", "model": "chemistryai-structure-tools",
         "inputs": {"structure": WATER, "format": "xyz"}},
        {"id": "supercell", "task": "structure.supercell", "model": "chemistryai-structure-tools",
         "params": {"repeat": [2, 1, 1]},
         "sources": {"structure": {"step": "read", "port": "structure"}}},
        {"id": "after", "task": "structure.inspect", "model": "chemistryai-structure-tools",
         "sources": {"structure": {"step": "supercell", "port": "structure"}}},
    ]}


@needs_chem
def test_a_hand_over_that_fails_stops_the_branch_and_says_why(tmp_path):
    """The link is allowed on paper; the actual value is not periodic, and that is caught before the model runs."""
    jm = JobManager(root=str(tmp_path))
    wf = wf_mod.parse(MOLECULE_INTO_CRYSTAL)
    assert wf_mod.validate(wf)["ok"], "this connection is only refusable once the data is in hand"
    view = run_to_completion(jm, wf)

    assert view["status"] == "failed"
    assert step_of(view, "read")["status"] == "succeeded"
    bad = step_of(view, "supercell")
    assert bad["status"] == "failed" and bad["error"]["kind"] == "incompatible_data"
    assert "needs a periodic structure" in bad["error"]["message"]
    assert bad["run"] is None, "nothing was computed with data the next step could not accept"
    skipped = step_of(view, "after")
    assert skipped["status"] == "skipped" and skipped["error"]["kind"] == "dependency_failed"
    assert "Nothing was guessed" in skipped["error"]["message"]


@needs_chem
def test_a_rerun_keeps_the_steps_that_already_worked(tmp_path):
    jm = JobManager(root=str(tmp_path))
    first = run_to_completion(jm, wf_mod.parse(MOLECULE_INTO_CRYSTAL))
    assert first["status"] == "failed"
    ran_at = step_of(first, "read")["run"]["run_id"]

    second = jm.rerun_workflow(first["id"])
    deadline = time.time() + 300
    while second["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        second = jm.view(second["id"])

    kept = step_of(second, "read")
    assert kept["status"] == "reused" and kept["run"]["run_id"] == ran_at, "the model was not run a second time"
    assert kept["reused_from"] == first["id"]
    assert os.path.exists(os.path.join(str(tmp_path), second["id"], "read__summary.txt"))
    assert step_of(second, "supercell")["status"] == "failed"      # still wrong, so still tried again
    assert "kept from the earlier run" in " ".join(second["notes"])


@needs_chem
def test_a_rerun_of_a_changed_step_runs_it_again(tmp_path):
    jm = JobManager(root=str(tmp_path))
    first = run_to_completion(jm, wf_mod.parse(MOLECULE_INTO_CRYSTAL))
    second = jm.rerun_workflow(first["id"], overrides={"read": {"inputs": {"structure": NACL, "format": "cif"}}})
    deadline = time.time() + 300
    while second["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        second = jm.view(second["id"])
    assert second["status"] == "succeeded", second["error"]
    # the first step was configured differently, so it could not be kept, and the rest now works
    assert step_of(second, "read")["status"] == "succeeded"
    assert step_of(second, "supercell")["run"]["outputs"]["structure"]["n_atoms"] == 16
    assert step_of(second, "after")["run"]["outputs"]["periodic"] is True


def test_a_workflow_whose_model_cannot_run_here_is_refused_before_anything_starts(tmp_path):
    jm = JobManager(root=str(tmp_path))
    wf = wf_mod.parse({"name": "x", "steps": [
        {"id": "a", "task": "atomistic.single_point", "model": "chgnet-0.3.0",
         "inputs": {"structure": NACL, "format": "cif"}}]})
    if env_available("chgnet"):
        pytest.skip("the 'chgnet' environment is built here, so this refusal cannot be provoked")
    with pytest.raises(JobRejected) as e:
        jm.submit_workflow(wf)
    assert e.value.status == 409 and "Step 'a' cannot run" in e.value.detail["message"]


@needs_chem
def test_a_typo_in_the_first_step_is_reported_before_the_queue(tmp_path):
    jm = JobManager(root=str(tmp_path))
    wf = wf_mod.parse({"name": "x", "steps": [
        {"id": "a", "task": "molecule.descriptors", "model": "rdkit-descriptors",
         "inputs": {"smiles": "this is not a smiles"}}]})
    with pytest.raises(JobRejected) as e:
        jm.submit_workflow(wf)
    assert e.value.status == 422 and "smiles" in e.value.detail["fields"]


# --------------------------------------------------------------------------- through the website


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_the_site_lists_the_workflows_with_their_order(client):
    body = client.get("/api/workflows").json()
    assert body["count"] >= 3
    chem = next(w for w in body["workflows"] if w["id"] == "chemistry-molecule-energetics")
    assert chem["runnable"] and chem["disciplines"] == ["chemistry"]
    assert chem["order"][0] == ["conformer", "descriptors"]


def test_the_site_can_ask_what_may_come_next(client):
    body = client.get("/api/workflows/compatibility", params={"after": "bio.protein_design"}).json()
    seqs = {(n["from_port"], n["task"]) for n in body["next"]}
    assert ("best_sequence", "bio.sequence_analysis") in seqs
    assert ("native_sequence", "bio.sequence_alignment") in seqs
    assert not any(n["task"].startswith("atomistic.") for n in body["next"])


def test_the_site_explains_a_refusal_rather_than_hiding_it(client):
    g = client.get("/api/workflows/compatibility").json()
    pairs = {(r["from"], r["to"]): r for r in g["refusals"]}
    assert ("smiles", "structure.atomic") in pairs
    assert "conformer" in pairs[("smiles", "structure.atomic")]["instead"]
    assert ("structure.atomic", "smiles") in pairs


def test_a_task_page_says_what_it_publishes_and_what_it_can_be_given(client):
    detail = client.get("/api/tasks/atomistic.relax").json()
    assert [p["name"] for p in detail["publishes"]] == ["structure"]
    assert detail["publishes"][0]["kind_units"] == "Angstrom"
    assert any(s["field"] == "structure" for s in detail["accepts_from_other_steps"])


def test_the_site_refuses_an_invalid_definition_with_the_reasons(client):
    r = client.post("/api/workflows/run", json={"workflow": {"name": "bad", "steps": [
        {"id": "a", "task": "atomistic.relax", "model": "gfn2-xtb"}]}})
    assert r.status_code == 422
    body = r.json()
    assert body["kind"] == "invalid_workflow"
    assert "none is typed in or taken from an earlier step" in " ".join(body["validation"]["steps"][0]["problems"])


def test_saving_through_the_site_then_deleting_it(client):
    doc = {"id": "api-test-workflow", "name": "Saved by the test", "steps": [
        {"id": "a", "task": "molecule.descriptors", "model": "rdkit-descriptors", "inputs": {"smiles": "CCO"}}]}
    client.delete("/api/workflows/api-test-workflow")
    created = client.post("/api/workflows", json={"workflow": doc})
    assert created.status_code == 201 and created.json()["runnable"]
    assert any(w["id"] == "api-test-workflow" for w in client.get("/api/workflows").json()["workflows"])
    assert client.delete("/api/workflows/api-test-workflow").status_code == 200
    assert client.delete("/api/workflows/api-test-workflow").status_code == 404


def test_running_one_model_on_its_own_is_unchanged(client):
    """The workflow layer is an addition: the single-model path still answers exactly as before."""
    r = client.post("/api/jobs", json={"task": "molecule.descriptors", "model_ids": ["rdkit-descriptors"],
                                       "inputs": {"smiles": "CCO"}})
    assert r.status_code in (202, 409)          # 409 only where the 'chem' environment is not built
    if r.status_code == 202:
        assert r.json()["kind"] == "run" and "steps" not in r.json()
