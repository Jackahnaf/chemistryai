import os
import sys

from fastapi.testclient import TestClient

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from chemistryai.api import app  # noqa: E402

client = TestClient(app)


def test_health():
    d = client.get("/api/health").json()
    assert d["status"] == "ok" and d["registry"]["total"] >= 25


def test_meta_exposes_filters():
    d = client.get("/api/meta").json()
    assert d["categories"] and d["input_types"] and d["tasks"]
    assert set(d["statuses"]) == {"working"}


def test_filtering():
    all_models = client.get("/api/models").json()["count"]
    runnable = client.get("/api/models?runnable=true").json()["count"]
    mats = client.get("/api/models?category=Computational+materials+science").json()["count"]
    assert 0 < runnable <= all_models and mats > 0  # every active model is runnable
    smiles = client.get("/api/models?input_type=SMILES").json()["models"]
    assert all("smiles" in [i.lower() for i in m["inputs"]] for m in smiles)


def test_model_detail_has_sources():
    d = client.get("/api/models/chgnet-0.3.0").json()
    assert d["paper"]["doi"] and d["metadata_sources"]
    assert d["status_description"].startswith("Runs end to end")


def test_unknown_model_404():
    assert client.get("/api/models/not-a-model").status_code == 404


def test_query_endpoint():
    d = client.post("/api/query", json={"query": "predict aqueous solubility from SMILES"}).json()
    assert d["task"]["id"] == "molecule.solubility"
    assert any(r["runnable_here"] for r in d["recommendations"])


def test_run_endpoint_and_error_status():
    ok = client.post("/api/run", json={"model_id": "rdkit-descriptors", "task": "molecule.descriptors",
                                       "inputs": {"smiles": "CCO"}})
    assert ok.status_code == 200 and ok.json()["ok"]
    bad = client.post("/api/run", json={"model_id": "rdkit-descriptors", "task": "molecule.descriptors",
                                        "inputs": {"smiles": "???("}})
    assert bad.status_code == 422 and not bad.json()["ok"]


def test_compare_endpoint():
    d = client.post("/api/compare", json={"model_ids": ["esol-delaney", "admet-ai"],
                                          "task": "molecule.solubility",
                                          "inputs": {"smiles": "CC(=O)Oc1ccccc1C(=O)O"}}).json()
    f = [x for x in d["fields"] if x["path"] == "log_solubility.value"][0]
    assert f["comparable"] and len(f["values"]) == 2
    assert any("not evidence of accuracy" in n for n in d["notes"])


def test_compare_rejects_too_many():
    r = client.post("/api/compare", json={"model_ids": ["a"] * 7, "task": "molecule.solubility", "inputs": {}})
    assert r.status_code == 400


# --------------------------------------------------------------------- disciplines
def test_meta_describes_every_discipline():
    d = client.get("/api/meta").json()
    ids = [x["id"] for x in d["disciplines"]]
    assert ids == ["chemistry", "physics", "biology"]
    for disc in d["disciplines"]:
        assert disc["description"] and disc["categories"]
        s = disc["stats"]
        assert s["models"] == s["runnable"], "the active registry holds only working models"
        assert s["tasks"] > 0
    counts = {x["id"]: x["stats"]["models"] for x in d["disciplines"]}
    assert counts["physics"] > 0 and counts["biology"] > 0


def test_models_can_be_filtered_by_discipline():
    total = client.get("/api/models").json()["count"]
    per = {}
    for disc in ("chemistry", "physics", "biology"):
        body = client.get(f"/api/models?discipline={disc}").json()
        per[disc] = body["count"]
        assert body["count"] > 0
        assert all(disc in m["disciplines"] for m in body["models"])
    assert sum(per.values()) == total, "disciplines partition the active registry"


def test_unknown_discipline_is_a_400_not_an_empty_list():
    r = client.get("/api/models?discipline=geology")
    assert r.status_code == 400
    assert "geology" in r.json()["detail"]


def test_discipline_filter_composes_with_the_other_filters():
    body = client.get("/api/models?discipline=biology&category=Protein+design").json()
    assert body["count"] >= 1
    assert all(m["category"] == "Protein design" for m in body["models"])
    assert client.get("/api/models?discipline=physics&category=Protein+design").json()["count"] == 0


def test_tasks_and_pending_models_carry_their_discipline():
    meta = client.get("/api/meta").json()
    assert {t["discipline"] for t in meta["tasks"]} == {"chemistry", "physics", "biology"}
    parked = meta["pending_models"]
    assert parked and all(p["discipline"] in ("chemistry", "physics", "biology") for p in parked)
    assert all(p["category"] and p["why"] for p in parked)
    assert {p["discipline"] for p in parked} >= {"physics", "biology"}


def test_task_detail_reports_discipline_and_who_serves_it():
    d = client.get("/api/tasks/physics.pde_solve").json()
    assert d["discipline"] == "physics"
    assert [m["id"] for m in d["models"]]
    gap = client.get("/api/tasks/bio.structure_prediction").json()
    assert gap["discipline"] == "biology" and gap["models"] == []


def test_examples_include_biological_files():
    d = client.get("/api/examples").json()
    assert any(f.endswith(".fasta") for f in d["biological"])
    assert any(f.endswith(".pdb") for f in d["biological"])


# --------------------------------------------------------------------- running the new disciplines
def test_physics_run_through_the_api():
    r = client.post("/api/run", json={"model_id": "astropy-cosmology", "task": "physics.cosmology",
                                      "inputs": {"redshift": 1.0}, "params": {"cosmology": "Planck18"}})
    assert r.status_code == 200 and r.json()["ok"], r.json()
    out = r.json()["outputs"]
    assert abs(out["luminosity_distance_Mpc"]["value"][0] - 6791.3) < 1.0


def test_biology_run_and_input_error_through_the_api():
    ok = client.post("/api/run", json={"model_id": "biopython-sequence", "task": "bio.sequence_analysis",
                                       "inputs": {"sequence": "ACGTACGTAA"}})
    assert ok.status_code == 200 and ok.json()["ok"], ok.json()
    bad = client.post("/api/run", json={"model_id": "biopython-sequence", "task": "bio.sequence_analysis",
                                        "inputs": {"sequence": "not a sequence!"}})
    assert bad.status_code == 422 and not bad.json()["ok"]
    assert bad.json()["error"]["kind"] == "invalid_input"


def test_a_catalog_only_model_cannot_be_run_through_the_api():
    r = client.post("/api/run", json={"model_id": "alphafold2", "task": "bio.structure_prediction",
                                      "inputs": {"sequence": "MKKE"}})
    assert r.status_code == 404
