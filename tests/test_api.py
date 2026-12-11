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
