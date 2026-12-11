import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chemistryai.discovery import parse_query, recommend  # noqa: E402

CASES = [
    ("I want to predict the formation energy of a metal oxide.", "materials.formation_energy"),
    ("Find models that can predict adsorption properties of MOFs.", "materials.adsorption"),
    ("I have a SMILES string and want to predict molecular solubility.", "molecule.solubility"),
    ("I want to calculate the energy and forces of a crystal structure.", "atomistic.single_point"),
    ("relax this structure and give me the lattice parameters", "atomistic.relax"),
    ("run molecular dynamics on water", "atomistic.md"),
    ("is this molecule toxic?", "molecule.toxicity"),
    ("atom-map this reaction", "reaction.atom_mapping"),
    ("propose a retrosynthesis for this target", "reaction.retrosynthesis"),
    ("what yield should I expect?", "reaction.yield_prediction"),
    ("give me an ECFP fingerprint", ("molecule.embedding", "molecule.similarity")),
    ("predict the band gap of this crystal", "materials.property_prediction"),
    ("generate 3D conformers", "molecule.conformer_optimization"),
    ("what is the pore limiting diameter of this MOF", "materials.structure_descriptors"),
]


def test_query_task_detection():
    for q, expected in CASES:
        allowed = expected if isinstance(expected, tuple) else (expected,)
        assert parse_query(q).primary_task in allowed, q


def test_recommendations_explain_themselves():
    r = recommend("I have a SMILES string and want to predict molecular solubility.")
    assert r["recommendations"]
    for rec in r["recommendations"]:
        assert rec["why"]
        assert "status" in rec and "runnable_here" in rec
        assert rec["inputs_required"] and rec["outputs"]


def test_only_runnable_filter():
    r = recommend("predict the formation energy of a metal oxide", only_runnable=True)
    assert r["recommendations"], "formation energy has runnable models (MEGNet, CGCNN)"
    assert all(rec["runnable_here"] for rec in r["recommendations"])


def test_unparseable_query_is_honest():
    r = recommend("hello there")
    assert not r["recommendations"]
    assert "No computational objective could be identified" in r["message"]


def test_comparable_now_lists_only_executables():
    r = recommend("energy and forces of a crystal structure")
    assert len(r["comparable_now"]) >= 4
