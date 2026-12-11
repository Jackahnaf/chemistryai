"""Real execution tests. These run the actual models in their isolated environments."""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai.comparison import compare  # noqa: E402
from chemistryai.registry import get_registry  # noqa: E402
from chemistryai.runner import get_runner  # noqa: E402

CIF = open(os.path.join(ROOT, "examples", "Si_diamond.cif")).read()
XYZ = open(os.path.join(ROOT, "examples", "water_dimer.xyz")).read()
runner = get_runner()


def test_rdkit_descriptors():
    r = runner.run("rdkit-descriptors", "molecule.descriptors", {"smiles": "CCO"})
    assert r.ok, r.error
    assert abs(r.outputs["molecular_weight"]["value"] - 46.069) < 0.01
    assert r.outputs["canonical_smiles"] == "CCO"


def test_invalid_smiles_is_rejected_not_guessed():
    r = runner.run("rdkit-descriptors", "molecule.descriptors", {"smiles": "not_a_molecule("})
    assert not r.ok and r.error["kind"] == "invalid_input"


def test_molecule_model_rejects_periodic_input():
    r = runner.run("ani-2x", "atomistic.single_point", {"structure": CIF, "format": "cif"})
    assert not r.ok and r.error["kind"] == "invalid_input"


def test_element_coverage_enforced():
    r = runner.run("ani-2x", "atomistic.single_point", {"smiles": "CCBr"})
    assert not r.ok and "outside this model's supported set" in r.error["message"]


def test_xtb_energy_and_relaxation():
    sp = runner.run("gfn2-xtb", "atomistic.single_point", {"structure": XYZ, "format": "xyz"})
    assert sp.ok, sp.error
    rel = runner.run("gfn2-xtb", "atomistic.relax", {"structure": XYZ, "format": "xyz"}, {"fmax": 0.05})
    assert rel.ok, rel.error
    assert rel.outputs["energy"]["value"] <= sp.outputs["energy"]["value"] + 1e-6
    assert rel.outputs["relaxation_energy"]["value"] <= 0


@pytest.mark.parametrize("model_id", ["chgnet-0.3.0", "mace-mp-0-medium", "sevennet-0", "mattersim-v1-1m", "tensornet-matpes-pbe"])
def test_universal_potentials_single_point(model_id):
    r = runner.run(model_id, "atomistic.single_point", {"structure": CIF, "format": "cif"})
    assert r.ok, r.error
    assert r.outputs["energy"]["unit"] == "eV"
    assert len(r.outputs["forces"]["value"]) == 8
    assert "stress" in r.outputs
    assert r.versions, "every run must report package versions"


def test_chgnet_magmoms():
    r = runner.run("chgnet-0.3.0", "materials.magmom", {"structure": CIF, "format": "cif"})
    assert r.ok, r.error
    assert len(r.outputs["magmoms"]["value"]) == 8


def test_pyscf_reference():
    r = runner.run("pyscf-dft", "atomistic.single_point", {"smiles": "O"}, {"xc": "pbe0", "basis": "def2-svp"})
    assert r.ok, r.error
    assert r.outputs["method"] == "DFT/PBE0"
    assert r.outputs["homo_lumo_gap"]["value"] > 0


def test_pyscf_rejects_unknown_basis():
    r = runner.run("pyscf-dft", "atomistic.single_point", {"smiles": "O"}, {"basis": "made-up-basis"})
    assert not r.ok and r.error["kind"] == "invalid_input"


def test_admet_panel():
    r = runner.run("admet-ai", "molecule.admet", {"smiles": "CC(=O)Oc1ccccc1C(=O)O"})
    assert r.ok, r.error
    assert "hERG" in r.outputs["endpoints"]
    assert r.outputs["endpoints"]["Solubility_AqSolDB"]["unit"] == "log10(mol/L)"
    assert r.warnings


def test_rxnmapper():
    r = runner.run("rxnmapper", "reaction.atom_mapping", {"reaction_smiles": "CCO.CC(=O)O>>CCOC(C)=O"})
    assert r.ok, r.error
    assert ":" in r.outputs["mapped_reaction_smiles"]


def test_model_refuses_task_it_does_not_execute():
    r = runner.run("orb-v3", "molecule.solubility", {"smiles": "CCO"})
    assert not r.ok and r.error["kind"] == "unsupported_task"


def test_parked_model_is_not_in_active_registry():
    """Models blocked by the sandbox are parked in registry/pending, never silently runnable."""
    import pytest
    with pytest.raises(KeyError):
        runner.run("aizynthfinder", "reaction.retrosynthesis", {"smiles": "CCO"})


def test_comparison_flags_incompatible_contexts():
    """Same task, different geometries: the comparison must refuse to compare."""
    a = runner.run("gfn2-xtb", "atomistic.single_point", {"smiles": "CCO"})
    b = runner.run("gfn1-xtb", "atomistic.single_point", {"smiles": "CCC"})
    out = compare("atomistic.single_point", [a, b])
    f = [x for x in out["fields"] if x["path"] == "max_force.value"][0]
    assert f["comparable"] is False
    assert "geometry" in f["not_comparable_reason"]


def test_comparison_allows_same_geometry():
    a = runner.run("gfn2-xtb", "atomistic.single_point", {"smiles": "CCO"})
    b = runner.run("gfn1-xtb", "atomistic.single_point", {"smiles": "CCO"})
    out = compare("atomistic.single_point", [a, b])
    f = [x for x in out["fields"] if x["path"] == "max_force.value"][0]
    assert f["comparable"] is True
    assert any("different reference levels of theory" in n for n in out["notes"])
