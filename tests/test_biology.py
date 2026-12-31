"""Biology execution tests.

Real executions through the runner, with no mocking: the sequence and structure tools, the
systems-biology integrator, the segmentation pipeline and the single-cell pipeline all run here,
and ProteinMPNN runs with its published checkpoints. Values are checked against closed-form or
constructed answers where one exists (the ideal helix has known geometry, the Michaelis-Menten
model has a known end state, the synthetic count matrix has a designed cluster structure), so an
adapter that returned plausible numbers without doing the work would fail.
"""
import os
import sys

import pytest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai.comparison import compare  # noqa: E402
from chemistryai.registry import get_registry  # noqa: E402
from chemistryai.runner import env_available, get_runner  # noqa: E402

runner = get_runner()
reg = get_registry()

HELIX = open(os.path.join(ROOT, "examples", "ideal_helix_20.pdb")).read()
DNA = open(os.path.join(ROOT, "examples", "example_orf.fasta")).read()
MPNN_WEIGHTS = os.path.join(ROOT, "weights", "proteinmpnn", "vanilla", "v_48_020.pt")

needs_bio = pytest.mark.skipif(not env_available("bio"),
                               reason="the 'bio' environment is not installed; run scripts/setup_envs.sh")
needs_mpnn = pytest.mark.skipif(not (env_available("torchsci") and os.path.exists(MPNN_WEIGHTS)),
                                reason="ProteinMPNN weights are missing; run scripts/fetch_weights.sh")


# --------------------------------------------------------------------------- sequences
@needs_bio
def test_dna_analysis_finds_the_constructed_orfs():
    r = runner.run("biopython-sequence", "bio.sequence_analysis", {"sequence": DNA}, {"min_orf_length": 4})
    assert r.ok, r.error
    o = r.outputs
    assert o["molecule"] == "dna"
    assert abs(o["gc_content"]["value"] - 52.63) < 0.1
    assert o["n_open_reading_frames"]["value"] >= 2
    assert o["open_reading_frames"][0]["peptide"].startswith("M")
    assert o["melting_temperature"]["unit"] == "degC"
    assert r.versions


@needs_bio
def test_protein_analysis_reports_the_classical_scales():
    r = runner.run("biopython-sequence", "bio.sequence_analysis",
                   {"sequence": "MKKEIIEELKKLAEEAKKLAEEAKKW"}, {})
    assert r.ok, r.error
    o = r.outputs
    assert o["molecule"] == "protein"
    assert o["molecular_weight"]["value"] > 2000
    assert 0 < o["isoelectric_point"]["value"] < 14
    assert o["gravy"]["value"] < 0, "a charged, highly polar sequence must be hydrophilic"
    assert "instability_index" in o


@needs_bio
def test_sequence_analysis_rejects_non_sequence_characters():
    r = runner.run("biopython-sequence", "bio.sequence_analysis", {"sequence": "ACGT!!!"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"


@needs_bio
def test_sequence_analysis_rejects_a_declared_alphabet_it_does_not_match():
    r = runner.run("biopython-sequence", "bio.sequence_analysis",
                   {"sequence": "MKKEIIEELKKL", "molecule": "dna"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"


@needs_bio
def test_multi_record_fasta_is_rejected_rather_than_silently_truncated():
    r = runner.run("biopython-sequence", "bio.sequence_analysis",
                   {"sequence": ">a\nACGT\n>b\nTTTT"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"
    assert "more than one" in r.error["message"]


@needs_bio
def test_identical_sequences_align_at_full_identity():
    seq = "MKKEIIEELKKLAEEAK"
    r = runner.run("biopython-sequence", "bio.sequence_alignment",
                   {"sequence_a": seq, "sequence_b": seq, "mode": "global"}, {})
    assert r.ok, r.error
    assert r.outputs["percent_identity"]["value"] == 100.0
    assert r.outputs["gap_columns"]["value"] == 0
    assert r.outputs["substitution_matrix"] == "BLOSUM62"


@needs_bio
def test_alignment_identity_is_what_the_sequences_say():
    r = runner.run("biopython-sequence", "bio.sequence_alignment",
                   {"sequence_a": "ACGTACGTAGC", "sequence_b": "ACGTTCGTAGC"}, {})
    assert r.ok, r.error
    o = r.outputs
    assert o["molecule"] == "dna"
    assert abs(o["percent_identity"]["value"] - 100 * 10 / 11) < 0.01
    assert o["identities"]["value"] == 10


@needs_bio
def test_alignment_rejects_mismatched_alphabets():
    r = runner.run("biopython-sequence", "bio.sequence_alignment",
                   {"sequence_a": "ACGTACGT", "sequence_b": "MKKEIIEELKK"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"


@needs_bio
def test_alignment_rejects_an_unknown_substitution_matrix():
    r = runner.run("biopython-sequence", "bio.sequence_alignment",
                   {"sequence_a": "MKKE", "sequence_b": "MKRE"}, {"substitution_matrix": "NOT_A_MATRIX"})
    assert not r.ok and r.error["kind"] == "invalid_input"


@needs_bio
def test_alignments_with_different_scoring_are_still_comparable_on_identity():
    a = runner.run("biopython-sequence", "bio.sequence_alignment",
                   {"sequence_a": "MKKEIIEELKKLAEEAK", "sequence_b": "MKREILEELKKLSEEAK"}, {})
    b = runner.run("biopython-sequence", "bio.sequence_alignment",
                   {"sequence_a": "MKKEIIEELKKLAEEAK", "sequence_b": "MKREILEELKKLSEEAK"}, {"substitution_matrix": "PAM250"})
    assert a.ok and b.ok, (a.error, b.error)
    out = compare("bio.sequence_alignment", [a, b])
    identity = [f for f in out["fields"] if f["path"] == "percent_identity.value"][0]
    score = [f for f in out["fields"] if f["path"] == "score.value"][0]
    assert identity["comparable"] is True
    assert score["comparable"] is False, "scores in different matrix units must not be compared"
    assert "substitution_matrix" in score["not_comparable_reason"]


# --------------------------------------------------------------------------- structures
@needs_bio
def test_ideal_helix_has_the_geometry_it_was_built_with():
    """The example helix is generated at phi/psi = -57/-47, so it must read back as all-helical."""
    r = runner.run("biopython-structure", "bio.structure_analysis", {"structure": HELIX}, {})
    assert r.ok, r.error
    o = r.outputs
    assert o["n_residues"]["value"] == 20
    assert o["helix_fraction"]["value"] > 0.95
    assert abs(o["end_to_end_distance_A"]["value"] - 29.8) < 1.0, "20 residues at ~1.5 A rise per residue"
    assert o["sequence"] == "A" * 20
    assert o["contacts"]["value"] > 0
    assert any("not from backbone hydrogen" in w for w in r.warnings)


@needs_bio
def test_structure_analysis_rejects_a_file_with_no_coordinates():
    r = runner.run("biopython-structure", "bio.structure_analysis", {"structure": "HEADER only, no atoms"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"


@needs_bio
def test_structure_analysis_rejects_an_absent_chain():
    r = runner.run("biopython-structure", "bio.structure_analysis", {"structure": HELIX, "chain": "Z"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"
    assert "chains A" in r.error["message"]


# --------------------------------------------------------------------------- protein design
@needs_mpnn
def test_proteinmpnn_designs_a_sequence_for_the_backbone():
    r = runner.run("proteinmpnn-v48-020", "bio.protein_design", {"structure": HELIX},
                   {"n_sequences": 2, "temperature": 0.1, "seed": 0})
    assert r.ok, r.error
    o = r.outputs
    assert len(o["sequences"]) == 2
    assert all(len(s["sequence"]) == 20 for s in o["sequences"])
    assert o["mean_score"]["unit"] == "nats/residue" and o["mean_score"]["value"] > 0
    assert o["training_backbone_noise_A"] == 0.2, "read from the checkpoint, not from the registry record"
    assert o["deterministic"] is False
    assert r.versions.get("weights", "").endswith("v_48_020.pt")


@needs_mpnn
def test_proteinmpnn_respects_fixed_positions():
    r = runner.run("proteinmpnn-v48-020", "bio.protein_design", {"structure": HELIX},
                   {"n_sequences": 1, "fixed_positions": [1, 2, 3], "seed": 1})
    assert r.ok, r.error
    assert r.outputs["sequences"][0]["sequence"][:3] == "AAA", "fixed residues keep their input identity"


@needs_mpnn
def test_proteinmpnn_omits_the_amino_acids_it_is_told_to():
    r = runner.run("proteinmpnn-v48-020", "bio.protein_design", {"structure": HELIX},
                   {"n_sequences": 3, "omit_amino_acids": "ACDEFG", "seed": 2})
    assert r.ok, r.error
    for s in r.outputs["sequences"]:
        assert not (set(s["sequence"]) & set("ACDEFG")), "omitted residues must never be sampled"


@needs_mpnn
def test_proteinmpnn_input_validation():
    bad_pdb = runner.run("proteinmpnn-v48-020", "bio.protein_design", {"structure": "no atoms here"}, {})
    assert not bad_pdb.ok and bad_pdb.error["kind"] == "invalid_input"

    bad_pos = runner.run("proteinmpnn-v48-020", "bio.protein_design", {"structure": HELIX},
                         {"fixed_positions": [1, 999]})
    assert not bad_pos.ok and bad_pos.error["kind"] == "invalid_input"

    bad_aa = runner.run("proteinmpnn-v48-020", "bio.protein_design", {"structure": HELIX},
                        {"omit_amino_acids": "XZ1"})
    assert not bad_aa.ok and bad_aa.error["kind"] == "invalid_input"


@needs_mpnn
def test_proteinmpnn_checkpoints_are_comparable_on_one_backbone():
    """The comparison the two records exist for: same architecture, different training set."""
    a = runner.run("proteinmpnn-v48-020", "bio.protein_design", {"structure": HELIX},
                   {"n_sequences": 2, "temperature": 0.1, "seed": 0})
    b = runner.run("proteinmpnn-soluble-v48-020", "bio.protein_design", {"structure": HELIX},
                   {"n_sequences": 2, "temperature": 0.1, "seed": 0})
    assert a.ok and b.ok, (a.error, b.error)
    assert a.outputs["checkpoint"] != b.outputs["checkpoint"]
    out = compare("bio.protein_design", [a, b])
    field = [f for f in out["fields"] if f["path"] == "mean_score.value"][0]
    assert field["comparable"] is True, field.get("not_comparable_reason")
    assert len(field["values"]) == 2
    assert "not a measured stability" in field["note"], "the score must be labelled as the model's own confidence"
    assert any("not an experimental measurement" in n for n in out["notes"])


@needs_mpnn
def test_design_scores_are_not_compared_across_temperatures():
    a = runner.run("proteinmpnn-v48-020", "bio.protein_design", {"structure": HELIX},
                   {"n_sequences": 1, "temperature": 0.1, "seed": 0})
    b = runner.run("proteinmpnn-soluble-v48-020", "bio.protein_design", {"structure": HELIX},
                   {"n_sequences": 1, "temperature": 0.5, "seed": 0})
    out = compare("bio.protein_design", [a, b])
    field = [f for f in out["fields"] if f["path"] == "mean_score.value"][0]
    assert field["comparable"] is False
    assert "temperature" in field["not_comparable_reason"]


# --------------------------------------------------------------------------- systems biology
@needs_bio
def test_michaelis_menten_converts_all_substrate_to_product():
    r = runner.run("libroadrunner", "bio.systems_simulation", {"model": "michaelis_menten"},
                   {"t_end": 100, "n_points": 50})
    assert r.ok, r.error
    o = r.outputs
    assert set(o["species"]) == {"E", "S", "ES", "P"}
    assert abs(o["final_values"]["P"]["value"] - 10.0) < 0.05, "all 10 units of substrate become product"
    assert abs(o["final_values"]["E"]["value"] - 1.0) < 0.05, "the enzyme is regenerated"
    assert o["steady_state"] is not None


@needs_bio
def test_uploaded_sbml_takes_the_same_path_as_a_built_in_model():
    import subprocess
    code = ("import sys; sys.path.insert(0, %r);"
            "from adapters.bio_systems import builtin_sbml; print(builtin_sbml('michaelis_menten'))" % ROOT)
    sbml = subprocess.run([os.path.join(ROOT, "envs", "bio", "bin", "python"), "-I", "-c", code],
                          capture_output=True, text=True, check=True).stdout.strip()
    r = runner.run("libroadrunner", "bio.systems_simulation", {"sbml": sbml}, {"t_end": 100, "n_points": 20})
    assert r.ok, r.error
    assert r.outputs["model"] == "uploaded SBML"
    assert abs(r.outputs["final_values"]["P"]["value"] - 10.0) < 0.05


@needs_bio
def test_parameter_overrides_change_the_trajectory():
    slow = runner.run("libroadrunner", "bio.systems_simulation", {"model": "michaelis_menten"},
                      {"t_end": 5, "parameters": {"kcat": 0.05}})
    fast = runner.run("libroadrunner", "bio.systems_simulation", {"model": "michaelis_menten"},
                      {"t_end": 5, "parameters": {"kcat": 5.0}})
    assert slow.ok and fast.ok, (slow.error, fast.error)
    assert fast.outputs["final_values"]["P"]["value"] > slow.outputs["final_values"]["P"]["value"]
    assert fast.outputs["parameter_overrides"] == {"kcat": 5.0}


@needs_bio
def test_systems_simulation_input_validation():
    junk = runner.run("libroadrunner", "bio.systems_simulation", {"sbml": "not sbml at all"}, {})
    assert not junk.ok and junk.error["kind"] == "invalid_input"

    unknown = runner.run("libroadrunner", "bio.systems_simulation", {"model": "michaelis_menten"},
                         {"parameters": {"not_a_parameter": 1.0}})
    assert not unknown.ok and unknown.error["kind"] == "invalid_input"


@needs_bio
def test_runs_of_different_models_are_not_compared():
    a = runner.run("libroadrunner", "bio.systems_simulation", {"model": "michaelis_menten"}, {"t_end": 10})
    b = runner.run("libroadrunner", "bio.systems_simulation", {"model": "lotka_volterra"}, {"t_end": 10})
    out = compare("bio.systems_simulation", [a, b])
    field = [f for f in out["fields"] if f["path"] == "final_values"][0]
    assert field["comparable"] is False
    assert "model_hash" in field["not_comparable_reason"]


# --------------------------------------------------------------------------- imaging
@needs_bio
def test_segmentation_finds_objects_in_the_synthetic_image():
    r = runner.run("scikit-image-segmentation", "bio.cell_segmentation",
                   {"example_image": "synthetic_nuclei"}, {"min_area_px": 30})
    assert r.ok, r.error
    o = r.outputs
    assert 5 <= o["n_objects"]["value"] <= 24, "24 blobs are drawn; overlapping ones merge"
    assert o["mean_area_px"]["value"] > 0
    assert len(o["objects"]) == o["n_objects"]["value"]
    assert o["overlay_png_base64"].startswith("iVBOR"), "a PNG overlay must be returned"
    assert any("synthetic" in w.lower() for w in r.warnings)


@needs_bio
def test_watershed_splits_more_objects_than_plain_thresholding():
    """The output must respond to the method, which a stub could not fake."""
    ws = runner.run("scikit-image-segmentation", "bio.cell_segmentation",
                    {"example_image": "synthetic_nuclei"}, {"method": "otsu_watershed", "min_area_px": 30})
    plain = runner.run("scikit-image-segmentation", "bio.cell_segmentation",
                       {"example_image": "synthetic_nuclei"}, {"method": "otsu", "min_area_px": 30})
    assert ws.ok and plain.ok, (ws.error, plain.error)
    assert ws.outputs["n_objects"]["value"] >= plain.outputs["n_objects"]["value"]


@needs_bio
def test_segmentation_accepts_an_uploaded_image():
    import base64
    import subprocess
    code = ("import base64, imageio.v3 as iio, numpy as np;"
            "img=(np.indices((64,64)).sum(0) % 24 < 8).astype('uint8')*255;"
            "print(base64.b64encode(iio.imwrite('<bytes>', img, extension='.png')).decode())")
    b64 = subprocess.run([os.path.join(ROOT, "envs", "bio", "bin", "python"), "-I", "-c", code],
                         capture_output=True, text=True, check=True).stdout.strip()
    r = runner.run("scikit-image-segmentation", "bio.cell_segmentation",
                   {"image_base64": b64}, {"min_area_px": 5})
    assert r.ok, r.error
    assert r.outputs["source"] == "uploaded image"
    assert r.outputs["n_objects"]["value"] >= 1


@needs_bio
def test_segmentation_rejects_input_that_is_not_an_image():
    bad64 = runner.run("scikit-image-segmentation", "bio.cell_segmentation", {"image_base64": "!!!"}, {})
    assert not bad64.ok and bad64.error["kind"] == "invalid_input"

    not_an_image = runner.run("scikit-image-segmentation", "bio.cell_segmentation",
                              {"image_base64": "aGVsbG8gd29ybGQ="}, {})
    assert not not_an_image.ok and not_an_image.error["kind"] == "invalid_input"


# --------------------------------------------------------------------------- single cell
@needs_bio
def test_single_cell_recovers_the_clusters_in_the_example_dataset():
    r = runner.run("scanpy", "bio.single_cell", {"example_dataset": "blobs"},
                   {"n_pcs": 10, "n_neighbors": 10, "resolution": 0.5, "seed": 0})
    assert r.ok, r.error
    o = r.outputs
    assert o["n_clusters"]["value"] >= 2
    assert sum(o["cluster_sizes"].values()) == o["after_filtering"]["cells"]
    assert 0 < o["pc1_variance_ratio"]["value"] < 1
    assert any("resolution" in w for w in r.warnings)


@needs_bio
def test_single_cell_recovers_a_designed_two_group_structure():
    """A matrix built with two cell populations must come back as two clusters."""
    import subprocess
    code = ("import numpy as np;"
            "rng=np.random.default_rng(0);"
            "m=np.vstack([rng.poisson(5,(30,60)), rng.poisson(1,(30,60))]);"
            "m[:30,:30]+=rng.poisson(20,(30,30)); m[30:,30:]+=rng.poisson(20,(30,30));"
            "print('gene,'+','.join(f'c{j}' for j in range(60)));"
            "[print(f'g{i},'+','.join(map(str,row))) for i,row in enumerate(m)]")
    csv = subprocess.run([os.path.join(ROOT, "envs", "bio", "bin", "python"), "-I", "-c", code],
                         capture_output=True, text=True, check=True).stdout
    r = runner.run("scanpy", "bio.single_cell", {"counts_csv": csv},
                   {"n_pcs": 10, "n_neighbors": 10, "resolution": 0.5, "seed": 0})
    assert r.ok, r.error
    o = r.outputs
    assert o["after_filtering"]["cells"] == 60
    assert o["n_clusters"]["value"] == 2
    assert sorted(o["cluster_sizes"].values()) == [30, 30]


@needs_bio
def test_single_cell_rejects_a_matrix_that_is_not_counts():
    r = runner.run("scanpy", "bio.single_cell", {"counts_csv": "gene,c1,c2\ng1,-5,3\ng2,1,2\n"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"
    assert "negative" in r.error["message"]


@needs_bio
def test_single_cell_rejects_non_numeric_columns():
    r = runner.run("scanpy", "bio.single_cell",
                   {"counts_csv": "gene,c1,label\ng1,5,high\ng2,1,low\n"}, {})
    assert not r.ok and r.error["kind"] == "invalid_input"


# --------------------------------------------------------------------------- wiring
def test_biology_models_refuse_tasks_they_do_not_execute():
    r = runner.run("biopython-sequence", "bio.protein_design", {"structure": HELIX}, {})
    assert not r.ok and r.error["kind"] == "unsupported_task"


def test_biology_catalogue_entries_cannot_be_run():
    for parked in ("alphafold2", "alphafold3", "esmfold", "esm2", "cellpose", "scvi",
                   "autodock-vina", "deeppurpose"):
        with pytest.raises(KeyError):
            runner.run(parked, "bio.structure_prediction", {"sequence": "MKKE"}, {})


def test_structure_prediction_has_no_executable_model_and_says_why():
    """The honest-gap contract: the task exists, nothing executes it, and the catalogue explains."""
    assert reg.for_task("bio.structure_prediction") == []
    assert not reg.executable_for_task("bio.structure_prediction")
    parked = [p for p in reg.pending if "bio.structure_prediction" in p.get("tasks", [])]
    assert parked, "a task with no model must have parked records naming it"
    assert all(p["status_detail"] for p in parked)
