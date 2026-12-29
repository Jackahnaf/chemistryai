"""Benchmarks and comparison: the measurements, the reference data and real runs.

The metric tests are arithmetic against values worked out by hand. The benchmark tests run the
real models in their real environments through the same job manager the website uses, and check
the numbers that come back against the reference the benchmark declares. A case skips only when
the environment it needs is not built on this machine.

Nothing here substitutes a value for a model's output, and nothing invents a reference.
"""
import math
import os
import sys
import time

import pytest
from fastapi.testclient import TestClient

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

from chemistryai import benchmarks as bench_mod  # noqa: E402
from chemistryai import metrics as metrics_mod  # noqa: E402
from chemistryai.api import app  # noqa: E402
from chemistryai.jobs import JobManager  # noqa: E402
from chemistryai.registry import get_registry  # noqa: E402
from chemistryai.runner import env_available  # noqa: E402

MPNN = os.path.join(ROOT, "weights", "proteinmpnn", "vanilla", "v_48_020.pt")
needs_chem = pytest.mark.skipif(not env_available("chem"), reason="'chem' environment not built")
needs_bio = pytest.mark.skipif(not env_available("bio"), reason="'bio' environment not built")
needs_physics = pytest.mark.skipif(not env_available("physics"), reason="'physics' environment not built")
needs_torch = pytest.mark.skipif(not env_available("torchsci"), reason="'torchsci' environment not built")
needs_mpnn = pytest.mark.skipif(not (env_available("torchsci") and os.path.exists(MPNN)),
                                reason="ProteinMPNN environment or weights missing")


def run_benchmark(tmp_path, benchmark_id, model_ids, cases=None, overrides=None, timeout=1800):
    bench = bench_mod.get(benchmark_id)
    wf, index = bench_mod.build_workflow(bench, model_ids, cases)
    jm = JobManager(root=str(tmp_path))
    spec = {"benchmark_id": benchmark_id, "model_ids": model_ids, "cases": cases, "index": index}
    view = jm.submit_workflow(wf, overrides, benchmark=spec)
    deadline = time.time() + timeout
    while view["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(1)
        view = jm.view(view["id"])
    assert view["status"] not in ("queued", "running"), "the comparison did not finish in time"
    report = (view.get("result") or {}).get("benchmark")
    assert report and report.get("ok"), report
    return jm, view, report


def case_of(report, case_id):
    return next(c for c in report["cases"] if c["case"] == case_id)


def metric_value(case, model_id, metric_id):
    row = next(a for a in case["accuracy"] if a["model_id"] == model_id)
    res = next(r for r in row["results"] if r["metric"] == metric_id)
    assert res["ok"], res.get("reason")
    return res.get("value", res.get("values"))


# --------------------------------------------------------------------------- the measurements


def test_error_metrics_are_the_arithmetic_they_claim():
    pred, ref = [1.0, 2.0, 4.0], [1.0, 2.0, 1.0]
    assert metrics_mod.mae(pred, ref) == pytest.approx(1.0)
    assert metrics_mod.rmse(pred, ref) == pytest.approx(math.sqrt(3.0))
    assert metrics_mod.max_abs_error(pred, ref) == pytest.approx(3.0)
    assert metrics_mod.relative_l2(pred, ref) == pytest.approx(3.0 / math.sqrt(6.0))
    assert metrics_mod.max_relative_error(pred, ref) == pytest.approx(3.0)
    assert metrics_mod.signed_error(2.5, 2.0) == pytest.approx(0.5)


def test_a_metric_refuses_data_it_cannot_measure():
    with pytest.raises(metrics_mod.MetricError, match="not sampled the same way"):
        metrics_mod.mae([1.0, 2.0], [1.0])
    with pytest.raises(metrics_mod.MetricError, match="zero everywhere"):
        metrics_mod.relative_l2([1.0], [0.0])
    with pytest.raises(metrics_mod.MetricError, match="passes through zero"):
        metrics_mod.max_relative_error([1.0], [0.0])
    with pytest.raises(metrics_mod.MetricError, match="needs an alignment first"):
        metrics_mod.sequence_identity("AAAA", "AAA")
    assert metrics_mod.compute("mae", [1.0, 2.0], [1.0])["ok"] is False


def test_precision_recall_counts_what_was_found_against_what_is_there():
    out = metrics_mod.precision_recall_f1([("+", 1, 21), ("-", 5, 30)], [("+", 1, 21), ("+", 40, 54)])
    assert out["true_positives"] == 1 and out["false_positives"] == 1 and out["false_negatives"] == 1
    assert out["precision"] == pytest.approx(0.5) and out["recall"] == pytest.approx(0.5)
    assert out["f1"] == pytest.approx(0.5)


def test_sequence_identity_is_a_percentage_of_matching_positions():
    assert metrics_mod.sequence_identity("AAAA", "AAAA") == pytest.approx(100.0)
    assert metrics_mod.sequence_identity("AAAA", "AAEE") == pytest.approx(50.0)


def test_a_metric_carries_the_unit_of_the_number_it_reports():
    assert metrics_mod.unit_for("mae", "A") == "A", "an error in angstrom is in angstrom"
    assert metrics_mod.unit_for("mae", "degree") == "degree"
    assert metrics_mod.unit_for("relative_l2", "A") == "", "a relative error is dimensionless"
    assert metrics_mod.unit_for("sequence_identity", "") == "%"
    assert metrics_mod.compute("mae", [1.0], [2.0], "A")["unit"] == "A"


def test_every_metric_says_what_it_measures_and_which_family_it_is_in():
    for m in metrics_mod.METRICS.values():
        assert m.family in metrics_mod.FAMILIES
        assert m.measures.endswith(".") and m.meaningful_when
    families = {m.family for m in metrics_mod.METRICS.values()}
    assert {"accuracy", "difference"} <= families, "accuracy and difference must be separable"


# --------------------------------------------------------------------------- the datasets


def test_every_shipped_benchmark_is_well_formed_and_sourced():
    all_b = bench_mod.load_all()
    assert len(all_b) >= 5
    assert {b.discipline for b in all_b} == {"chemistry", "physics", "biology"}
    for b in all_b:
        assert b.source.get("citation"), f"{b.id} has no citation"
        assert b.license.get("spdx") and b.license.get("note"), f"{b.id} has no licence"
        assert b.limitations, f"{b.id} states no limitations"
        assert b.reference_kind in bench_mod.REFERENCE_KINDS
        for c in b.cases:
            assert c.prediction, f"{b.id}/{c.id} does not say which quantity it is about"
            if b.reference_kind != "none":
                assert c.reference, f"{b.id}/{c.id} has no reference"


def test_a_benchmark_without_ground_truth_may_not_claim_accuracy():
    with pytest.raises(bench_mod.BenchmarkError, match="cannot declare accuracy metrics"):
        bench_mod.parse({"id": "x", "name": "x", "task": "molecule.descriptors", "description": "d",
                         "reference_kind": "none", "source": {}, "license": {}, "metrics": ["mae"],
                         "cases": [{"id": "a"}]})
    with pytest.raises(bench_mod.BenchmarkError, match="why this comparison has no ground truth"):
        bench_mod.parse({"id": "x", "name": "x", "task": "molecule.descriptors", "description": "d",
                         "reference_kind": "none", "source": {}, "license": {}, "metrics": [],
                         "cases": [{"id": "a"}]})


def test_a_difference_metric_cannot_be_passed_off_as_accuracy():
    with pytest.raises(bench_mod.BenchmarkError, match="put model-to-model ones in"):
        bench_mod.parse({"id": "x", "name": "x", "task": "molecule.descriptors", "description": "d",
                         "reference_kind": "measured", "source": {}, "license": {},
                         "metrics": ["pairwise_mae"], "cases": [{"id": "a"}]})


def test_the_design_benchmark_says_why_it_has_no_ground_truth():
    b = bench_mod.get("biology-design-agreement")
    assert b.reference_kind == "none" and not b.metrics
    assert "poly-alanine" in b.no_ground_truth_reason and "not" in b.no_ground_truth_reason


# --------------------------------------------------------------------------- who may be compared


def test_the_models_offered_are_exactly_those_that_execute_the_task():
    b = bench_mod.get("physics-pde-analytic")
    offered = {m["id"] for m in bench_mod.eligible_models(b)}
    assert offered == {m.id for m in get_registry().executable_for_task("physics.pde_solve")}
    assert offered == {"scikit-fem", "deepxde-pinn"}


def test_a_model_that_does_not_solve_the_task_cannot_be_compared_on_it():
    b = bench_mod.get("physics-pde-analytic")
    with pytest.raises(bench_mod.BenchmarkError, match="does not execute"):
        bench_mod.build_workflow(b, ["scikit-fem", "gfn2-xtb"])
    with pytest.raises(bench_mod.BenchmarkError, match="chosen twice"):
        bench_mod.build_workflow(b, ["scikit-fem", "scikit-fem"])


def test_every_model_gets_the_same_case_configuration():
    b = bench_mod.get("chemistry-diatomic-geometry")
    wf, index = bench_mod.build_workflow(b, ["gfn1-xtb", "gfn2-xtb"], ["n2"])
    assert len(wf.steps) == 2 and len({s.id for s in wf.steps}) == 2
    a, c = wf.steps
    assert a.inputs == c.inputs and a.params == c.params
    assert {v["model_id"] for v in index.values()} == {"gfn1-xtb", "gfn2-xtb"}
    assert all(not s.sources for s in wf.steps), "benchmark steps are independent of each other"


# --------------------------------------------------------------------------- reading a value


FAKE_WATER = {"structure": {"positions": [[0.0, 0.0, 0.0], [0.0, 0.757, 0.587], [0.0, -0.757, 0.587]]},
              "open_reading_frames": [{"strand": "+", "start": 1, "end": 21, "length_aa": 7},
                                      {"strand": "+", "start": 40, "end": 54, "length_aa": 5}],
              "backbone_dihedrals": [{"phi_deg": None, "psi_deg": -47.0}, {"phi_deg": -57.0, "psi_deg": -47.0}],
              "best_sequence": "AAEE"}


def test_a_distance_and_an_angle_are_read_from_the_coordinates_the_model_wrote():
    d = bench_mod.read_quantity({"kind": "distance", "atoms": [0, 1]}, FAKE_WATER)
    assert d == pytest.approx(math.hypot(0.757, 0.587))
    a = bench_mod.read_quantity({"kind": "angle", "atoms": [1, 0, 2]}, FAKE_WATER)
    assert a == pytest.approx(2 * math.degrees(math.atan2(0.757, 0.587)))


def test_a_column_skips_the_positions_that_have_no_value():
    phi = bench_mod.read_quantity({"kind": "record_column", "path": "backbone_dihedrals", "column": "phi_deg"},
                                  FAKE_WATER)
    assert phi == [-57.0], "the first residue has no phi, so it is absent rather than counted as an error"


def test_a_set_is_read_as_the_keys_the_case_names():
    s = bench_mod.read_quantity({"kind": "record_set", "path": "open_reading_frames",
                                 "keys": ["strand", "start", "end"]}, FAKE_WATER)
    assert s == [("+", 1, 21), ("+", 40, 54)]


def test_reading_a_quantity_a_run_does_not_have_says_so():
    with pytest.raises(metrics_mod.MetricError, match="no 'nowhere'"):
        bench_mod.read_quantity({"kind": "path", "path": "nowhere"}, FAKE_WATER)
    with pytest.raises(metrics_mod.MetricError, match="atoms 0 and 9"):
        bench_mod.read_quantity({"kind": "distance", "atoms": [0, 9]}, FAKE_WATER)


def test_a_closed_form_reference_is_only_used_when_the_models_agree_on_it():
    b = bench_mod.get("physics-pde-analytic")
    case = b.case("poisson_1d")
    agree = {"a": {"outputs": {"exact_solution": {"value": [0.0, 1.0]}}},
             "b": {"outputs": {"exact_solution": {"value": [0.0, 1.0]}}}}
    value, prov = bench_mod.read_reference(case, b, agree)
    assert value == [0.0, 1.0] and prov["kind"] == "closed_form" and prov["agreed_across_models"] == ["a", "b"]
    disagree = {"a": {"outputs": {"exact_solution": {"value": [0.0, 1.0]}}},
                "b": {"outputs": {"exact_solution": {"value": [0.0, 0.5]}}}}
    with pytest.raises(metrics_mod.MetricError, match="no shared ground truth"):
        bench_mod.read_reference(case, b, disagree)


# --------------------------------------------------------------------------- real comparisons


@needs_physics
@needs_torch
def test_finite_elements_and_a_pinn_measured_against_the_same_closed_form(tmp_path):
    """Both solve the same reference problem; the exact solution is the yardstick, not each other."""
    bench = bench_mod.get("physics-pde-analytic")
    _, index = bench_mod.build_workflow(bench, ["scikit-fem", "deepxde-pinn"], ["poisson_1d"])
    pinn_step = next(s for s, v in index.items() if v["model_id"] == "deepxde-pinn")
    _, view, report = run_benchmark(tmp_path, "physics-pde-analytic",
                                    ["scikit-fem", "deepxde-pinn"], ["poisson_1d"],
                                    overrides={pinn_step: {"params": {"iterations": 600}}})
    c = case_of(report, "poisson_1d")
    assert c["reference"]["kind"] == "closed_form"
    assert sorted(c["reference"]["agreed_across_models"]) == ["deepxde-pinn", "scikit-fem"]
    assert c["inputs_identical_across_models"] is True, "both solved the same boundary-value problem"
    # the network was given a shorter training budget than its default, which is a solver setting and
    # not a different problem, so it is reported as a note rather than as a mismatched input
    assert c["settings_identical_across_models"] is False
    assert [p["severity"] for p in c["problems"]] == ["note"]
    assert c["settings_per_model"]["deepxde-pinn"]["iterations"] == 600

    fem = metric_value(c, "scikit-fem", "relative_l2")
    pinn = metric_value(c, "deepxde-pinn", "relative_l2")
    # P1 finite elements are nodally exact for this equation, so their error is numerical noise
    assert fem < 1e-8, f"the finite-element solution should be exact at the nodes, got {fem}"
    assert 0 < pinn, "a network trained for a few hundred iterations is not exact"
    assert pinn > fem, "the comparison is only interesting because the two are not equally accurate"
    # and the difference between the models is reported apart from the accuracy
    diff = next(r for d in c["differences"] for r in d["results"] if r["metric"] == "pairwise_max_difference")
    assert diff["ok"] and diff["family"] == "difference"


@needs_physics
def test_the_waveguide_cutoffs_match_the_closed_form_formula(tmp_path):
    _, _, report = run_benchmark(tmp_path, "physics-waveguide-cutoff", ["scikit-fem"])
    c = case_of(report, "wr90_te")
    assert c["reference"]["value"][0] == pytest.approx(6.55714, abs=1e-5)
    assert metric_value(c, "scikit-fem", "max_relative_error") < 0.01
    predicted = next(p for p in c["predictions"] if p["model_id"] == "scikit-fem")["value"]
    assert predicted[0] == pytest.approx(6.557, abs=0.01), "the fundamental mode of WR-90"
    assert len(predicted) == 3


@needs_chem
def test_two_semi_empirical_methods_on_measured_bond_lengths(tmp_path):
    _, view, report = run_benchmark(tmp_path, "chemistry-diatomic-geometry", ["gfn2-xtb", "gfn1-xtb"])
    assert all(m["cases_completed"] == m["cases_attempted"] for m in report["models"])

    n2 = case_of(report, "n2")
    assert n2["reference"]["kind"] == "measured" and n2["reference"]["value"] == pytest.approx(1.09768)
    assert "Huber" in n2["reference"]["source"]["citation"]
    assert n2["inputs_identical_across_models"] is True
    for mid in ("gfn1-xtb", "gfn2-xtb"):
        assert abs(metric_value(n2, mid, "signed_error")) < 0.05, "a semi-empirical N2 bond within 0.05 A"

    angle = case_of(report, "water_angle")
    for mid in ("gfn1-xtb", "gfn2-xtb"):
        assert 95 < next(p["value"] for p in angle["predictions"] if p["model_id"] == mid) < 115

    # the summary never averages an angstrom with a degree
    units = {(s["model_id"], s["unit"]) for s in report["summary"]}
    assert units == {("gfn1-xtb", "A"), ("gfn1-xtb", "degree"), ("gfn2-xtb", "A"), ("gfn2-xtb", "degree")}
    for s in report["summary"]:
        if s["unit"] == "A":
            assert 0 < s["mean_absolute_error"] < 0.05, "both methods should be within tens of milliangstrom"
    assert any("not evidence" in n for n in report["notes"])


@needs_bio
def test_reading_frames_are_scored_with_precision_and_recall(tmp_path):
    _, _, report = run_benchmark(tmp_path, "biology-orf-detection", ["biopython-sequence"])
    c = case_of(report, "all_frames")
    prf = metric_value(c, "biopython-sequence", "precision_recall_f1")
    assert prf["precision"] == 1.0 and prf["recall"] == 1.0 and prf["f1"] == 1.0
    assert prf["true_positives"] == 2 and prf["false_positives"] == 0 and prf["false_negatives"] == 0
    assert c["reference"]["kind"] == "constructed"


@needs_bio
def test_the_dihedrals_of_a_structure_built_to_known_angles(tmp_path):
    _, _, report = run_benchmark(tmp_path, "biology-ideal-helix-geometry", ["biopython-structure"])
    for case_id, expected in (("phi", -57.0), ("psi", -47.0)):
        c = case_of(report, case_id)
        assert c["reference"]["value"] == expected
        assert metric_value(c, "biopython-structure", "mae") < 0.5, "the file was built at these angles"
        assert metric_value(c, "biopython-structure", "max_abs_error") < 1.0


@needs_mpnn
def test_a_comparison_without_ground_truth_reports_no_accuracy(tmp_path):
    _, _, report = run_benchmark(tmp_path, "biology-design-agreement",
                                 ["proteinmpnn-v48-020", "proteinmpnn-soluble-v48-020"])
    c = case_of(report, "ideal_helix")
    assert c["accuracy"] == [], "there is no ground truth here, so there must be no accuracy column"
    assert c["reference"] is None
    ident = next(r for d in c["differences"] for r in d["results"] if r["metric"] == "pairwise_sequence_identity")
    assert ident["ok"] and 0 <= ident["value"] <= 100 and ident["family"] == "difference"
    assert report["summary"] == [] and "do not average" in report["summary_note"]
    assert "poly-alanine" in " ".join(report["notes"])
    # the two checkpoints did design something, and from the same backbone
    assert len(c["predictions"]) == 2 and c["inputs_identical_across_models"] is True
    assert all(len(p["value"]) == 20 for p in c["predictions"])


@needs_chem
def test_the_comparison_record_holds_everything_needed_to_repeat_it(tmp_path):
    import json
    jm, view, report = run_benchmark(tmp_path, "chemistry-diatomic-geometry", ["gfn2-xtb"], ["n2", "co"])
    path = os.path.join(str(tmp_path), view["id"], "benchmark.json")
    with open(path) as fh:
        saved = json.load(fh)
    assert saved["benchmark"]["source"]["citation"] == report["benchmark"]["source"]["citation"]
    assert {m["id"] for m in saved["models"]} == {"gfn2-xtb"}
    assert saved["models"][0]["package_versions"], "the package versions the run used are recorded"
    assert [m["id"] for m in saved["metric_definitions"]], "every metric is defined in the record"
    with open(os.path.join(str(tmp_path), view["id"], "workflow.json")) as fh:
        record = json.load(fh)
    assert record["benchmark"]["benchmark_id"] == "chemistry-diatomic-geometry"
    assert all(s["model_version"] and s["software_versions"] for s in record["steps"])
    assert {f["name"] for f in view["files"]} >= {"benchmark.json", "workflow.json"}


@needs_chem
def test_rerunning_a_comparison_keeps_the_runs_and_the_report(tmp_path):
    jm, first, first_report = run_benchmark(tmp_path, "chemistry-diatomic-geometry", ["gfn2-xtb"], ["n2"])
    first_error = metric_value(case_of(first_report, "n2"), "gfn2-xtb", "signed_error")
    second = jm.rerun_workflow(first["id"])
    deadline = time.time() + 300
    while second["status"] in ("queued", "running") and time.time() < deadline:
        time.sleep(0.5)
        second = jm.view(second["id"])
    assert second["status"] == "succeeded"
    assert [s["status"] for s in second["steps"]] == ["reused"], "nothing needed computing again"
    again = second["result"]["benchmark"]
    assert again["ok"], "the report is computed again from the kept runs"
    assert metric_value(case_of(again, "n2"), "gfn2-xtb", "signed_error") == pytest.approx(first_error)
    assert second["benchmark"]["benchmark_id"] == "chemistry-diatomic-geometry"


# --------------------------------------------------------------------------- through the website


@pytest.fixture(scope="module")
def client():
    return TestClient(app)


def test_the_site_lists_benchmarks_with_their_sources_and_eligible_models(client):
    body = client.get("/api/benchmarks").json()
    assert body["count"] >= 5
    pde = next(b for b in body["benchmarks"] if b["id"] == "physics-pde-analytic")
    assert {m["id"] for m in pde["eligible_models"]} == {"scikit-fem", "deepxde-pinn"}
    assert pde["reference_kind_description"].startswith("The exact solution")
    assert body["reference_kinds"]["none"].startswith("This comparison has no ground truth")
    assert set(body["metric_families"]) == {"accuracy", "difference", "resource"}


def test_the_site_publishes_what_every_metric_means(client):
    body = client.get("/api/benchmarks/metrics").json()
    ids = {m["id"] for m in body["metrics"]}
    assert {"mae", "rmse", "relative_l2", "precision_recall_f1", "sequence_identity"} <= ids
    for m in body["metrics"]:
        assert m["measures"] and m["meaningful_when"] and m["family_description"]


def test_the_site_refuses_a_comparison_of_models_that_do_not_share_the_task(client):
    r = client.post("/api/benchmarks/run", json={"benchmark_id": "physics-pde-analytic",
                                                 "model_ids": ["scikit-fem", "gfn2-xtb"]})
    assert r.status_code == 422
    assert "does not execute" in r.json()["message"]
    assert client.post("/api/benchmarks/run", json={"benchmark_id": "nope", "model_ids": []}).status_code == 404


def test_a_benchmark_page_carries_its_metric_definitions(client):
    body = client.get("/api/benchmarks/chemistry-diatomic-geometry").json()
    assert body["reference_kind"] == "measured"
    assert "cccbdb" in body["source"]["url"]
    assert {m["id"] for m in body["metric_definitions"]} >= {"mae", "signed_error"}
    assert all(c["unit"] in ("A", "degree") for c in body["cases"])


def test_running_one_model_and_running_a_workflow_are_unchanged(client):
    """The benchmark layer is an addition on top of both, not a replacement for either."""
    assert client.get("/api/workflows").json()["count"] >= 3
    r = client.post("/api/jobs", json={"task": "molecule.descriptors", "model_ids": ["rdkit-descriptors"],
                                       "inputs": {"smiles": "CCO"}})
    assert r.status_code in (202, 409)
    if r.status_code == 202:
        assert r.json()["kind"] == "run"
