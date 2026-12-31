"""Registry integrity: metadata completeness, honest status claims, sourced benchmarks."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chemistryai.registry import EVIDENCE, STATUSES, Registry  # noqa: E402
from chemistryai.tasks import DISCIPLINES  # noqa: E402
from chemistryai.runner import Runner, env_available  # noqa: E402
from chemistryai.tasks import TASKS  # noqa: E402

REG = Registry()
MODELS = REG.all()


# Tasks that no active model executes. Each is a real scientific gap, recorded
# here and in the ontology so discovery can say so instead of inventing a model.
KNOWN_TASK_GAPS = {
    "reaction.forward_prediction",   # molecular-transformer removed (not functional here)
    "reaction.retrosynthesis",       # AiZynthFinder parked: policy files unreachable
    "reaction.yield_prediction",     # no verifiable yield model
    "reaction.condition_prediction", # no recommender integrated
    "materials.catalysis",           # no verified catalysis model
    # biology gaps, each with a parked record in registry/pending/catalog_only.yaml
    "bio.structure_prediction",      # AlphaFold databases/licence, ESMFold weights unreachable
    "bio.protein_embedding",         # ESM-2 checkpoints unreachable
    "bio.docking",                   # Vina engine runs; receptor preparation does not
    "bio.drug_target_interaction",   # DeepPurpose pretrained models unreachable
}


def test_registry_loads():
    assert len(MODELS) >= 25


@pytest.mark.parametrize("m", MODELS, ids=lambda m: m.id)
def test_metadata_complete(m):
    if m.is_tool:
        # Deterministic structure tools have no paper; they must still state their method and limits.
        assert m.description and m.limitations and m.inputs and m.outputs
        assert m.license.get("spdx") and m.license.get("source")
        return
    assert m.paper.get("url"), f"{m.id}: no paper URL"
    assert m.paper.get("year"), f"{m.id}: no publication year"
    assert m.paper.get("authors") or m.paper.get("institutions"), f"{m.id}: no authors/institutions"
    assert m.code.get("repo"), f"{m.id}: no repository"
    assert m.license.get("spdx") and m.license.get("source"), f"{m.id}: licence must name a source"
    assert m.inputs and m.outputs and m.domain, f"{m.id}: inputs/outputs/domain required"
    assert m.hardware.get("minimum") and m.hardware.get("verified_here"), f"{m.id}: hardware fields required"
    assert m.install.get("command") or m.status == "catalog-only", f"{m.id}: install command required"
    assert m.metadata_sources, f"{m.id}: metadata sources required"
    assert m.status in STATUSES


@pytest.mark.parametrize("m", MODELS, ids=lambda m: m.id)
def test_benchmarks_are_sourced(m):
    for b in m.benchmarks:
        assert b.evidence in EVIDENCE
        assert b.source.startswith("http"), f"{m.id}: benchmark source must be a URL"
        assert b.dataset, f"{m.id}: benchmark needs a dataset"


@pytest.mark.parametrize("m", MODELS, ids=lambda m: m.id)
def test_limitations_present(m):
    assert m.limitations, f"{m.id}: every model must state its limitations"


@pytest.mark.parametrize("m", MODELS, ids=lambda m: m.id)
def test_status_claims_are_honest(m):
    """'working' must mean: adapter, environment present, and declared executable tasks."""
    if m.status == "working":
        assert m.execution.get("adapter") and m.execution.get("env")
        assert m.execution.get("tasks"), f"{m.id}: working model declares no executable task"
        assert env_available(m.execution["env"]), f"{m.id}: environment {m.execution['env']} missing"
    else:
        assert not Runner(REG).registry.get(m.id).runnable
        assert m.status_detail, f"{m.id}: non-working models must explain why"
        assert not m.execution.get("tasks"), f"{m.id}: non-working model must declare no executable tasks"


def test_tasks_referenced_exist():
    for m in MODELS:
        for t in m.tasks:
            assert t in TASKS


def test_every_task_has_a_model():
    for tid in TASKS:
        if tid in KNOWN_TASK_GAPS:
            continue
        assert REG.for_task(tid), f"task {tid} has no model and is not a documented gap"


def test_documented_gaps_really_have_no_executable_model():
    for tid in KNOWN_TASK_GAPS:
        assert not REG.executable_for_task(tid), f"{tid} now has an executable model: remove it from KNOWN_TASK_GAPS"


def test_stats_consistent():
    s = REG.stats()
    assert s["working"] == s["total"]  # the active registry only holds working models
    assert s["pending"] >= 1           # blocked models are parked, not deleted
    assert s["working"] >= 15


# --------------------------------------------------------------------------- disciplines
# Physics and biology are first-class alongside chemistry. A model's discipline is derived from
# the tasks it declares, so these tests also guard against a record claiming a discipline whose
# tasks it does not implement.

def test_every_discipline_has_executable_models():
    for d in DISCIPLINES:
        runnable = [m for m in MODELS if d in m.disciplines and m.runnable]
        assert runnable, f"discipline {d} has no executable model"


def test_discipline_is_derived_from_tasks():
    for m in MODELS:
        declared = {TASKS[t].discipline for t in m.tasks if t in TASKS}
        assert set(m.disciplines) <= declared, (
            f"{m.id}: claims {m.disciplines} but its tasks only cover {sorted(declared)}")
        assert m.discipline in DISCIPLINES


def test_discipline_filter_partitions_the_registry():
    reg_total = len(MODELS)
    counted = sum(len(REG.filter(discipline=d)) for d in DISCIPLINES)
    assert counted == reg_total, "every model belongs to exactly one discipline in this registry"
    assert len(REG.filter(discipline="physics")) >= 5
    assert len(REG.filter(discipline="biology")) >= 5


def test_stats_report_every_discipline():
    s = REG.stats()["by_discipline"]
    assert set(s) == set(DISCIPLINES)
    for d, row in s.items():
        assert row["models"] == row["runnable"], f"{d}: the active registry only holds executable models"
        assert row["tasks"] >= 1


def test_parked_models_are_never_executable():
    """Catalogue-only records must stay out of the active registry entirely."""
    active = {m.id for m in MODELS}
    for p in REG.pending:
        assert p["id"] not in active, f"{p['id']} is both parked and active"
        assert p.get("status_detail"), f"{p['id']}: a parked record must say why it cannot run here"
        assert not p.get("execution", {}).get("adapter"), f"{p['id']}: a parked record must declare no adapter"
        with pytest.raises(KeyError):
            REG.get(p["id"])


def test_parked_records_name_a_real_task():
    for p in REG.pending:
        assert p.get("tasks"), f"{p['id']}: a parked record must say which task it would serve"
        for t in p["tasks"]:
            assert t in TASKS, f"{p['id']}: unknown task {t}"


def test_new_discipline_records_carry_sources():
    """The metadata bar does not drop for the new disciplines."""
    for m in MODELS:
        if m.discipline == "chemistry":
            continue
        assert m.paper.get("url", "").startswith("http"), f"{m.id}: paper URL required"
        assert m.license.get("spdx") and m.license.get("source")
        assert m.limitations and len(m.limitations) >= 3, f"{m.id}: state at least three real limitations"
        assert m.install.get("command")
        assert any(src.startswith("http") for src in m.metadata_sources), f"{m.id}: cite at least one URL"


def test_shared_environments_are_not_duplicated():
    """Models that need the same dependency set share one environment."""
    envs = {m.id: m.execution.get("env") for m in MODELS if m.runnable}
    torch_science = {k for k, v in envs.items() if v == "torchsci"}
    assert {"deepxde-pinn", "deepxde-deeponet", "proteinmpnn-v48-020",
            "proteinmpnn-soluble-v48-020"} <= torch_science, (
        "the PyTorch-based physics and biology models share one environment so torch is installed once")


def test_comparison_groups_exist_for_new_tasks():
    """A task with more than one executable model must say how its models relate."""
    for tid, task in TASKS.items():
        if task.discipline == "chemistry":
            continue
        executable = REG.executable_for_task(tid)
        if len(executable) > 1:
            for m in executable:
                assert m.comparison_group, f"{m.id}: {tid} has several executable models, so a comparison group is required"
