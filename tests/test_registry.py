"""Registry integrity: metadata completeness, honest status claims, sourced benchmarks."""
import os
import sys

import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from chemistryai.registry import EVIDENCE, STATUSES, Registry  # noqa: E402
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
