"""The measurements a comparison may report, and what each one actually means.

Three kinds of number appear in a comparison, and they are never mixed:

  accuracy    how far a model's prediction is from a reference value that is true independently
              of any model here: a closed-form solution, a measured constant, or a quantity the
              input was constructed to have.
  difference  how far two models are from each other. A small difference is not accuracy. Models
              trained on overlapping data make correlated errors, so agreement is evidence of
              nothing on its own, and this module never presents it as evidence.
  resource    wall-clock time, and the size of the discretisation or the network. A faster model
              is not a better one; these are reported so a researcher can weigh cost, and they are
              never summed into a score.

There is deliberately no overall score and no ranking. Each metric says what it measures, the unit
it is in, and the conditions under which it means anything; a metric is only computed when the
model's outputs and the benchmark's reference data actually support it.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable

FAMILIES = {
    "accuracy": "Distance from a reference value that does not come from any model in this comparison.",
    "difference": "Distance between two models' predictions. Not evidence about either one's accuracy.",
    "resource": "What the run cost. Reported, never scored.",
}


class MetricError(Exception):
    """The data does not support this metric. The message says what is missing."""


@dataclass(frozen=True)
class Metric:
    id: str
    label: str
    family: str
    unit_rule: str          # "same as quantity" | "dimensionless" | "percent" | "count" | "s"
    lower_is_better: bool | None
    measures: str
    meaningful_when: str
    needs: str              # "series" | "scalar" | "sets" | "sequences"
    fn: Callable[..., Any]

    def to_dict(self) -> dict:
        return {"id": self.id, "label": self.label, "family": self.family, "unit_rule": self.unit_rule,
                "lower_is_better": self.lower_is_better, "measures": self.measures,
                "meaningful_when": self.meaningful_when, "needs": self.needs,
                "family_description": FAMILIES[self.family]}


# --------------------------------------------------------------------------- helpers


def _series(x) -> list[float]:
    if isinstance(x, (int, float)) and not isinstance(x, bool):
        return [float(x)]
    if not isinstance(x, list) or not x:
        raise MetricError("a list of numbers is needed here, and this value is not one")
    out = []
    for v in x:
        if isinstance(v, list):                       # a vector per point: compare its magnitude
            out.append(math.sqrt(sum(float(c) ** 2 for c in v)))
        elif isinstance(v, (int, float)) and not isinstance(v, bool):
            out.append(float(v))
        else:
            raise MetricError("the series holds something that is not a number")
    return out


def _pair(pred, ref) -> tuple[list[float], list[float]]:
    p, r = _series(pred), _series(ref)
    if len(p) != len(r):
        raise MetricError(f"the prediction has {len(p)} values and the reference has {len(r)}; "
                          "they are not sampled the same way, so they cannot be compared point by point")
    if not p:
        raise MetricError("there is nothing to compare")
    return p, r


# --------------------------------------------------------------------------- accuracy


def mae(pred, ref) -> float:
    p, r = _pair(pred, ref)
    return sum(abs(a - b) for a, b in zip(p, r)) / len(p)


def rmse(pred, ref) -> float:
    p, r = _pair(pred, ref)
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, r)) / len(p))


def max_abs_error(pred, ref) -> float:
    p, r = _pair(pred, ref)
    return max(abs(a - b) for a, b in zip(p, r))


def signed_error(pred, ref) -> float:
    p, r = _pair(pred, ref)
    if len(p) != 1:
        raise MetricError("a signed error is only meaningful for a single value")
    return p[0] - r[0]


def relative_l2(pred, ref) -> float:
    p, r = _pair(pred, ref)
    denom = math.sqrt(sum(b * b for b in r))
    if denom == 0:
        raise MetricError("the reference is zero everywhere, so a relative error is undefined")
    return math.sqrt(sum((a - b) ** 2 for a, b in zip(p, r))) / denom


def max_relative_error(pred, ref) -> float:
    p, r = _pair(pred, ref)
    if any(b == 0 for b in r):
        raise MetricError("the reference passes through zero, so a per-point relative error is undefined")
    return max(abs(a - b) / abs(b) for a, b in zip(p, r))


def precision_recall_f1(pred, ref) -> dict:
    """For a detection task: what was found, against what is there."""
    if not isinstance(pred, (list, set, tuple)) or not isinstance(ref, (list, set, tuple)):
        raise MetricError("precision and recall need two sets of items")
    p, r = {tuple(x) if isinstance(x, list) else x for x in pred}, {tuple(x) if isinstance(x, list) else x for x in ref}
    if not r:
        raise MetricError("the reference set is empty, so recall is undefined")
    tp = len(p & r)
    precision = tp / len(p) if p else 0.0
    recall = tp / len(r)
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0.0
    return {"precision": precision, "recall": recall, "f1": f1,
            "true_positives": tp, "false_positives": len(p - r), "false_negatives": len(r - p),
            "found": sorted(map(str, p)), "expected": sorted(map(str, r))}


def sequence_identity(pred, ref) -> float:
    """Percent of positions that match, for two sequences of the same length."""
    a, b = str(pred), str(ref)
    if len(a) != len(b):
        raise MetricError(f"the sequences are {len(a)} and {len(b)} letters long; identity position by "
                          "position needs an alignment first, which is a task of its own")
    if not a:
        raise MetricError("the sequences are empty")
    return 100.0 * sum(1 for x, y in zip(a, b) if x == y) / len(a)


# --------------------------------------------------------------------------- difference


def pairwise_mae(a, b) -> float:
    return mae(a, b)


def pairwise_max_difference(a, b) -> float:
    return max_abs_error(a, b)


def pairwise_sequence_identity(a, b) -> float:
    return sequence_identity(a, b)


METRICS: dict[str, Metric] = {m.id: m for m in [
    Metric("mae", "Mean absolute error", "accuracy", "same as quantity", True,
           "The average distance between the model's values and the reference values.",
           "Both are in the same unit and sampled at the same points or for the same items.",
           "series", mae),
    Metric("rmse", "Root-mean-square error", "accuracy", "same as quantity", True,
           "The root mean of the squared differences; a few large misses weigh more than many small ones.",
           "Same unit and same sampling. Report it beside the mean absolute error, not instead of it: "
           "a large gap between the two means the errors are uneven.",
           "series", rmse),
    Metric("max_abs_error", "Largest absolute error", "accuracy", "same as quantity", True,
           "The worst single disagreement with the reference.",
           "Same unit and same sampling. It is the number that matters when no point may be wrong.",
           "series", max_abs_error),
    Metric("signed_error", "Signed error", "accuracy", "same as quantity", None,
           "Prediction minus reference, keeping the sign, so a systematic over- or under-estimate is visible.",
           "A single value per case.", "scalar", signed_error),
    Metric("relative_l2", "Relative L2 error", "accuracy", "dimensionless", True,
           "The L2 norm of the error divided by the L2 norm of the reference: the standard way to report "
           "how far a numerical solution is from the exact one.",
           "The reference is a solution field that is not identically zero. It is the right metric when "
           "the two solutions are sampled at the same points.",
           "series", relative_l2),
    Metric("max_relative_error", "Largest relative error", "accuracy", "dimensionless", True,
           "The worst per-point error as a fraction of the reference value there.",
           "The reference is nowhere zero.", "series", max_relative_error),
    Metric("precision_recall_f1", "Precision, recall and F1", "accuracy", "dimensionless", False,
           "How much of what the model found is right (precision), how much of what is there it found "
           "(recall), and their harmonic mean.",
           "The task is detection, the reference lists every item that is there, and an item counts as "
           "found only when it matches the reference exactly.",
           "sets", precision_recall_f1),
    Metric("sequence_identity", "Sequence identity", "accuracy", "percent", False,
           "The percentage of positions where the model's sequence matches the reference sequence.",
           "The two sequences are the same length and correspond position by position. Against a native "
           "sequence this is the recovery a design model is usually judged on; it only means something "
           "when the reference sequence is a real one for that structure.",
           "sequences", sequence_identity),
    Metric("pairwise_mae", "Mean absolute difference", "difference", "same as quantity", None,
           "The average distance between two models' values for the same input.",
           "The two runs used the same input and the same conditions. It says how far apart the models "
           "are, and nothing at all about which one is right.",
           "series", pairwise_mae),
    Metric("pairwise_max_difference", "Largest difference", "difference", "same as quantity", None,
           "The largest disagreement between two models on the same input.",
           "The two runs used the same input and the same conditions.",
           "series", pairwise_max_difference),
    Metric("pairwise_sequence_identity", "Identity between the two models", "difference", "percent", None,
           "The percentage of positions where two models produced the same letter.",
           "The two sequences are the same length. A high identity means the models agree, not that "
           "either is correct.",
           "sequences", pairwise_sequence_identity),
]}


def unit_for(metric_id: str, quantity_unit: str = "") -> str:
    """The unit the metric's own number carries, given the unit of the quantity it measured."""
    rule = METRICS[metric_id].unit_rule
    if rule == "same as quantity":
        return quantity_unit or ""
    if rule == "percent":
        return "%"
    if rule in ("dimensionless", "count"):
        return ""
    return rule


def compute(metric_id: str, pred, ref, quantity_unit: str = "") -> dict:
    """Run one metric. Returns the value, or the reason it could not be computed."""
    m = METRICS.get(metric_id)
    if m is None:
        raise KeyError(f"unknown metric '{metric_id}'")
    try:
        value = m.fn(pred, ref)
    except MetricError as e:
        return {"metric": metric_id, "label": m.label, "family": m.family, "ok": False, "reason": str(e)}
    out = {"metric": metric_id, "label": m.label, "family": m.family, "ok": True,
           "unit": unit_for(metric_id, quantity_unit),
           "lower_is_better": m.lower_is_better, "measures": m.measures, "meaningful_when": m.meaningful_when}
    if isinstance(value, dict):
        out["values"] = value
    else:
        out["value"] = value
    return out


def catalogue() -> list[dict]:
    return [m.to_dict() for m in METRICS.values()]
