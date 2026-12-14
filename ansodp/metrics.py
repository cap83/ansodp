"""Quality metrics for cardinality estimates.

q-error is the metric (ADR-010): ``max(pred/act, act/pred)``. It is symmetric in
the logarithm, so one 1000x miss cannot drown out systematically wrong small
queries the way MSE would.
"""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from statistics import median


def q_error(predicted: float, actual: float, *, eps: float = 1e-9) -> float:
    """Symmetric multiplicative error. Both exact zeros give 1.0; one zero is huge."""
    if predicted < 0 or actual < 0:
        raise ValueError("q_error is undefined for negative cardinalities")
    if predicted == 0 and actual == 0:
        return 1.0
    if predicted == 0 or actual == 0:
        return float("inf")
    predicted = max(predicted, eps)
    actual = max(actual, eps)
    return max(predicted / actual, actual / predicted)


def percentile(values: Sequence[float], q: float) -> float:
    """Linear-interpolation percentile, ``q`` in [0, 1]. No numpy needed."""
    if not values:
        raise ValueError("percentile of an empty sequence")
    if not 0 <= q <= 1:
        raise ValueError(f"q must be in [0, 1], got {q}")
    ordered = sorted(values)
    if len(ordered) == 1:
        return ordered[0]
    pos = q * (len(ordered) - 1)
    low = int(pos)
    high = min(low + 1, len(ordered) - 1)
    frac = pos - low
    return ordered[low] * (1 - frac) + ordered[high] * frac


def summarize(values: Sequence[float]) -> dict[str, float]:
    """Median and tail percentiles — the numbers that go into a report."""
    if not values:
        return {}
    return {
        "n": float(len(values)),
        "median": median(values),
        "p90": percentile(values, 0.90),
        "p99": percentile(values, 0.99),
        "max": max(values),
    }


def q_error_summary(pairs: Iterable[tuple[float, float]]) -> dict[str, float]:
    return summarize([q_error(pred, act) for pred, act in pairs])


def q_error_by(pairs_by_group: Mapping[str, Iterable[tuple[float, float]]]) -> dict[str, dict[str, float]]:
    """Per-group summary, e.g. per query template — the RQ1 view."""
    return {name: q_error_summary(pairs) for name, pairs in pairs_by_group.items()}


def group_pairs(
    rows: Iterable[tuple[str, float, float]],
) -> dict[str, list[tuple[float, float]]]:
    """Fold ``(group, predicted, actual)`` rows into per-group pairs."""
    grouped: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for group, predicted, actual in rows:
        grouped[group].append((predicted, actual))
    return dict(grouped)


def improvement_ratio(baseline: Mapping[str, float], candidate: Mapping[str, float], key: str = "p90") -> float:
    """How many times better ``candidate`` is than ``baseline`` on one metric.

    Values below 1.0 mean the candidate is *worse*; the runner is expected to
    check that explicitly rather than assume improvement.
    """
    base = baseline.get(key)
    cand = candidate.get(key)
    if base is None or cand is None:
        raise ValueError(f"missing {key!r} in one of the summaries")
    if cand <= 0:
        raise ValueError("candidate metric must be > 0")
    return base / cand
