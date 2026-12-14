"""Cardinality correction: predict the factor, not the cardinality (ADR-002, ADR-005).

The corrector receives the classical estimate as a feature and returns a
multiplicative correction plus an interval. A factor of 1.0 is exactly the
baseline, which makes "did learning help?" a question with a built-in answer.

The interval is what turns the model into a decision: narrow means act on the
estimate, wide means spend a probe. It is produced by split conformal
prediction — a quantile of held-out residuals — which needs no retraining and no
distributional assumptions. Its coverage guarantee holds under exchangeability,
so it must be *measured* on drifting workloads rather than assumed.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Mapping, Protocol, Sequence


@dataclass(frozen=True, slots=True)
class Correction:
    """Multiplicative correction with a multiplicative interval."""

    factor: float
    lo: float
    hi: float

    def __post_init__(self) -> None:
        if self.factor <= 0 or self.lo <= 0 or self.hi <= 0:
            raise ValueError("correction factors must be positive")

    def apply(self, estimate: float) -> float:
        if estimate < 0:
            raise ValueError("estimate must be >= 0")
        return estimate * self.factor

    def bounds(self, estimate: float) -> tuple[float, float]:
        return estimate * self.lo, estimate * self.hi

    @property
    def width(self) -> float:
        """Multiplicative width; 1.0 means the model is perfectly certain."""
        return self.hi / self.lo

    def is_confident(self, threshold: float = 2.0) -> bool:
        return self.width <= threshold


class Corrector(Protocol):
    def correct(self, features: Mapping[str, float]) -> Correction: ...


@dataclass(frozen=True, slots=True)
class IdentityCorrector:
    """The baseline. Any model must beat this, on held-out templates."""

    def correct(self, features: Mapping[str, float]) -> Correction:
        return Correction(1.0, 1.0, 1.0)


@dataclass(frozen=True, slots=True)
class ConstantCorrector:
    """Fixed multiplicative bias — a trivial baseline that is often surprisingly hard to beat."""

    factor: float
    halfwidth: float = 0.0

    def correct(self, features: Mapping[str, float]) -> Correction:
        return Correction(
            self.factor,
            self.factor / math.exp(self.halfwidth),
            self.factor * math.exp(self.halfwidth),
        )


class ResidualModel(Protocol):
    """Anything that predicts ``log(actual / estimate)`` from features."""

    def predict(self, features: Mapping[str, float]) -> float: ...


@dataclass(frozen=True, slots=True)
class ResidualCorrector:
    """Wraps a residual model and a conformal half-width."""

    model: ResidualModel
    halfwidth: float

    def __post_init__(self) -> None:
        if self.halfwidth < 0:
            raise ValueError("halfwidth must be >= 0")

    def correct(self, features: Mapping[str, float]) -> Correction:
        residual = float(self.model.predict(features))
        factor = math.exp(residual)
        return Correction(factor, factor / math.exp(self.halfwidth), factor * math.exp(self.halfwidth))


def conformal_halfwidth(residuals: Sequence[float], alpha: float = 0.1) -> float:
    """Split-conformal half-width for a two-sided ``1 - alpha`` interval.

    ``residuals`` are ``log(actual / estimate)`` on a held-out split, *before*
    any correction is applied. The finite-sample correction ``(n + 1) / n`` is
    what makes the coverage guarantee hold rather than approximately hold.
    """
    if not 0 < alpha < 1:
        raise ValueError(f"alpha must be in (0, 1), got {alpha}")
    if not residuals:
        raise ValueError("need at least one residual")
    magnitudes = sorted(abs(r) for r in residuals)
    n = len(magnitudes)
    rank = min(n - 1, math.ceil((1 - alpha) * (n + 1)) - 1)
    return magnitudes[max(0, rank)]


def log_residual(estimate: float, actual: float) -> float:
    """``log(actual / estimate)`` — the training target."""
    if estimate <= 0:
        raise ValueError("estimate must be > 0 to form a log residual")
    if actual < 0:
        raise ValueError("actual must be >= 0")
    return math.log(max(actual, 1e-9) / estimate)
