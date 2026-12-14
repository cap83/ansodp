"""Runtime budget every shipped model must satisfy (ADR-011).

"Light and CPU-only" is a hard requirement, not a preference: the model runs in
the query hot path, so its artifact size and latency are part of the system
contract. Training may use a GPU; inference may not.

The checks are deliberately plain so they can be wired into a build step and
into the Phase 1 report without pulling in a dependency.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True, slots=True)
class RuntimeBudget:
    max_model_bytes: int = 1_000_000
    target_model_bytes: int = 200_000
    max_features: int = 32
    max_inference_us: float = 100.0
    max_extra_rss_mb: float = 50.0

    def check_model_bytes(self, size_bytes: int) -> list[str]:
        violations = []
        if size_bytes > self.max_model_bytes:
            violations.append(
                f"model artifact is {size_bytes} bytes, budget is {self.max_model_bytes}"
            )
        return violations

    def check_model_path(self, path: str | Path) -> list[str]:
        return self.check_model_bytes(Path(path).stat().st_size)

    def check_inference_us(self, per_decision_us: float) -> list[str]:
        violations = []
        if per_decision_us > self.max_inference_us:
            violations.append(
                f"inference took {per_decision_us:.1f} us per decision, budget is {self.max_inference_us:.0f}"
            )
        return violations

    def check_features(self, n_features: int) -> list[str]:
        violations = []
        if n_features > self.max_features:
            violations.append(f"{n_features} features, budget is {self.max_features}")
        return violations

    def check_rss_mb(self, extra_rss_mb: float) -> list[str]:
        violations = []
        if extra_rss_mb > self.max_extra_rss_mb:
            violations.append(
                f"model adds {extra_rss_mb:.1f} MB RSS, budget is {self.max_extra_rss_mb:.0f}"
            )
        return violations

    def is_within_target(self, size_bytes: int) -> bool:
        """True when the artifact is not merely acceptable but comfortably small."""
        return size_bytes <= self.target_model_bytes


DEFAULT_BUDGET = RuntimeBudget()
