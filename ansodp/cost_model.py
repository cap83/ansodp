"""Load and query the lightweight task cost model (C2).

The LightGBM artifact stores only the trees; the ordered feature names and the
list of step kinds used for one-hot encoding live in a sidecar ``.meta.json``
written by :mod:`ansodp.train_cost`. Features are exactly the ones the model
was trained on and are built from inputs known before a task executes.
"""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any, Iterable, Mapping

BASE_FEATURES = (
    "rows_in",
    "bytes_in",
    "has_rows_in",
    "has_bytes_in",
    "parallel",
    "nodes",
    "n_inputs",
)


def meta_path_for(model_path: str | Path) -> Path:
    path = Path(model_path)
    return path.with_name(path.name + ".meta.json")


class TaskCostModel:
    """A loaded LightGBM cost model with its feature schema."""

    # Tells SqlPlanner that this model understands optional runtime features.
    supports_runtime_features = True

    def __init__(self, booster: Any, feature_names: list[str], kinds: list[str], path: str | Path) -> None:
        self.booster = booster
        self.feature_names = list(feature_names)
        self.kinds = list(kinds)
        self.path = Path(path)
        model_names = list(getattr(booster, "feature_name", lambda: [])() or [])
        if model_names and model_names != self.feature_names:
            raise ValueError("cost model feature names do not match metadata")

    @classmethod
    def load(cls, model_path: str | Path, meta_path: str | Path | None = None) -> "TaskCostModel":
        try:
            import lightgbm as lgb
        except ImportError as exc:  # pragma: no cover - environment dependent
            raise RuntimeError("cost_model needs lightgbm: pip install lightgbm") from exc
        path = Path(model_path)
        meta_file = Path(meta_path) if meta_path is not None else meta_path_for(path)
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
        booster = lgb.Booster(model_file=str(path))
        return cls(booster, meta["feature_names"], meta["kinds"], path)

    def _values(
        self,
        kind: str,
        rows_in: float | None,
        bytes_in: float | None,
        *,
        parallel: bool,
        nodes: int,
        n_inputs: int,
        threads: int | None = None,
        workers: int | None = None,
        memory_mb: int | None = None,
        blocks: int | None = None,
    ) -> dict[str, float]:
        values: dict[str, float] = {
            "rows_in": float(rows_in) if rows_in is not None else -1.0,
            "bytes_in": float(bytes_in) if bytes_in is not None else -1.0,
            "has_rows_in": 1.0 if rows_in is not None else 0.0,
            "has_bytes_in": 1.0 if bytes_in is not None else 0.0,
            "parallel": 1.0 if parallel else 0.0,
            "nodes": float(nodes),
            "n_inputs": float(n_inputs),
            "threads": float(threads) if threads is not None else 1.0,
            "workers": float(workers) if workers is not None else 1.0,
            "memory_mb": float(memory_mb) if memory_mb is not None else 0.0,
            "blocks": float(blocks) if blocks is not None else 1.0,
        }
        for known in self.kinds:
            values[f"kind_{known}"] = 1.0 if kind == known else 0.0
        return values

    def predict_task(
        self,
        kind: str,
        rows_in: float | None,
        bytes_in: float | None,
        *,
        parallel: bool = False,
        nodes: int = 1,
        n_inputs: int = 1,
        threads: int | None = None,
        workers: int | None = None,
        memory_mb: int | None = None,
        blocks: int | None = None,
    ) -> float:
        """Predicted task latency in milliseconds."""
        import numpy as np

        values = self._values(
            kind, rows_in, bytes_in, parallel=parallel, nodes=nodes, n_inputs=n_inputs,
            threads=threads, workers=workers, memory_mb=memory_mb, blocks=blocks,
        )
        row = [[values.get(name, 0.0) for name in self.feature_names]]
        raw = float(self.booster.predict(np.asarray(row, dtype=float))[0])
        return float(math.exp(max(-20.0, min(20.0, raw))))

    def predict_tasks(
        self,
        tasks: Iterable[Mapping[str, Any]],
        *,
        parallel: bool,
        nodes: int,
    ) -> float:
        """Sum of predicted latencies for candidate task descriptors."""
        total = 0.0
        for task in tasks:
            total += self.predict_task(
                str(task["kind"]),
                task.get("rows_in"),
                task.get("bytes_in"),
                parallel=parallel,
                nodes=nodes,
                n_inputs=int(task.get("n_inputs", 1)),
            )
        return total
