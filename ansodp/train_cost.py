"""Train a lightweight CPU cost model over task traces (C2).

Each example is one task from the scenario traces with features known before
execution (step kind, input rows/bytes, pool size, node count) and the target is
log(latency_ms). Evaluation holds out whole scenario configurations so the model
is not scored on rows from a configuration it has seen.

The script also checks the runtime budget (ADR-011) and tries to rank the four
scenario strategies by predicted total task latency against the measured run
wall time.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from statistics import median
from typing import Any

from .budget import DEFAULT_BUDGET
from .metrics import q_error, q_error_summary


def _scenario_id(record: dict[str, Any]) -> str:
    return record["config_id"].rsplit("_r", 1)[0]


def _kinds(records: list[dict[str, Any]]) -> list[str]:
    return sorted({str(record["task"].get("kind") or "?") for record in records})


def _features(record: dict[str, Any], kinds: list[str], names: list[str]) -> list[float]:
    task = record["task"]
    rows_in = task.get("rows_in")
    bytes_in = task.get("bytes_in")
    values: dict[str, float] = {
        "rows_in": float(rows_in) if rows_in is not None else -1.0,
        "bytes_in": float(bytes_in) if bytes_in is not None else -1.0,
        "has_rows_in": 1.0 if rows_in is not None else 0.0,
        "has_bytes_in": 1.0 if bytes_in is not None else 0.0,
        "parallel": 1.0 if record.get("parallel") else 0.0,
        "nodes": float(record.get("nodes", 0)),
        "n_inputs": float(len(task.get("inputs") or ())),
        "threads": float(record["threads"]) if record.get("threads") is not None else 1.0,
        "workers": float(record["workers"]) if record.get("workers") is not None else 1.0,
        "memory_mb": float(record["memory_mb"]) if record.get("memory_mb") is not None else 0.0,
        "blocks": float(record["blocks"]) if record.get("blocks") is not None else 1.0,
    }
    kind = str(task.get("kind") or "?")
    for name in kinds:
        values[f"kind_{name}"] = 1.0 if kind == name else 0.0
    return [values.get(name, 0.0) for name in names]


def load_records(path: str | Path) -> list[dict[str, Any]]:
    records: list[dict[str, Any]] = []
    with Path(path).open("r", encoding="utf-8") as handle:
        for line in handle:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train the task cost model")
    parser.add_argument("--data", default="data/cost_tasks.jsonl")
    parser.add_argument("--out", default="data/cost_model.txt")
    args = parser.parse_args(argv)

    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError:
        print("lightgbm and numpy are required: pip install lightgbm numpy")
        return 1

    records = load_records(args.data)
    if not records:
        print(f"no records in {args.data}")
        return 1

    kinds = _kinds(records)
    names = [
        "rows_in", "bytes_in", "has_rows_in", "has_bytes_in",
        "parallel", "nodes", "n_inputs", "threads", "workers", "memory_mb", "blocks",
    ]
    names += [f"kind_{kind}" for kind in kinds]

    usable = [
        record
        for record in records
        if record["task"].get("state", "done") == "done"
        and record["task"].get("latency_ms") is not None
        and float(record["task"]["latency_ms"]) > 0
    ]
    scenarios = sorted({_scenario_id(record) for record in usable})
    holdout = {scenario for index, scenario in enumerate(scenarios) if index % 4 == 3}
    train = [record for record in usable if _scenario_id(record) not in holdout]
    test = [record for record in usable if _scenario_id(record) in holdout]
    print(f"records: {len(records)}  usable: {len(usable)}  scenarios: {len(scenarios)} (holdout {len(holdout)})")
    print(f"tasks: train {len(train)}  holdout {len(test)}  features: {len(names)}  kinds: {len(kinds)}")

    def matrix(rows: list[dict[str, Any]]):
        return np.asarray([_features(record, kinds, names) for record in rows], dtype=float)

    x_train = matrix(train)
    y_train = np.asarray([math.log(float(r["task"]["latency_ms"])) for r in train], dtype=float)
    train_set = lgb.Dataset(x_train, label=y_train, feature_name=names)
    booster = lgb.train(
        params={
            "objective": "regression",
            "num_leaves": 15,
            "learning_rate": 0.05,
            "min_data_in_leaf": 20,
            "seed": 42,
            "verbose": -1,
        },
        train_set=train_set,
        num_boost_round=300,
    )

    def predict_latency(record: dict[str, Any]) -> float:
        return float(math.exp(booster.predict(np.asarray([_features(record, kinds, names)], dtype=float))[0]))

    for label, rows in (("train", train), ("holdout", test)):
        pairs = [(predict_latency(record), float(record["task"]["latency_ms"])) for record in rows]
        summary = q_error_summary(pairs)
        print(
            f"{label:<8} q-error median {summary['median']:.2f}  p90 {summary['p90']:.2f}  p99 {summary['p99']:.2f}"
        )
    baseline = median([float(r["task"]["latency_ms"]) for r in train])
    baseline_summary = q_error_summary([(baseline, float(r["task"]["latency_ms"])) for r in test])
    print(
        f"baseline q-error median {baseline_summary['median']:.2f}  p90 {baseline_summary['p90']:.2f}"
    )

    # Strategy ranking on held-out scenarios: predicted sum of task latencies vs
    # measured total wall time (median over repeats).
    by_scenario: dict[str, list[dict[str, Any]]] = {}
    for record in usable:
        if _scenario_id(record) in holdout:
            by_scenario.setdefault(_scenario_id(record), []).append(record)
    hits = 0
    regret_total = 0.0
    ranked = 0
    for scenario, rows in sorted(by_scenario.items()):
        by_strategy: dict[str, list[dict[str, Any]]] = {}
        for record in rows:
            by_strategy.setdefault(record["strategy"], []).append(record)
        predicted: dict[str, float] = {}
        actual: dict[str, float] = {}
        for strategy, strategy_rows in by_strategy.items():
            sample = [r for r in strategy_rows if r.get("repeat", 0) == 0] or strategy_rows
            predicted[strategy] = sum(predict_latency(r) for r in sample)
            runs: dict[str, float] = {}
            for r in strategy_rows:
                runs.setdefault(r["config_id"], float(r["run_wall_ms"]))
            actual[strategy] = median(runs.values())
        chosen = min(predicted, key=predicted.get)
        best = min(actual, key=actual.get)
        hits += int(chosen == best)
        regret_total += actual[chosen] - actual[best]
        ranked += 1
        print(
            f"{scenario:<36} pred {chosen:<8} actual {best:<8} wall best {actual[best]:7.1f} chosen {actual[chosen]:7.1f}"
        )
    if ranked:
        print(f"strategy top-1: {hits}/{ranked}, mean regret {regret_total / ranked:.1f} ms")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(booster.model_to_string(), encoding="utf-8", newline="\n")
    meta = {
        "feature_names": names,
        "kinds": kinds,
        "target": "log(latency_ms)",
        "model": out_path.name,
    }
    meta_path = out_path.with_name(out_path.name + ".meta.json")
    meta_path.write_text(json.dumps(meta, indent=2, ensure_ascii=False) + "\n", encoding="utf-8", newline="\n")
    print(f"metadata written: {meta_path}")
    reloaded = lgb.Booster(model_file=str(out_path))
    sample_x = np.asarray([_features(r, kinds, names) for r in train[:32]], dtype=float)
    max_diff = float(np.max(np.abs(booster.predict(sample_x) - reloaded.predict(sample_x))))
    print(f"model written: {out_path} ({out_path.stat().st_size} bytes), reload diff {max_diff:.2e}")

    violations = DEFAULT_BUDGET.check_model_path(out_path)
    violations += DEFAULT_BUDGET.check_features(len(names))
    probe = train[:200] if train else []
    timings = []
    for record in probe:
        started = time.perf_counter()
        predict_latency(record)
        timings.append((time.perf_counter() - started) * 1_000_000)
    median_us = median(timings) if timings else 0.0
    violations += DEFAULT_BUDGET.check_inference_us(median_us)
    print(f"single-decision inference median: {median_us:.1f} us")
    print("budget: " + ("OK" if not violations else "; ".join(violations)))
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
