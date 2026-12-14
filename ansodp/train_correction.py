"""Train the cardinality corrector (C1) and evaluate it on held-out templates.

This is the Phase 1 experiment in its minimal form: TPC-H plan telemetry in, a
LightGBM residual model out, q-error on templates the model never saw.

The split is by *template*, never by row: the same query must not appear on both
sides, or the metric measures memorisation (ADR-010, RQ1). The holdout set below
is fixed before the first run and is not changed to improve the numbers.

Usage::

    python -m ansodp.train_correction --log data/tpch-sf1.jsonl
"""

from __future__ import annotations

import argparse
import math
from dataclasses import dataclass
from pathlib import Path
from statistics import median

from .budget import DEFAULT_BUDGET
from .metrics import q_error, q_error_summary
from .telemetry import FragmentRecord, TelemetryLog

#: Seven of the 22 TPC-H templates, chosen spread across the query range and
#: frozen before the first run. Changing this list invalidates earlier results.
HOLDOUT_TEMPLATES = frozenset(
    {"tpch-q01", "tpch-q06", "tpch-q12", "tpch-q14", "tpch-q17", "tpch-q19", "tpch-q22"}
)

MAX_ABS_RESIDUAL = 6.0  # e^6 ~ 400x, plenty for a correction and safe against blow-ups


@dataclass(frozen=True)
class Example:
    template: str
    features: tuple[float, ...]
    est: float
    act: float


def _feature_names(records: list[FragmentRecord]) -> list[str]:
    names: set[str] = set()
    for record in records:
        names.update(record.features)
    return sorted(names)


def load_examples(path: str | Path) -> tuple[list[Example], list[str]]:
    """Usable pairs only: an estimate, an actual, and an actual > 0.

    ``act_rows == 0`` would make q-error infinite; those rows are dropped and the
    count is reported rather than silently absorbed.
    """
    records = [r for r in TelemetryLog(path).read() if r.is_usable]
    positive = [r for r in records if r.act_rows > 0]  # type: ignore[operator]
    names = _feature_names(positive)
    examples = [
        Example(
            template=r.template_id,
            features=tuple(float(r.features.get(name, -1.0)) for name in names),
            est=float(r.est_rows),  # type: ignore[arg-type]
            act=float(r.act_rows),  # type: ignore[arg-type]
        )
        for r in positive
    ]
    return examples, names


def _target(example: Example) -> float:
    return math.log(example.act / example.est)


def evaluate(examples: list[Example], predict_residual) -> dict[str, float]:
    pairs = []
    for example in examples:
        residual = max(-MAX_ABS_RESIDUAL, min(MAX_ABS_RESIDUAL, predict_residual(example)))
        corrected = example.est * math.exp(residual)
        pairs.append((corrected, example.act))
    return q_error_summary(pairs)


def evaluate_by_template(examples: list[Example], predict_residual) -> dict[str, dict[str, float]]:
    grouped: dict[str, list[Example]] = {}
    for example in examples:
        grouped.setdefault(example.template, []).append(example)
    return {name: evaluate(rows, predict_residual) for name, rows in sorted(grouped.items())}


def _print_table(title: str, summary: dict[str, dict[str, float]]) -> None:
    print(f"\n{title}")
    print(f"{'template':<14}{'n':>5}{'median':>10}{'p90':>12}{'p99':>12}")
    print("-" * 53)
    for name, row in summary.items():
        print(f"{name:<14}{int(row['n']):>5}{row['median']:>10.2f}{row['p90']:>12.2f}{row['p99']:>12.2f}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Train and evaluate the cardinality corrector")
    parser.add_argument("--log", required=True, help="telemetry JSONL")
    parser.add_argument("--out", default="data/correction.txt", help="where to write the model text")
    parser.add_argument("--intervals", action="store_true", help="print conformal half-width on holdout")
    args = parser.parse_args(argv)

    try:
        import lightgbm as lgb
        import numpy as np
    except ImportError:
        print("lightgbm and numpy are required: pip install lightgbm numpy", flush=True)
        return 1

    all_examples, names = load_examples(args.log)
    total_records = sum(1 for _ in TelemetryLog(args.log).read())
    dropped_zero = sum(1 for r in TelemetryLog(args.log).read() if r.is_usable and not r.act_rows)
    print(f"records in log:     {total_records}")
    print(f"usable examples:    {len(all_examples)} (dropped {dropped_zero} with actual == 0)")
    print(f"templates:          {len({e.template for e in all_examples})}")
    print(f"features:           {len(names)}")

    train = [e for e in all_examples if e.template not in HOLDOUT_TEMPLATES]
    holdout = [e for e in all_examples if e.template in HOLDOUT_TEMPLATES]
    print(f"train:              {len(train)} examples / {len({e.template for e in train})} templates")
    print(f"holdout:            {len(holdout)} examples / {len({e.template for e in holdout})} templates")

    x_train = np.asarray([list(e.features) for e in train], dtype=float)
    y_train = np.asarray([_target(e) for e in train], dtype=float)

    # Native API on purpose: LGBMRegressor needs scikit-learn, and the project
    # should not grow a dependency just to call fit().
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

    def predict(example: Example) -> float:
        return float(booster.predict(np.asarray([example.features], dtype=float))[0])

    zero = lambda example: 0.0  # noqa: E731
    constant = median(y_train)
    bias_only = lambda example: constant  # noqa: E731

    print("\n=== overall q-error (lower is better) ===")
    header = f"{'':<16}{'n':>5}{'median':>10}{'p90':>12}{'p99':>12}"
    print(header)
    for label, rows, fn in (
        ("baseline (est)", holdout, zero),
        ("constant bias", holdout, bias_only),
        ("learned", holdout, predict),
    ):
        summary = evaluate(rows, fn)
        print(f"{label:<16}{int(summary['n']):>5}{summary['median']:>10.2f}{summary['p90']:>12.2f}{summary['p99']:>12.2f}")
    summary = evaluate(train, predict)
    print(f"{'learned (train)':<16}{int(summary['n']):>5}{summary['median']:>10.2f}{summary['p90']:>12.2f}{summary['p99']:>12.2f}")

    _print_table("holdout per template (learned)", evaluate_by_template(holdout, predict))

    baseline_holdout = evaluate(holdout, zero)
    learned_holdout = evaluate(holdout, predict)
    print("\nimprovement on holdout (baseline / learned):")
    print(f"  median: {baseline_holdout['median'] / learned_holdout['median']:.2f}x")
    print(f"  p90:    {baseline_holdout['p90'] / learned_holdout['p90']:.2f}x")
    print(f"  p99:    {baseline_holdout['p99'] / learned_holdout['p99']:.2f}x")

    if args.intervals:
        from .correction import conformal_halfwidth

        residuals = [_target(e) for e in holdout]
        widths = {}
        for alpha in (0.1, 0.5):
            widths[alpha] = conformal_halfwidth(residuals, alpha)
        for alpha, halfwidth in widths.items():
            print(f"  conformal half-width (alpha={alpha}): {halfwidth:.2f} in log space, {math.exp(halfwidth):.2f}x in factor space")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    # newline="\n" is not cosmetic: on Windows the default text mode writes CRLF
    # and LightGBM's model parser then rejects the file.
    out_path.write_text(booster.model_to_string(), encoding="utf-8", newline="\n")
    violations = DEFAULT_BUDGET.check_model_path(out_path)

    # ADR-011: the reloaded runtime model must reproduce training-time predictions.
    reloaded = lgb.Booster(model_file=str(out_path))
    probe = np.asarray([list(e.features) for e in holdout[:32]], dtype=float)
    max_diff = float(np.max(np.abs(booster.predict(probe) - reloaded.predict(probe))))
    print(f"\nmodel written: {out_path} ({out_path.stat().st_size} bytes)")
    print(f"reload equivalence: max |diff| = {max_diff:.2e}")
    print("budget: " + ("OK" if not violations else "; ".join(violations)))
    if max_diff > 1e-6:
        print("FAIL: reloaded model does not reproduce training-time predictions")
        return 1
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
