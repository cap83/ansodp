"""C1 on real Uber FHV data: plan estimates vs actuals and a residual corrector.

Builds a small set of SQL query templates over the FHV monthly files and the
generated ``bases``/``locations`` tables, extracts per-operator estimates and
actual cardinalities from DuckDB plans (``EXPLAIN (FORMAT JSON)`` + JSON
profiling), trains the residual corrector on some templates and evaluates it on
held-out templates. Hold-out templates are fixed in ``HOLDOUT_TEMPLATES`` before
the run.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path
from statistics import median

from .budget import DEFAULT_BUDGET
from .metrics import q_error_summary
from .plan_extract import extract_queries
from .telemetry import TelemetryLog
from .train_correction import evaluate, evaluate_by_template, load_examples

#: Fixed before the first run of the 12-template experiment; q15/q18/q21/q24
#: were added to the holdout when the set was later expanded to 24 templates,
#: before that expanded run was executed.
HOLDOUT_TEMPLATES = frozenset(
    {"uber-q03", "uber-q07", "uber-q10", "uber-q12", "uber-q15", "uber-q18", "uber-q21", "uber-q24"}
)


def build_queries() -> list[tuple[str, str]]:
    return [
        ("uber-q01", "SELECT dispatching_base_num, count(*) AS trips FROM fhv GROUP BY 1"),
        (
            "uber-q02",
            "SELECT f.dispatching_base_num AS base, b.region, count(*) AS trips "
            "FROM fhv f JOIN bases b ON f.dispatching_base_num = b.base GROUP BY 1, 2",
        ),
        (
            "uber-q03",
            "SELECT l.borough, count(*) AS trips "
            "FROM fhv f JOIN locations l ON f.PUlocationID = l.location_id GROUP BY 1",
        ),
        (
            "uber-q04",
            "SELECT count(*) AS n FROM fhv "
            "WHERE pickup_datetime >= TIMESTAMP '2019-02-01' AND pickup_datetime < TIMESTAMP '2019-03-01'",
        ),
        (
            "uber-q05",
            "SELECT DOlocationID, count(*) AS n FROM fhv WHERE PUlocationID = 132 GROUP BY 1",
        ),
        (
            "uber-q06",
            "SELECT b.region, count(*) AS n FROM fhv f "
            "JOIN bases b ON f.dispatching_base_num = b.base "
            "WHERE f.pickup_datetime >= TIMESTAMP '2019-03-01' AND f.pickup_datetime < TIMESTAMP '2019-05-01' "
            "GROUP BY 1",
        ),
        (
            "uber-q07",
            "SELECT dispatching_base_num, avg(epoch(dropOff_datetime) - epoch(pickup_datetime)) AS avg_sec "
            "FROM fhv GROUP BY 1",
        ),
        (
            "uber-q08",
            "SELECT l.borough, count(*) AS n FROM fhv f "
            "JOIN locations l ON f.DOlocationID = l.location_id "
            "WHERE f.SR_Flag IS NOT NULL GROUP BY 1",
        ),
        ("uber-q09", "SELECT count(DISTINCT dispatching_base_num) AS bases FROM fhv"),
        (
            "uber-q10",
            "SELECT f.dispatching_base_num AS base, b.region, l.borough, count(*) AS n "
            "FROM fhv f JOIN bases b ON f.dispatching_base_num = b.base "
            "JOIN locations l ON f.PUlocationID = l.location_id "
            "WHERE f.pickup_datetime >= TIMESTAMP '2019-02-01' AND f.pickup_datetime < TIMESTAMP '2019-05-01' "
            "GROUP BY 1, 2, 3",
        ),
        (
            "uber-q11",
            "SELECT Affiliated_base_number, count(*) AS n FROM fhv GROUP BY 1 ORDER BY 2 DESC LIMIT 10",
        ),
        (
            "uber-q12",
            "SELECT f.dispatching_base_num AS base, count(*) AS n FROM fhv f "
            "JOIN bases b ON f.dispatching_base_num = b.base "
            "JOIN bases b2 ON f.Affiliated_base_number = b2.base GROUP BY 1",
        ),
        (
            "uber-q13",
            "SELECT b.region, count(*) AS n FROM fhv f JOIN bases b ON f.dispatching_base_num = b.base "
            "WHERE b.region = 'REG-2' GROUP BY 1",
        ),
        (
            "uber-q14",
            "SELECT l.borough, count(*) AS n FROM fhv f JOIN locations l ON f.PUlocationID = l.location_id "
            "WHERE f.PUlocationID IS NOT NULL AND l.borough = 'BORO-1' GROUP BY 1",
        ),
        (
            "uber-q15",
            "SELECT count(*) AS n FROM fhv WHERE dispatching_base_num = 'B01145' "
            "AND pickup_datetime >= TIMESTAMP '2019-02-01' AND pickup_datetime < TIMESTAMP '2019-04-01'",
        ),
        (
            "uber-q16",
            "SELECT DOlocationID, count(*) AS n FROM fhv WHERE DOlocationID IN (1, 2, 3, 4, 5) GROUP BY 1",
        ),
        (
            "uber-q17",
            "SELECT b.region, l.borough, count(*) AS n FROM fhv f "
            "JOIN bases b ON f.dispatching_base_num = b.base "
            "JOIN locations l ON f.DOlocationID = l.location_id GROUP BY 1, 2",
        ),
        (
            "uber-q18",
            "SELECT dispatching_base_num, avg(epoch(dropOff_datetime) - epoch(pickup_datetime)) AS avg_sec "
            "FROM fhv WHERE pickup_datetime >= TIMESTAMP '2019-03-01' AND pickup_datetime < TIMESTAMP '2019-04-01' "
            "GROUP BY 1",
        ),
        (
            "uber-q19",
            "SELECT Affiliated_base_number, count(*) AS n FROM fhv "
            "WHERE Affiliated_base_number IS NOT NULL GROUP BY 1 ORDER BY 2 DESC LIMIT 20",
        ),
        ("uber-q20", "SELECT SR_Flag, count(*) AS n FROM fhv GROUP BY 1"),
        ("uber-q21", "SELECT count(DISTINCT DOlocationID) AS locations FROM fhv"),
        (
            "uber-q22",
            "SELECT b.region, count(*) AS n FROM fhv f JOIN bases b ON f.dispatching_base_num = b.base "
            "WHERE f.Affiliated_base_number = 'B01145' GROUP BY 1",
        ),
        (
            "uber-q23",
            "SELECT PUlocationID, count(*) AS n FROM fhv "
            "WHERE pickup_datetime >= TIMESTAMP '2019-04-01' AND pickup_datetime < TIMESTAMP '2019-05-01' "
            "AND PUlocationID < 50 GROUP BY 1",
        ),
        (
            "uber-q24",
            "SELECT count(*) AS n FROM fhv f JOIN bases b ON f.dispatching_base_num = b.base "
            "WHERE b.region = 'REG-5' AND f.DOlocationID IS NOT NULL",
        ),
    ]


def prepare_connection(con, files, bases_path: Path, locations_path: Path):
    from .uber_scenario import _paths_sql

    con.execute(f"CREATE OR REPLACE VIEW fhv AS SELECT * FROM read_parquet({_paths_sql(files)})")
    con.execute(f"CREATE OR REPLACE VIEW bases AS SELECT * FROM read_parquet('{bases_path.as_posix()}')")
    con.execute(f"CREATE OR REPLACE VIEW locations AS SELECT * FROM read_parquet('{locations_path.as_posix()}')")
    return con


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="C1 correction on real Uber FHV queries")
    parser.add_argument("--data-dir", default="/srv/data/fhv")
    parser.add_argument("--months", default="2019-02,2019-03,2019-04")
    parser.add_argument("--work", default="data/uber_c1")
    parser.add_argument("--out", default="data/uber_correction.txt")
    args = parser.parse_args(argv)

    try:
        import duckdb
        import lightgbm as lgb
        import numpy as np
    except ImportError:
        print("need duckdb, lightgbm, numpy")
        return 1

    from .uber_scenario import build_dimensions

    work = Path(args.work)
    work.mkdir(parents=True, exist_ok=True)
    months = [month.strip() for month in args.months.split(",") if month.strip()]
    files = [Path(args.data_dir) / f"fhv_tripdata_{month}.parquet" for month in months]
    missing = [str(path) for path in files if not path.exists()]
    if missing:
        print(f"missing files: {missing}")
        return 1

    con = duckdb.connect()
    bases_path, locations_path = build_dimensions(con, files, work / "dims")
    prepare_connection(con, files, bases_path, locations_path)
    queries = build_queries()
    started = time.perf_counter()
    records, unmatched = extract_queries(con, queries, repeat=1)
    con.close()
    log_path = work / "uber_plan.jsonl"
    TelemetryLog(log_path).write(records, mode="w")
    print(f"queries: {len(queries)}  records: {len(records)}  unmatched: {unmatched}  log: {log_path}")
    print(f"extract time: {time.perf_counter() - started:.1f}s")

    examples, names = load_examples(log_path)
    train = [e for e in examples if e.template not in HOLDOUT_TEMPLATES]
    holdout = [e for e in examples if e.template in HOLDOUT_TEMPLATES]
    print(f"usable: {len(examples)}  train: {len(train)}  holdout: {len(holdout)}  features: {len(names)}")
    if not train or not holdout:
        print("not enough data for train/holdout split")
        return 1

    x_train = np.asarray([list(e.features) for e in train], dtype=float)
    # Clip extreme per-operator residuals: a single 10^5 overestimate must not
    # drag every prediction in a tiny dataset. Also use a robust L1 objective.
    y_train = np.asarray(
        [max(-3.0, min(3.0, math.log(e.act / e.est))) for e in train], dtype=float
    )
    train_set = lgb.Dataset(x_train, label=y_train, feature_name=names)
    booster = lgb.train(
        params={
            "objective": "regression_l1",
            "num_leaves": 7,
            "learning_rate": 0.05,
            "min_data_in_leaf": 5,
            "seed": 42,
            "verbose": -1,
        },
        train_set=train_set,
        num_boost_round=200,
    )

    def predict(example):
        return float(booster.predict(np.asarray([list(example.features)], dtype=float))[0])

    baseline = evaluate(holdout, lambda example: 0.0)
    learned = evaluate(holdout, predict)
    constant = median([math.log(e.act / e.est) for e in train])
    bias_only = evaluate(holdout, lambda example: constant)
    print(
        f"holdout baseline q-error median {baseline['median']:.2f} p90 {baseline['p90']:.2f} p99 {baseline['p99']:.2f}"
    )
    print(
        f"holdout constant-bias median {bias_only['median']:.2f} p90 {bias_only['p90']:.2f} "
        f"p99 {bias_only['p99']:.2f}"
    )
    print(
        f"holdout learned    median {learned['median']:.2f} p90 {learned['p90']:.2f} p99 {learned['p99']:.2f}"
    )
    train_summary = evaluate(train, predict)
    print(
        f"train learned      median {train_summary['median']:.2f} p90 {train_summary['p90']:.2f} p99 {train_summary['p99']:.2f}"
    )
    print(f"improvement (baseline / learned): median {baseline['median'] / learned['median']:.2f}x "
          f"p90 {baseline['p90'] / learned['p90']:.2f}x")
    print("\nper holdout template:")
    for template, summary in evaluate_by_template(holdout, predict).items():
        print(f"  {template:<10} n={int(summary['n']):>3} median {summary['median']:.2f} p90 {summary['p90']:.2f}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(booster.model_to_string(), encoding="utf-8", newline="\n")
    reloaded = lgb.Booster(model_file=str(out_path))
    probe = np.asarray([list(e.features) for e in holdout[:32]], dtype=float)
    max_diff = float(np.max(np.abs(booster.predict(probe) - reloaded.predict(probe))))
    print(f"model written: {out_path} ({out_path.stat().st_size} bytes) reload diff {max_diff:.2e}")
    violations = DEFAULT_BUDGET.check_model_path(out_path) + DEFAULT_BUDGET.check_features(len(names))
    print("budget: " + ("OK" if not violations else "; ".join(violations)))
    return 0 if not violations else 1


if __name__ == "__main__":
    raise SystemExit(main())
