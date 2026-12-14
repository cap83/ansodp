import pytest

duckdb = pytest.importorskip("duckdb")

from ansodp import plan_extract as pe  # noqa: E402
from ansodp.telemetry import TelemetryLog  # noqa: E402


def test_split_statements_respects_quotes_and_comments():
    text = "select ';' as x;\n-- comment; here\nselect 2;"
    assert pe.split_statements(text) == ["select ';' as x", "select 2"]


def test_split_statements_drops_trailing_empty_statement():
    assert pe.split_statements("select 1;  ; ") == ["select 1"]


def test_demo_workload_produces_matched_pairs():
    con = pe.connect()
    queries = pe.demo_workload(con)
    records, unmatched = pe.extract_queries(con, queries)

    assert records, "extractor produced no records"
    assert unmatched == 0, f"{unmatched} operators could not be aligned between the two plan trees"
    assert all(r.run_id for r in records)
    assert all(r.template_id.startswith("demo-") for r in records)

    usable = [r for r in records if r.is_usable]
    assert len(usable) >= len(queries), "every query should yield at least one usable operator"
    assert {"SEQ_SCAN", "HASH_JOIN"} <= {r.operator for r in usable}
    assert all(r.features.get("est_rows", -1) >= 0 for r in usable)


def test_records_land_in_the_log(tmp_path):
    con = pe.connect()
    records, _ = pe.extract_queries(con, pe.demo_workload(con))
    log = TelemetryLog(tmp_path / "log.jsonl")
    log.write(records, mode="w")
    reread = list(log.read())
    assert len(reread) == len(records)
    assert reread[0].operator == records[0].operator


def test_plan_contains_estimate_and_actual_together():
    con = pe.connect()
    records, _ = pe.extract_query(con, "SELECT count(*) FROM range(1000) WHERE range % 2 = 0")
    assert records
    # Not every operator carries an estimate in DuckDB (aggregates often do not),
    # so look for one that does rather than assuming the root has it.
    usable = [r for r in records if r.is_usable]
    assert usable, f"no usable operator among {[r.operator for r in records]}"
    assert any(r.act_rows == pytest.approx(500.0, rel=0.5) for r in usable)
