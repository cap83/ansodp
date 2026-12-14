import pytest

duckdb = pytest.importorskip("duckdb")

from ansodp.uber_scenario import run_uber  # noqa: E402


def _fhv_file(tmp_path):
    path = tmp_path / "fhv_tripdata_2019-02.parquet"
    con = duckdb.connect()
    con.execute(
        f"""
        COPY (
            SELECT CASE WHEN range % 3 = 0 THEN 'B1' WHEN range % 3 = 1 THEN 'B2' ELSE 'B3' END AS dispatching_base_num,
                   TIMESTAMP '2019-02-01 00:00:00' + INTERVAL (range) MINUTE AS pickup_datetime,
                   TIMESTAMP '2019-02-01 00:10:00' + INTERVAL (range) MINUTE AS dropOff_datetime,
                   CASE WHEN range % 4 = 0 THEN NULL ELSE (range % 5)::DOUBLE END AS PUlocationID,
                   (range % 7)::DOUBLE AS DOlocationID,
                   NULL::DOUBLE AS SR_Flag,
                   'A' AS Affiliated_base_number
            FROM range(60)
        ) TO '{path.as_posix()}' (FORMAT PARQUET)
        """
    )
    con.close()
    return path


@pytest.mark.parametrize("query_kind", ["single", "two"])
@pytest.mark.parametrize("strategy", ["rule", "shuffle"])
def test_uber_join_matches_reference(tmp_path, query_kind, strategy):
    file_path = _fhv_file(tmp_path)
    result = run_uber(
        tmp_path / "work",
        [file_path],
        ["2019-02"],
        strategy=strategy,
        nodes=("n0", "n1"),
        query_kind=query_kind,
        limit=5,
    )
    assert result.matches_reference is True
    assert result.rows > 0
    assert result.rows <= 5
    assert result.tasks > 0
