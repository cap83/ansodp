from ansodp.scenario import benchmark, run_scenario


def test_both_strategies_return_same_rows_and_rule_moves_less(tmp_path):
    rule = run_scenario(tmp_path / "rule", rows=20_000, parts=3, strategy="rule")
    shuffle = run_scenario(tmp_path / "shuffle", rows=20_000, parts=3, strategy="shuffle")
    salted = run_scenario(tmp_path / "salted", rows=20_000, parts=3, strategy="salted")
    adaptive = run_scenario(tmp_path / "adaptive", rows=20_000, parts=3, strategy="adaptive")

    assert rule.rows == shuffle.rows == salted.rows == adaptive.rows == 20_000
    assert rule.bytes_moved <= shuffle.bytes_moved
    assert rule.strategy == "rule"
    assert shuffle.strategy == "shuffle"
    assert salted.strategy == "salted"
    assert adaptive.strategy == "adaptive"


def test_concentrated_scenario_and_benchmark(tmp_path):
    concentrated = run_scenario(
        tmp_path / "concentrated", rows=5_000, parts=3, strategy="adaptive", concentrated=True
    )
    assert concentrated.rows == 5_000
    assert concentrated.tasks > 0

    measured = benchmark(tmp_path / "bench", rows=5_000, parts=3, strategy="rule", runs=1, warmup=0)
    assert measured.rows == 5_000
    assert measured.wall_ms >= 0


def test_parallel_execution_matches_rows(tmp_path):
    for strategy in ("rule", "shuffle", "salted", "adaptive"):
        result = run_scenario(
            tmp_path / strategy,
            rows=5_000,
            parts=3,
            strategy=strategy,
            concentrated=True,
            parallel=True,
        )
        assert result.rows == 5_000
