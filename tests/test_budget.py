from ansodp.budget import DEFAULT_BUDGET, RuntimeBudget


def test_defaults_are_the_documented_numbers():
    assert DEFAULT_BUDGET.max_model_bytes == 1_000_000
    assert DEFAULT_BUDGET.max_inference_us == 100.0
    assert DEFAULT_BUDGET.max_features == 32


def test_small_model_passes_and_large_fails():
    assert DEFAULT_BUDGET.check_model_bytes(100_000) == []
    assert DEFAULT_BUDGET.check_model_bytes(2_000_000)
    assert DEFAULT_BUDGET.is_within_target(100_000) is True
    assert DEFAULT_BUDGET.is_within_target(150_000) is True
    assert DEFAULT_BUDGET.is_within_target(600_000) is False


def test_inference_budget():
    assert DEFAULT_BUDGET.check_inference_us(5.0) == []
    assert DEFAULT_BUDGET.check_inference_us(100.0) == []
    assert DEFAULT_BUDGET.check_inference_us(101.0)


def test_feature_and_rss_budgets():
    assert DEFAULT_BUDGET.check_features(20) == []
    assert DEFAULT_BUDGET.check_features(40)
    assert DEFAULT_BUDGET.check_rss_mb(10) == []
    assert DEFAULT_BUDGET.check_rss_mb(100)


def test_model_path_size_is_read(tmp_path):
    path = tmp_path / "model.txt"
    path.write_bytes(b"x" * 10)
    assert DEFAULT_BUDGET.check_model_path(path) == []
    path.write_bytes(b"x" * 2_000_000)
    assert RuntimeBudget().check_model_path(path)
