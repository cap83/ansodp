from ansodp.train_cost import _features, _kinds, _scenario_id


def _record():
    return {
        "config_id": "rows100_p3_hot0.5_c0_r0",
        "strategy": "rule",
        "parallel": True,
        "nodes": 3,
        "task": {
            "kind": "join",
            "rows_in": 10,
            "bytes_in": 100,
            "inputs": ["a", "b"],
            "latency_ms": 2.0,
        },
    }


def test_scenario_id_strips_repeat():
    assert _scenario_id(_record()) == "rows100_p3_hot0.5_c0"


def test_features_are_built_from_inputs_only():
    record = _record()
    kinds = _kinds([record])
    names = ["rows_in", "bytes_in", "has_rows_in", "has_bytes_in", "parallel", "nodes", "n_inputs", "kind_join"]
    values = _features(record, kinds, names)
    assert values == [10.0, 100.0, 1.0, 1.0, 1.0, 3.0, 2.0, 1.0]


def test_missing_inputs_are_flagged_not_zeroed():
    record = _record()
    record["task"].pop("rows_in")
    record["task"].pop("bytes_in")
    kinds = _kinds([record])
    names = ["rows_in", "bytes_in", "has_rows_in", "has_bytes_in"]
    values = _features(record, kinds, names)
    assert values == [-1.0, -1.0, 0.0, 0.0]
