import pytest

from ansodp.cost_model import TaskCostModel, meta_path_for
from ansodp.mdtp_plan import parse_nodes

NAMES = [
    "rows_in",
    "bytes_in",
    "has_rows_in",
    "has_bytes_in",
    "parallel",
    "nodes",
    "n_inputs",
    "kind_join",
    "kind_shuffle",
]


class _FakeBooster:
    def feature_name(self):
        return list(NAMES)

    def predict(self, matrix):
        return [0.0 for _ in matrix]


def test_cost_model_builds_features_and_predicts_latency():
    model = TaskCostModel(_FakeBooster(), NAMES, ["join", "shuffle"], "fake")
    assert model.predict_task("join", 100, 1000, parallel=True, nodes=3, n_inputs=2) == 1.0
    assert model.predict_tasks(
        [
            {"kind": "join", "rows_in": 100, "bytes_in": 1000, "n_inputs": 2},
            {"kind": "shuffle", "rows_in": 50, "bytes_in": 500, "n_inputs": 1},
        ],
        parallel=False,
        nodes=3,
    ) == 2.0


def test_cost_model_rejects_feature_order_mismatch():
    class WrongBooster(_FakeBooster):
        def feature_name(self):
            return list(reversed(NAMES))

    with pytest.raises(ValueError):
        TaskCostModel(WrongBooster(), NAMES, ["join"], "fake")


def test_meta_path_is_next_to_model():
    assert meta_path_for("data/cost_model.txt").as_posix() == "data/cost_model.txt.meta.json"


def test_parse_mdtp_nodes():
    assert parse_nodes("n0=grpc://node-a:58815,n1=grpc://node-b:58815") == {
        "n0": "grpc://node-a:58815",
        "n1": "grpc://node-b:58815",
    }
