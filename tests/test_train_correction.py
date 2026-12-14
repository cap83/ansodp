from ansodp.metrics import q_error_summary
from ansodp.telemetry import FragmentRecord, TelemetryLog
from ansodp.train_correction import HOLDOUT_TEMPLATES, Example, evaluate, load_examples


def _record(template, est=100.0, act=200.0, features=None):
    return FragmentRecord(
        run_id="r",
        query_id="q",
        template_id=template,
        operator_path="root",
        operator="HASH_JOIN",
        est_rows=est,
        act_rows=act,
        features=features or {"est_rows": est, "depth": 0.0},
    )


def test_holdout_is_seven_tpch_templates():
    assert len(HOLDOUT_TEMPLATES) == 7
    assert all(name.startswith("tpch-q") for name in HOLDOUT_TEMPLATES)


def test_zero_actuals_and_missing_estimates_are_dropped(tmp_path):
    path = tmp_path / "log.jsonl"
    TelemetryLog(path).write(
        [
            _record("a", act=0.0),
            _record("a", est=None),
            _record("a", est=100.0, act=250.0),
        ],
        mode="w",
    )
    examples, names = load_examples(path)
    assert len(examples) == 1
    assert names == ["depth", "est_rows"]
    assert examples[0].act == 250.0
    assert examples[0].est == 100.0


def test_identity_predictor_reproduces_baseline():
    examples = [
        Example(template="t", features=(0.0,), est=10.0, act=40.0),
        Example(template="t", features=(0.0,), est=10.0, act=20.0),
    ]
    baseline = evaluate(examples, lambda example: 0.0)
    expected = q_error_summary([(10.0, 40.0), (10.0, 20.0)])
    assert baseline["median"] == expected["median"]
    assert baseline["p90"] == expected["p90"]


def test_predictions_are_clipped():
    examples = [Example(template="t", features=(0.0,), est=10.0, act=10.0)]
    summary = evaluate(examples, lambda example: 1000.0)
    assert summary["median"] < 1e7  # clipped to e^6, not e^1000
