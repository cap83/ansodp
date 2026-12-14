import math

import pytest

from ansodp import metrics, netmodel
from ansodp.correction import (
    ConstantCorrector,
    IdentityCorrector,
    ResidualCorrector,
    conformal_halfwidth,
    log_residual,
)
from ansodp.telemetry import FragmentRecord, TelemetryLog


# ---------------------------------------------------------------- metrics ---


def test_q_error_is_symmetric():
    assert metrics.q_error(100, 200) == pytest.approx(2.0)
    assert metrics.q_error(200, 100) == pytest.approx(2.0)


def test_q_error_edge_cases():
    assert metrics.q_error(0, 0) == 1.0
    assert metrics.q_error(0, 5) == math.inf
    assert metrics.q_error(7, 7) == pytest.approx(1.0)
    with pytest.raises(ValueError):
        metrics.q_error(-1, 5)


def test_percentile_interpolates():
    values = [1, 2, 3, 4, 5]
    assert metrics.percentile(values, 0.0) == 1
    assert metrics.percentile(values, 1.0) == 5
    assert metrics.percentile(values, 0.5) == 3
    assert metrics.percentile([42], 0.9) == 42


def test_improvement_ratio_below_one_means_worse():
    baseline = {"p90": 10.0}
    assert metrics.improvement_ratio(baseline, {"p90": 2.0}) == pytest.approx(5.0)
    assert metrics.improvement_ratio(baseline, {"p90": 20.0}) == pytest.approx(0.5)


# -------------------------------------------------------------- netmodel ---


def test_transfer_time_matches_bandwidth_and_rtt():
    link = netmodel.Link(bandwidth_gbps=1.0, rtt_ms=0.25)
    # 125e6 bytes = 1e9 bits = exactly one second at 1 Gbit/s
    assert link.transfer_seconds(125_000_000) == pytest.approx(1.00025)
    assert link.transfer_seconds(0) == pytest.approx(0.00025)
    assert netmodel.LINK_10G.transfer_ms(125_000_000) == pytest.approx(100.2)


def test_link_rejects_nonsense():
    with pytest.raises(ValueError):
        netmodel.Link(bandwidth_gbps=0)
    with pytest.raises(ValueError):
        netmodel.Link(rtt_ms=-1)
    with pytest.raises(ValueError):
        netmodel.LINK_10G.transfer_seconds(-5)


def test_link_bytes_within_is_zero_below_rtt():
    link = netmodel.Link(bandwidth_gbps=10.0, rtt_ms=5.0)
    assert link.bytes_within(0.001) == 0
    assert link.bytes_within(1.0) == int((1.0 - 0.005) * link.bytes_per_second)


def test_network_model_overrides_one_pair_only():
    model = netmodel.NetworkModel(default=netmodel.LINK_10G)
    model.set_link("n0", "n1", netmodel.LINK_1G)
    assert model.link("n0", "n1") is netmodel.LINK_1G
    assert model.link("n0", "n2") is netmodel.LINK_10G
    assert model.transfer_ms(10**9, "n0", "n2") < model.transfer_ms(10**9, "n0", "n1")


def test_sweep_covers_the_grid():
    grid = netmodel.sweep(bandwidths=(1.0, 10.0), rtts=(0.1,))
    assert len(grid) == 2


def test_crossover_is_none_when_faster_link_can_never_lose():
    fast = netmodel.LINK_1G
    slower = netmodel.LINK_10G
    assert netmodel.crossover_nbytes(fixed_ms=1000.0, compare=slower, reference=fast) is None
    assert netmodel.crossover_nbytes(fixed_ms=1000.0, compare=fast, reference=slower) > 0


# -------------------------------------------------------------- correction ---


def test_identity_corrector_reproduces_the_baseline():
    correction = IdentityCorrector().correct({"est_rows": 123.0})
    assert correction.apply(1000.0) == pytest.approx(1000.0)
    assert correction.bounds(1000.0) == (pytest.approx(1000.0), pytest.approx(1000.0))


def test_constant_corrector_applies_the_factor():
    correction = ConstantCorrector(2.0, halfwidth=0.1).correct({})
    assert correction.apply(100.0) == pytest.approx(200.0)
    lo, hi = correction.bounds(100.0)
    assert lo < 200.0 < hi
    assert correction.is_confident(threshold=1.5) is True
    assert correction.is_confident(threshold=1.1) is False


def test_residual_corrector_roundtrip():
    class Doubler:
        def predict(self, features):
            return math.log(2.0)

    corrector = ResidualCorrector(Doubler(), halfwidth=0.0)
    assert corrector.correct({}).apply(50.0) == pytest.approx(100.0)


def test_conformal_halfwidth_grows_with_alpha_and_data():
    residuals = [0.01, 0.2, -0.3, 0.5, -0.05]
    wide = conformal_halfwidth(residuals, alpha=0.01)
    narrow = conformal_halfwidth(residuals, alpha=0.5)
    assert wide >= narrow >= 0.01
    with pytest.raises(ValueError):
        conformal_halfwidth(residuals, alpha=0.0)
    with pytest.raises(ValueError):
        conformal_halfwidth([])


def test_log_residual_is_zero_for_a_perfect_estimate():
    assert log_residual(100.0, 100.0) == pytest.approx(0.0)
    assert log_residual(100.0, 200.0) == pytest.approx(math.log(2.0))


# --------------------------------------------------------------- telemetry ---


def _record(**kwargs):
    payload = dict(
        run_id="r1",
        query_id="q1",
        template_id="tpch-q03",
        operator_path="0/1",
        operator="HASH_JOIN",
        est_rows=100.0,
        act_rows=400.0,
    )
    payload.update(kwargs)
    return FragmentRecord(**payload)


def test_telemetry_roundtrip(tmp_path):
    path = tmp_path / "log.jsonl"
    log = TelemetryLog(path)
    log.write([_record(), _record(operator_path="0/2")])
    records = list(log.read())
    assert len(records) == 2
    assert records[0].operator == "HASH_JOIN"
    assert records[0].ratio == pytest.approx(4.0)
    assert log.count() == 2
    assert log.training_pairs() == [(100.0, 400.0), (100.0, 400.0)]


def test_record_without_estimate_is_not_trainable():
    assert _record(est_rows=None).is_usable is False
    assert _record(est_rows=0.0).is_usable is False
    assert _record(act_rows=None).is_usable is False


def test_newer_schema_is_rejected():
    payload = _record().to_dict()
    payload["schema_version"] = 99
    with pytest.raises(ValueError):
        FragmentRecord.from_dict(payload)


def test_world_context_fields_are_optional_and_roundtrip():
    record = _record(snapshot_id="s1", partition_count=4, salt=2, skew_ratio=3.5)
    back = FragmentRecord.from_dict(record.to_dict())
    assert back.snapshot_id == "s1"
    assert back.partition_count == 4
    assert back.salt == 2
    assert back.skew_ratio == 3.5
    # records written before v2 load with defaults
    payload = _record().to_dict()
    for key in ("snapshot_id", "step_id", "partition_count", "salt", "skew_ratio"):
        payload.pop(key, None)
    payload["schema_version"] = 1
    old = FragmentRecord.from_dict(payload)
    assert old.snapshot_id is None and old.salt == 1
