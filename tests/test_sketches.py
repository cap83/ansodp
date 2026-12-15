import duckdb

from ansodp.sketches import BloomFilter, HyperLogLog
from ansodp.stats_catalog import StatsCatalog, measure_distributions


def test_bloom_filter_roundtrip_and_union():
    bloom = BloomFilter.from_values(["a", "b", "c", "d"])
    assert bloom.may_contain("a") and bloom.may_contain("d")
    assert not bloom.may_contain("not-present")
    restored = BloomFilter.from_base64(bloom.to_base64())
    assert restored.may_contain("b")
    other = BloomFilter.from_values(["e", "f"], bits_per_item=bloom.bits // 2, min_bits=bloom.bits)
    # Equal parameters are required for union.
    merged = bloom.union(BloomFilter(bloom.bits, bloom.hashes, bytes([0] * ((bloom.bits + 7) // 8))))
    assert merged.may_contain("c")


def test_hyperloglog_roundtrip_and_merge():
    values = [f"v{i}" for i in range(1000)]
    sketch = HyperLogLog.from_values(values, precision=12)
    assert 900 <= sketch.count() <= 1100
    restored = HyperLogLog.from_base64(sketch.to_base64())
    assert 900 <= restored.count() <= 1100
    merged = HyperLogLog.from_values(values[:500], precision=12).merge(
        HyperLogLog.from_values(values[500:], precision=12)
    )
    assert 900 <= merged.count() <= 1100


def test_measure_distributions_supports_independent_hll_bloom_and_hll_sampling():
    con = duckdb.connect()
    try:
        con.execute("CREATE TABLE t AS SELECT range AS k FROM range(1000)")
        hll_only = measure_distributions(
            con, "t", table="t", subset="t", node="n0", columns=["k"],
            with_hll=True, with_bloom=False,
        )[0]
        bloom_only = measure_distributions(
            con, "t", table="t", subset="t", node="n0", columns=["k"],
            with_bloom=True, with_hll=False,
        )[0]
        sampled = measure_distributions(
            con, "t", table="t", subset="t", node="n0", columns=["k"],
            with_hll=True, with_bloom=True, hll_sample_fraction=0.25,
        )[0]
    finally:
        con.close()
    assert hll_only.hll is not None and hll_only.bloom is None
    assert bloom_only.bloom is not None and bloom_only.hll is None
    assert sampled.bloom is not None and sampled.hll is not None
    assert sampled.hll_sample_fraction == 0.25


def test_measure_distributions_with_sketches(tmp_path):
    con = duckdb.connect()
    try:
        con.execute("CREATE TABLE t AS SELECT range AS k FROM range(100)")
        records = measure_distributions(
            con, "t", table="t", subset="t", node="n0", columns=["k"], with_sketches=True
        )
    finally:
        con.close()
    record = records[0]
    assert record.hll is not None and record.bloom is not None
    assert 80 <= HyperLogLog.from_base64(record.hll).count() <= 120
    bloom = BloomFilter.from_base64(record.bloom)
    assert bloom.may_contain("0") and bloom.may_contain("99")
    catalog = StatsCatalog(records)
    path = tmp_path / "stats.jsonl"
    catalog.write_jsonl(path)
    loaded = StatsCatalog.from_jsonl(path)
    assert loaded.get("t", "k").bloom == record.bloom
    assert loaded.get("t", "k").hll == record.hll
