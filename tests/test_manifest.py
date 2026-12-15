from ansodp.manifest import BlockRef, ManifestStore, make_snapshot


def test_snapshot_roundtrip_and_atomic_current(tmp_path):
    store = ManifestStore(tmp_path / "manifest")
    block_a = BlockRef("a", "facts", "/tmp/a.parquet", rows=10, bytes=100)
    block_b = BlockRef("b", "facts", "/tmp/b.parquet", rows=20, bytes=200)
    first = make_snapshot("facts", [block_a, block_b], snapshot_id="s1")
    first_path = store.write(first)
    assert first_path.exists()
    assert first.total_rows == 30
    assert store.current("facts") == first

    second = make_snapshot(
        "facts", [block_b], snapshot_id="s2", parent_id="s1"
    )
    store.write(second)
    assert store.current("facts") == second
    assert store.read("facts", "s1") == first
    assert store.list_ids("facts") == ("s1", "s2")
    assert not list((tmp_path / "manifest" / "facts").glob("*.tmp"))
