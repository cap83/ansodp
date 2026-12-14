import textwrap

import pytest

from ansodp.vcluster import VirtualCluster, set_yaml_scalars

TEMPLATE = textwrap.dedent(
    """\
    # mdtpdb server configuration
    metadata_db: data/system.db
    metadata_template: config/catalog_template.duckdb
    default_db_path: data/main

    compaction:
      enabled: true
      interval_seconds: 60

    sessions:
      max_sessions: 8
      memory_per_session_mb: 0
      threads_per_session: 0
      storage_dir: data/sessions

    metrics:
      enabled: true
      host: 127.0.0.1
      port: 9090

    host: 0.0.0.0
    pg_port: 5432
    flight_port: 8815
    """
)


def test_scalars_are_rewritten_and_comments_kept():
    result = set_yaml_scalars(
        TEMPLATE,
        {
            ("pg_port",): 55432,
            ("metrics", "port"): 19090,
            ("sessions", "storage_dir"): "data/sessions",
        },
    )
    assert "pg_port: 55432" in result
    assert "  port: 19090" in result
    assert result.startswith("# mdtpdb server configuration")
    assert "interval_seconds: 60" in result  # untouched neighbour
    assert "max_sessions: 8" in result


def test_missing_key_raises_instead_of_being_ignored():
    with pytest.raises(KeyError):
        set_yaml_scalars(TEMPLATE, {("no_such_key",): 1})


def test_nested_key_is_not_confused_with_top_level():
    result = set_yaml_scalars(TEMPLATE, {("metrics", "host"): "127.0.0.2"})
    assert "  host: 127.0.0.2" in result
    assert "\nhost: 0.0.0.0" in result  # the top-level host stays untouched


def test_cluster_ports_are_unique_and_ordered(tmp_path):
    cluster = VirtualCluster(tmp_path, nodes=4)
    specs = cluster.specs()
    assert [s.name for s in specs] == ["n0", "n1", "n2", "n3"]
    for attribute in ("pg_port", "flight_port", "metrics_port"):
        ports = [getattr(s, attribute) for s in specs]
        assert len(set(ports)) == len(ports)


def test_materialize_writes_one_self_contained_config_per_node(tmp_path):
    mdtpdb = tmp_path / "mdtpdb"
    (mdtpdb / "config").mkdir(parents=True)
    (mdtpdb / "config" / "server.yaml").write_text(TEMPLATE, encoding="utf-8")
    (mdtpdb / "config" / "catalog_template.duckdb").write_bytes(b"not-a-real-catalog")

    cluster = VirtualCluster(tmp_path / "cluster", nodes=3, mdtpdb_dir=mdtpdb, python_exe="python")
    specs = cluster.materialize()

    assert len(specs) == 3
    for spec in specs:
        assert spec.config_path.exists()
        assert (spec.root / "config" / "catalog_template.duckdb").exists()
        assert (spec.data_dir / "sessions").is_dir()
        text = spec.config_path.read_text(encoding="utf-8")
        assert f"pg_port: {spec.pg_port}" in text
        assert f"flight_port: {spec.flight_port}" in text
        assert "enabled: false" in text  # compaction is off for virtual nodes


def test_materialize_fails_loudly_without_mdtpdb(tmp_path):
    cluster = VirtualCluster(tmp_path / "cluster", nodes=2, mdtpdb_dir=tmp_path / "missing")
    with pytest.raises(FileNotFoundError):
        cluster.materialize()
