from ansodp.uber_c2 import QUERY_TEMPLATES, build_queries


def test_uber_c2_builds_all_templates():
    sqls = build_queries("2019-02-01", "2019-05-01", 5)
    assert set(sqls) == set(QUERY_TEMPLATES)
    assert all(sql.strip().upper().startswith("SELECT") for sql in sqls.values())
    assert "LIMIT 5" in sqls["single"]
    assert "JOIN locations" in sqls["two_filter"]
