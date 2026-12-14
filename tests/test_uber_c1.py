from ansodp.uber_c1 import HOLDOUT_TEMPLATES, build_queries


def test_uber_c1_templates_and_holdout():
    queries = build_queries()
    ids = {name for name, _ in queries}
    assert len(queries) == 24
    assert HOLDOUT_TEMPLATES <= ids
    assert all(sql.strip().upper().startswith(("SELECT", "WITH")) for _, sql in queries)
