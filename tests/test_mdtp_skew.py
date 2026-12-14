from ansodp.mdtp_skew import HOT_KEY, MODES, SKEW_QUERY, generate_sql


def test_generate_sql_scales_and_hot_key():
    sql = generate_sql(10, hot_percent=90, hot_key=HOT_KEY)
    assert "range(10)" in sql
    assert "B00256" in sql
    assert "< 90" in sql
    assert "fhv" in sql


def test_skew_query_and_modes():
    assert "skew_facts" in SKEW_QUERY and "bases" in SKEW_QUERY
    assert set(MODES) == {"broadcast", "adaptive", "salted", "shuffle"}
