import pytest

from ansodp.mdtp_uber import parse_nodes


def test_parse_nodes():
    assert parse_nodes(["node-a=2019-02,2019-03", "node-b=2019-04"]) == [
        ("node-a", ["2019-02", "2019-03"]),
        ("node-b", ["2019-04"]),
    ]


def test_parse_nodes_rejects_bad_specs():
    with pytest.raises(ValueError):
        parse_nodes(["node-b"])
    with pytest.raises(ValueError):
        parse_nodes(["host="])
