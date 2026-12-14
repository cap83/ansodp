import pytest

from ansodp.dag import Exchange, ExchangeKind, Fragment, Partitioning, PlanDAG


def make_valid_dag() -> PlanDAG:
    """Scan A (n0) and B (n1), join on n0, gather to n2."""
    fragments = (
        Fragment(id="scan_a", node="n0", partitioning=Partitioning("hash", ("id",), 4)),
        Fragment(id="scan_b", node="n1"),
        Fragment(id="join", node="n0", operators=("HASH_JOIN",)),
        Fragment(id="final", node="n2"),
    )
    exchanges = (
        Exchange("scan_a", "join", ExchangeKind.HASH_SHUFFLE, ("id",), 4),
        Exchange("scan_b", "join", ExchangeKind.BROADCAST),
        Exchange("join", "final", ExchangeKind.GATHER),
    )
    return PlanDAG(fragments=fragments, exchanges=exchanges)


def test_valid_distributed_plan_passes():
    dag = make_valid_dag()
    assert dag.validate() == []
    assert dag.sources() == ["scan_a", "scan_b"]
    assert dag.sinks() == ["final"]


def test_topological_order_puts_producers_first():
    dag = make_valid_dag()
    order = dag.topological_order()
    assert order.index("scan_a") < order.index("join")
    assert order.index("scan_b") < order.index("join")
    assert order.index("join") < order.index("final")


def test_cycle_is_rejected():
    fragments = (Fragment("a", "n0"), Fragment("b", "n0"))
    exchanges = (
        Exchange("a", "b", ExchangeKind.BROADCAST),
        Exchange("b", "a", ExchangeKind.BROADCAST),
    )
    dag = PlanDAG(fragments, exchanges)
    problems = dag.validate()
    assert any("cycle" in problem for problem in problems)
    with pytest.raises(ValueError):
        dag.topological_order()


def test_unknown_fragment_is_rejected():
    dag = PlanDAG((Fragment("a", "n0"),), (Exchange("a", "ghost", ExchangeKind.BROADCAST),))
    assert any("ghost" in problem for problem in dag.validate())


def test_multiple_sinks_are_rejected():
    fragments = (Fragment("a", "n0"), Fragment("b", "n0"), Fragment("c", "n1"))
    exchanges = (
        Exchange("a", "c", ExchangeKind.BROADCAST),
        Exchange("b", "c", ExchangeKind.BROADCAST),
    )
    # c is the only sink here; add a dangling fragment to create a second sink
    dag = PlanDAG(fragments + (Fragment("d", "n1"),), exchanges)
    assert any("sink" in problem for problem in dag.validate())


def test_exchange_constraints():
    with pytest.raises(ValueError):
        Exchange("a", "b", ExchangeKind.HASH_SHUFFLE)  # no keys
    with pytest.raises(ValueError):
        Exchange("a", "b", ExchangeKind.SALTED_HASH, ("id",), 4, salt=1)
    with pytest.raises(ValueError):
        Exchange("a", "b", ExchangeKind.GATHER, partitions=4)
    with pytest.raises(ValueError):
        Exchange("a", "b", ExchangeKind.REPLICATE_FOR_SALT, ("id",), 4, salt=1)


def test_salted_exchange_requires_salt_at_least_two():
    ok = Exchange("a", "b", ExchangeKind.SALTED_HASH, ("id",), 8, salt=2)
    assert ok.salt == 2
    with pytest.raises(ValueError):
        Partitioning("salted_hash", ("id",), 8, salt=1)


def test_gather_companion_for_salted_join():
    # A salted shuffle needs the other side replicated per salt (ADR-013).
    dag = PlanDAG(
        fragments=(Fragment("a", "n0"), Fragment("b", "n1"), Fragment("j", "n0")),
        exchanges=(
            Exchange("a", "j", ExchangeKind.SALTED_HASH, ("id",), 8, salt=2),
            Exchange("b", "j", ExchangeKind.REPLICATE_FOR_SALT, ("id",), 4, salt=2),
        ),
    )
    assert dag.validate() == []
