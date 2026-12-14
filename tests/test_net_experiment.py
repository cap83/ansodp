from ansodp.net_experiment import build_network, link_for, node_profiles


def test_ten_node_profiles_are_heterogeneous():
    nodes = [f"n{i}" for i in range(10)]
    profiles = node_profiles(nodes)
    assert len(profiles) == 10
    assert [p.group for p in profiles] == (
        ["fast"] * 4 + ["medium"] * 4 + ["slow", "very_slow"]
    )
    assert len({p.bandwidth_gbps for p in profiles}) == 4
    assert len({p.compute_speed for p in profiles}) == 4


def test_mixed_network_uses_the_slower_endpoint():
    nodes = [f"n{i}" for i in range(10)]
    network = build_network(nodes, "mixed")
    assert network.link("n0", "n1").bandwidth_gbps == 10.0
    assert network.link("n0", "n4").bandwidth_gbps == 1.0
    assert network.link("n0", "n8").bandwidth_gbps == 0.1
    assert network.link("n0", "n9").bandwidth_gbps == 0.01
    assert network.link("n0", "n9").rtt_ms == 50.0
    fast = build_network(nodes, "fast")
    assert fast.link("n0", "n9").bandwidth_gbps == 10.0
    wan = build_network(nodes, "wan")
    assert wan.link("n0", "n1").bandwidth_gbps == 0.1
