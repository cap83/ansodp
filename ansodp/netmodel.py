"""Network link model for the virtual cluster.

The rule this module exists to enforce (ADR-007): inter-node transfer cost is a
*physical* parameter set — bandwidth and round-trip latency — fixed before an
experiment and swept as a grid. It is never a formula fitted to make a result
look good, and it never touches *execution* time: everything that runs, runs for
real and is measured.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

BITS_PER_BYTE = 8


@dataclass(frozen=True, slots=True)
class Link:
    """One-directional point-to-point link.

    ``bandwidth_gbps`` is throughput in gigabits per second, ``rtt_ms`` is
    round-trip latency in milliseconds.
    """

    bandwidth_gbps: float = 10.0
    rtt_ms: float = 0.2

    def __post_init__(self) -> None:
        if self.bandwidth_gbps <= 0:
            raise ValueError(f"bandwidth_gbps must be > 0, got {self.bandwidth_gbps}")
        if self.rtt_ms < 0:
            raise ValueError(f"rtt_ms must be >= 0, got {self.rtt_ms}")

    @property
    def bytes_per_second(self) -> float:
        return self.bandwidth_gbps * 1e9 / BITS_PER_BYTE

    def transfer_seconds(self, nbytes: int) -> float:
        """Serialisation time for ``nbytes`` plus one round trip."""
        if nbytes < 0:
            raise ValueError(f"nbytes must be >= 0, got {nbytes}")
        return nbytes / self.bytes_per_second + self.rtt_ms / 1000.0

    def transfer_ms(self, nbytes: int) -> float:
        return self.transfer_seconds(nbytes) * 1000.0

    def bytes_within(self, seconds: float) -> int:
        """How much fits into ``seconds`` — useful when budgeting a window."""
        if seconds < 0:
            raise ValueError(f"seconds must be >= 0, got {seconds}")
        usable = seconds - self.rtt_ms / 1000.0
        return max(0, int(usable * self.bytes_per_second))


#: Presets for the sweep. rtt is what a same-rack switch gives, not loopback:
#: loopback flatters the mock cluster and hides the effect we want to study.
LINK_1G = Link(bandwidth_gbps=1.0, rtt_ms=0.25)
LINK_10G = Link(bandwidth_gbps=10.0, rtt_ms=0.20)
LINK_25G = Link(bandwidth_gbps=25.0, rtt_ms=0.15)
LINK_100G = Link(bandwidth_gbps=100.0, rtt_ms=0.10)

PRESETS: dict[str, Link] = {
    "1g": LINK_1G,
    "10g": LINK_10G,
    "25g": LINK_25G,
    "100g": LINK_100G,
}


@dataclass
class NetworkModel:
    """Default link plus optional per-node-pair overrides.

    Overrides exist so an asymmetric virtual cluster (a "slow" node, a rack
    boundary) can be expressed without inventing a different cost formula.
    """

    default: Link = LINK_10G
    overrides: dict[tuple[str, str], Link] = field(default_factory=dict)

    def set_link(self, src: str, dst: str, link: Link) -> None:
        self.overrides[(src, dst)] = link

    def link(self, src: str = "", dst: str = "") -> Link:
        return self.overrides.get((src, dst), self.default)

    def transfer_ms(self, nbytes: int, src: str = "", dst: str = "") -> float:
        return self.link(src, dst).transfer_ms(nbytes)


def sweep(
    bandwidths: Iterable[float] = (1.0, 10.0, 25.0),
    rtts: Iterable[float] = (0.1, 0.25),
) -> list[Link]:
    """The grid an experiment is run over. All of it is reported, not the best point."""
    return [Link(bandwidth_gbps=bw, rtt_ms=rtt) for bw in bandwidths for rtt in rtts]


def crossover_nbytes(
    fixed_ms: float,
    compare: Link,
    reference: Link,
    headroom: float = 1.0,
) -> float | None:
    """Data volume above which moving bytes hurts more than a fixed alternative.

    Returns ``None`` when the fixed cost can never be undercut. The point of this
    helper is to make "it depends on the network" a measurable number instead of
    a caveat in the conclusion.
    """
    if compare.bandwidth_gbps <= 0:
        raise ValueError("compare bandwidth must be > 0")
    variable = compare.bytes_per_second
    if variable <= 0 or not (0 < headroom):
        raise ValueError("headroom must be > 0")
    budget_s = fixed_ms / 1000.0 * headroom - compare.rtt_ms / 1000.0
    if budget_s <= 0:
        return 0.0
    nbytes = budget_s * variable
    # A slower reference link can never beat a faster compare link: no crossover.
    if reference.bytes_per_second <= variable:
        return None
    return nbytes
