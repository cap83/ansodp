"""Small serialisable Bloom-filter and HyperLogLog sketches.

These are building blocks for the sidecar statistics catalog. They are pure
Python and meant for block/subset metadata, not for row-by-row execution.
"""

from __future__ import annotations

import base64
import hashlib
import math
import struct
from typing import Iterable


def _value_bytes(value: object) -> bytes:
    return value if isinstance(value, bytes) else str(value).encode("utf-8")


class BloomFilter:
    """A simple Bloom filter with double hashing."""

    def __init__(self, bits: int, hashes: int = 7, data: bytes | None = None) -> None:
        if bits < 1 or hashes < 1:
            raise ValueError("bits and hashes must be >= 1")
        self.bits = bits
        self.hashes = hashes
        self._data = bytearray((bits + 7) // 8) if data is None else bytearray(data)
        if len(self._data) * 8 < bits:
            raise ValueError("data is shorter than the declared bit count")
        if len(self._data) != (bits + 7) // 8:
            raise ValueError("data does not match the declared bit count")

    @staticmethod
    def _hash_parts(value: object) -> tuple[int, int]:
        digest = hashlib.blake2b(_value_bytes(value), digest_size=16).digest()
        h1 = int.from_bytes(digest[:8], "big")
        h2 = int.from_bytes(digest[8:], "big") or 1
        return h1, h2

    def add(self, value: object) -> None:
        h1, h2 = self._hash_parts(value)
        for index in range(self.hashes):
            position = (h1 + index * h2) % self.bits
            self._data[position >> 3] |= 1 << (position & 7)

    def may_contain(self, value: object) -> bool:
        h1, h2 = self._hash_parts(value)
        for index in range(self.hashes):
            position = (h1 + index * h2) % self.bits
            if not (self._data[position >> 3] & (1 << (position & 7))):
                return False
        return True

    def union(self, other: "BloomFilter") -> "BloomFilter":
        if self.bits != other.bits or self.hashes != other.hashes:
            raise ValueError("Bloom filters have incompatible parameters")
        merged = BloomFilter(self.bits, self.hashes)
        merged._data = bytearray(a | b for a, b in zip(self._data, other._data))
        return merged

    def overlaps(self, other: "BloomFilter") -> bool:
        """True if the two filters may share at least one value.

        False means the underlying value sets are provably disjoint (no false
        negatives), which makes it safe to skip a join pair.
        """
        if self.bits != other.bits or self.hashes != other.hashes:
            raise ValueError("Bloom filters have incompatible parameters")
        return any(a & b for a, b in zip(self._data, other._data))

    def to_bytes(self) -> bytes:
        return struct.pack(">II", self.bits, self.hashes) + bytes(self._data)

    @classmethod
    def from_bytes(cls, payload: bytes) -> "BloomFilter":
        if len(payload) < 8:
            raise ValueError("Bloom payload is too short")
        bits, hashes = struct.unpack(">II", payload[:8])
        return cls(bits, hashes, payload[8:])

    def to_base64(self) -> str:
        return base64.b64encode(self.to_bytes()).decode("ascii")

    @classmethod
    def from_base64(cls, payload: str) -> "BloomFilter":
        return cls.from_bytes(base64.b64decode(payload))

    @classmethod
    def from_values(
        cls,
        values: Iterable[object],
        *,
        bits_per_item: int = 10,
        hashes: int = 7,
        min_bits: int = 1024,
    ) -> "BloomFilter":
        if bits_per_item < 1:
            raise ValueError("bits_per_item must be >= 1")
        items = list(values)
        bits = max(min_bits, len(items) * bits_per_item)
        bloom = cls(bits, hashes)
        for value in items:
            bloom.add(value)
        return bloom


class HyperLogLog:
    """HyperLogLog cardinality sketch with a compact serialized form."""

    def __init__(self, precision: int = 12, registers: bytes | None = None) -> None:
        if not 4 <= precision <= 16:
            raise ValueError("precision must be in [4, 16]")
        self.precision = precision
        self.m = 1 << precision
        self.registers = bytearray(self.m) if registers is None else bytearray(registers)
        if len(self.registers) != self.m:
            raise ValueError("register array does not match precision")

    @staticmethod
    def _hash(value: object) -> int:
        return int.from_bytes(hashlib.blake2b(_value_bytes(value), digest_size=8).digest(), "big")

    def add(self, value: object) -> None:
        hashed = self._hash(value)
        index = hashed & (self.m - 1)
        remaining = hashed >> self.precision
        if remaining == 0:
            rank = (64 - self.precision) + 1
        else:
            rank = (64 - self.precision) - remaining.bit_length() + 1
        if rank > self.registers[index]:
            self.registers[index] = rank

    def merge(self, other: "HyperLogLog") -> "HyperLogLog":
        if self.precision != other.precision:
            raise ValueError("HLL sketches have different precision")
        return HyperLogLog(
            self.precision,
            bytes(max(a, b) for a, b in zip(self.registers, other.registers)),
        )

    def count(self) -> float:
        m = self.m
        alpha = 0.7213 / (1.0 + 1.079 / m) if m >= 128 else 0.673
        raw = alpha * m * m / sum(2.0 ** (-register) for register in self.registers)
        zeros = self.registers.count(0)
        if raw <= 2.5 * m and zeros:
            raw = m * math.log(m / zeros)
        return raw

    def to_bytes(self) -> bytes:
        return bytes([self.precision]) + bytes(self.registers)

    @classmethod
    def from_bytes(cls, payload: bytes) -> "HyperLogLog":
        if not payload:
            raise ValueError("HLL payload is empty")
        return cls(payload[0], payload[1:])

    def to_base64(self) -> str:
        return base64.b64encode(self.to_bytes()).decode("ascii")

    @classmethod
    def from_base64(cls, payload: str) -> "HyperLogLog":
        return cls.from_bytes(base64.b64decode(payload))

    @classmethod
    def from_values(cls, values: Iterable[object], *, precision: int = 12) -> "HyperLogLog":
        sketch = cls(precision)
        for value in values:
            sketch.add(value)
        return sketch
