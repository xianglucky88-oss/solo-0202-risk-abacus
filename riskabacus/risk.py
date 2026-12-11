"""Produce a paired exceedance and severity reading."""

from dataclasses import dataclass

from .stoploss import excess
from .tails import exceed


@dataclass(frozen=True)
class Risk:
    capacity: int
    exceedance: object
    expected_excess: object


def measure(snapshot, capacity):
    return Risk(
        capacity,
        exceed(snapshot.root.masses, capacity),
        excess(snapshot.root.masses, capacity),
    )
