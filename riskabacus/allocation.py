"""Choose and verify the least capacity at a given risk target."""

from .quantile import capacity
from .risk import measure


def minimum(snapshot, allowance):
    return measure(snapshot, capacity(snapshot.root.masses, allowance))
