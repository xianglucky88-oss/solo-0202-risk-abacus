"""Validate count support, normalization, moments and optionally the full reference law."""

from .moments import summary
from .reference import enumerate_law


def verify(snapshot, *, enumerate_small=True):
    law = snapshot.root.masses
    if len(law) != len(snapshot.events) + 1 or sum(law) != 1 or min(law) < 0:
        return False
    mean, var = summary(snapshot.events)
    if sum(k * p for k, p in enumerate(law)) != mean:
        return False
    if sum((k - mean) ** 2 * p for k, p in enumerate(law)) != var:
        return False
    return not enumerate_small or law == enumerate_law(snapshot.events)
