"""Evaluate explicit potential revisions against a fixed capacity."""

from .revisions import revise
from .risk import measure


def select(snapshot, capacity, options):
    if not options:
        raise ValueError("no candidate scenarios")
    reports = [
        (name, measure(revise(snapshot, changes), capacity))
        for name, changes in options.items()
    ]
    return tuple(
        sorted(
            reports, key=lambda row: (row[1].exceedance, row[1].expected_excess, row[0])
        )
    )
