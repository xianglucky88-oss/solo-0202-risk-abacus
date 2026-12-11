"""Rank the exact benefit of forcing each named event absent."""

from .influence import slope


def ranking(snapshot, capacity):
    benefits = [
        (event.name, event.probability * slope(snapshot, event.name, capacity))
        for event in snapshot.events
    ]
    return tuple(sorted(benefits, key=lambda row: (-row[1], row[0])))
