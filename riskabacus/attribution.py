"""Compute an event's conditional occurrence probability on exceedance."""

from .exclude import without
from .tails import exceed


def given_exceedance(snapshot, name, capacity):
    position = snapshot.position(name)
    normalization = exceed(snapshot.root.masses, capacity)
    if not normalization:
        raise ValueError("no positive exceedance mass")
    return (
        snapshot.events[position].probability
        * exceed(without(snapshot.root, position), capacity - 1)
        / normalization
    )
