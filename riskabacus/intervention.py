"""Project the exact single-event change without rebuilding the catalog."""

from .influence import slope
from .probability import exact
from .tails import exceed


def projected(snapshot, name, replacement, capacity):
    before = snapshot.events[snapshot.position(name)].probability
    return exceed(snapshot.root.masses, capacity) + (
        exact(replacement) - before
    ) * slope(snapshot, name, capacity)
