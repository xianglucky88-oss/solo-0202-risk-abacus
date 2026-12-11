"""Derive exact first-order tail sensitivity from the withheld event law."""

from .distribution import mass
from .exclude import without


def slope(snapshot, name, capacity):
    return mass(without(snapshot.root, snapshot.position(name)), capacity)
