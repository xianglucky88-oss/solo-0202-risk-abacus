"""Normalize edits to a canonical sparse order over event positions."""

from bisect import bisect_left
from operator import itemgetter

from .event import Event


def changes_for(snapshot, changes):
    edits = []
    for name, value in changes.items():
        index = snapshot.position(name)
        event = Event(name, value)
        if event != snapshot.events[index]:
            edits.append((index, event))
    return tuple(sorted(edits))


def divide(changes, stop):
    middle = bisect_left(changes, stop, key=itemgetter(0))
    return changes[:middle], changes[middle:]
