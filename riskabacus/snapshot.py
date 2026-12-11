"""Expose a canonical immutable name index and distribution root."""

from bisect import bisect_left
from dataclasses import dataclass

from .catalog import ordered
from .tree import Node, build


@dataclass(frozen=True)
class Snapshot:
    events: tuple
    names: tuple
    root: Node

    def position(self, name):
        index = bisect_left(self.names, name)
        if index == len(self.names) or self.names[index] != name:
            raise KeyError(name)
        return index


def compile(events):
    rows = ordered(events)
    return Snapshot(
        rows, tuple(event.name for event in rows), build(rows, 0, len(rows))
    )
