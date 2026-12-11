"""Apply probability replacements after validating the entire revision."""

from .event import Event
from .replace import leaf
from .snapshot import Snapshot


def revise(snapshot, changes):
    modifications = sorted(
        (snapshot.position(name), Event(name, value)) for name, value in changes.items()
    )
    rows = list(snapshot.events)
    root = snapshot.root
    for index, event in modifications:
        if rows[index] != event:
            root = leaf(root, index, event.probability)
            rows[index] = event
    return Snapshot(tuple(rows), snapshot.names, root)
