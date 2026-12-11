"""Apply probability replacements after validating the entire revision."""

from .patches import changes_for
from .replace import many
from .snapshot import Snapshot


def revise(snapshot, changes):
    modifications = changes_for(snapshot, changes)
    if not modifications:
        return snapshot
    rows = list(snapshot.events)
    for index, event in modifications:
        rows[index] = event
    probabilities = tuple((index, event.probability) for index, event in modifications)
    return Snapshot(tuple(rows), snapshot.names, many(snapshot.root, probabilities))
