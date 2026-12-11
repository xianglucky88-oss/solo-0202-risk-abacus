"""Combine independent catalogs, guarding against double-identified events."""

from .snapshot import compile


def merge(*snapshots):
    return compile(event for snapshot in snapshots for event in snapshot.events)
