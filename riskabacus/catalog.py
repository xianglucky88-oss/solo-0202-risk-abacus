"""Normalize event order and reject duplicate identities."""

from .event import Event


def ordered(events):
    rows = tuple(events)
    if any(not isinstance(event, Event) for event in rows):
        raise TypeError("catalog entries must be events")
    names = {event.name for event in rows}
    if len(names) != len(rows):
        raise ValueError("duplicate event identity")
    return tuple(sorted(rows, key=lambda event: event.name))
