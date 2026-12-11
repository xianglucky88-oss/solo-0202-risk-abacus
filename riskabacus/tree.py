"""Build an immutable convolution tree over canonical event positions."""

from dataclasses import dataclass

from .factors import bernoulli
from .polynomial import UNIT, multiply


@dataclass(frozen=True)
class Node:
    start: int
    stop: int
    masses: tuple
    left: object = None
    right: object = None


def join(left, right):
    return Node(
        left.start, right.stop, multiply(left.masses, right.masses), left, right
    )


def build(events, start, stop):
    if start == stop:
        return Node(start, stop, UNIT)
    if stop == start + 1:
        return Node(start, stop, bernoulli(events[start].probability))
    mid = (start + stop) // 2
    return join(build(events, start, mid), build(events, mid, stop))
