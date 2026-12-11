"""Build an immutable convolution tree over canonical event positions."""

from dataclasses import dataclass
from fractions import Fraction

from .factors import bernoulli
from .polynomial import UNIT, multiply


@dataclass(frozen=True)
class Node:
    start: int
    stop: int
    masses: tuple
    left: object = None
    right: object = None
    mean: Fraction = Fraction()


def join(left, right):
    return Node(
        left.start,
        right.stop,
        multiply(left.masses, right.masses),
        left,
        right,
        left.mean + right.mean,
    )


def factor(index, probability):
    return Node(index, index + 1, bernoulli(probability), mean=probability)


def build(events, start, stop):
    if start == stop:
        return Node(start, stop, UNIT)
    if stop == start + 1:
        return factor(start, events[start].probability)
    mid = (start + stop) // 2
    return join(build(events, start, mid), build(events, mid, stop))
