"""Enumerate outcomes without using the convolution tree."""

from fractions import Fraction
from itertools import product
from math import prod


def enumerate_law(events):
    count = len(events)
    if count > 18:
        raise ValueError("reference enumerator is limited to 18 events")
    totals = [Fraction()] * (count + 1)
    for outcomes in product((0, 1), repeat=count):
        probability = prod(
            e.probability if flag else 1 - e.probability
            for e, flag in zip(events, outcomes)
        )
        totals[sum(outcomes)] += probability
    return tuple(totals)
