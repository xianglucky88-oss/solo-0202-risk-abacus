"""Compute exceedance probabilities directly from their support."""

from fractions import Fraction


def exceed(masses, capacity):
    if type(capacity) is not int:
        raise TypeError("capacity must be an integer")
    return sum(masses[max(0, capacity + 1) :], Fraction())
