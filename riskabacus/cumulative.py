"""Compute inclusive cumulative mass without a floating complement."""

from fractions import Fraction


def inclusive(masses, count):
    if type(count) is not int:
        raise TypeError("count must be an integer")
    return sum(masses[: max(0, count + 1)], Fraction())
