"""Compute expected excess counts above a nonnegative quota."""

from fractions import Fraction


def excess(masses, capacity):
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative integer")
    return sum((k * p for k, p in enumerate(masses[capacity + 1 :], 1)), Fraction())
