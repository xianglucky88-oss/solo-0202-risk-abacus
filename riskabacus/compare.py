"""Quantify law changes and largest inclusive-CDF displacement."""

from fractions import Fraction

from .distribution import mass


def delta(before, after):
    a, b = before.root.masses, after.root.masses
    difference = tuple(mass(b, k) - mass(a, k) for k in range(max(len(a), len(b))))
    current, maximum = Fraction(), Fraction()
    for value in difference:
        current += value
        maximum = max(maximum, abs(current))
    return difference, maximum
