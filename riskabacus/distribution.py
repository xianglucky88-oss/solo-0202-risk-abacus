"""Read exact probabilities over the finite count support."""

from fractions import Fraction


def mass(masses, count):
    if type(count) is not int:
        raise TypeError("count must be an integer")
    return masses[count] if 0 <= count < len(masses) else Fraction()


def masses(snapshot):
    return snapshot.root.masses
