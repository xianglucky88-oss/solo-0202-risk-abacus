"""Calculate exact count expectation and variance independently of enumeration."""

from fractions import Fraction


def summary(events):
    mean = sum((e.probability for e in events), Fraction())
    variance = sum((e.probability * (1 - e.probability) for e in events), Fraction())
    return mean, variance
