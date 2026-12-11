"""Retain only coefficients needed for the threshold and recover exact severity."""

from dataclasses import dataclass
from fractions import Fraction

from .polynomial import UNIT
from .risk import Risk


@dataclass(frozen=True)
class Summary:
    prefix: tuple
    mean: Fraction
    evidence: Fraction = Fraction(1)


def convolve(left, right, count):
    if not count:
        return ()
    if left == UNIT:
        return right
    if right == UNIT:
        return left
    values = [Fraction()] * min(count, len(left) + len(right) - 1)
    for i, a in enumerate(left):
        if a:
            for j in range(min(len(right), len(values) - i)):
                if right[j]:
                    values[i + j] += a * right[j]
    return tuple(values)


def at_capacity(summary, capacity, shift):
    if not summary.evidence:
        return None
    threshold = capacity - shift
    exceedance = 1 - sum(summary.prefix, Fraction())
    shortfall = sum(
        ((threshold - k) * p for k, p in enumerate(summary.prefix)), Fraction()
    )
    return Risk(capacity, exceedance, summary.mean - threshold + shortfall)
