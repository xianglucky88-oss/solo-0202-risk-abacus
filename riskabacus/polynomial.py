"""Compose exact count distributions by convolution."""

from fractions import Fraction

UNIT = (Fraction(1),)


def multiply(left, right):
    result = [Fraction()] * (len(left) + len(right) - 1)
    for i, a in enumerate(left):
        if a:
            for j, b in enumerate(right):
                if b:
                    result[i + j] += a * b
    return tuple(result)
