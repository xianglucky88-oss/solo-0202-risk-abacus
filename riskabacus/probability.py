"""Convert exact probability inputs and reject implicit floating rounding."""

from fractions import Fraction


def exact(value):
    if isinstance(value, bool) or not isinstance(value, (Fraction, int, str)):
        raise TypeError("probabilities use Fraction, int or rational strings")
    result = Fraction(value)
    if not 0 <= result <= 1:
        raise ValueError("probability outside [0,1]")
    return result
