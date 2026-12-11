"""Find the smallest nonnegative capacity satisfying a tail limit."""

from .probability import exact


def capacity(masses, allowance):
    remainder = 1 - exact(allowance)
    for k, value in enumerate(masses):
        remainder -= value
        if remainder <= 0:
            return k
    raise ValueError("distribution mass does not normalize")
