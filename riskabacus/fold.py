"""Compile the distribution by one-factor updates for constrained callers."""

from .factors import bernoulli
from .polynomial import UNIT, multiply


def sequential(events):
    law = UNIT
    for event in events:
        law = multiply(law, bernoulli(event.probability))
    return law
