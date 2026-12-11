"""Condition the count law on observed named events and shift successes."""

from fractions import Fraction

from .factors import bernoulli
from .polynomial import UNIT, multiply


def observed(snapshot, outcomes):
    positions = {snapshot.position(name): flag for name, flag in outcomes.items()}
    if any(type(v) is not bool for v in positions.values()):
        raise TypeError("outcomes must be booleans")
    known, shift, masses = Fraction(1), 0, UNIT
    for i, event in enumerate(snapshot.events):
        if i in positions:
            outcome = positions[i]
            known *= bernoulli(event.probability)[int(outcome)]
            shift += int(outcome)
        else:
            masses = multiply(masses, bernoulli(event.probability))
    if not known:
        raise ValueError("conditioning event has zero probability")
    return (Fraction(),) * shift + masses, known
