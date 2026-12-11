"""Condition the count law by removing observed factors from the version tree."""

from fractions import Fraction

from .observations import bind
from .patches import divide
from .polynomial import UNIT, multiply


def _unobserved(node, positions):
    if not positions:
        return node.masses
    if node.left is None:
        return UNIT
    left, right = divide(positions, node.left.stop)
    one, two = _unobserved(node.left, left), _unobserved(node.right, right)
    if one == UNIT:
        return two
    if two == UNIT:
        return one
    return multiply(one, two)


def observed(snapshot, outcomes):
    positions = bind(snapshot, outcomes)
    known = Fraction(1)
    shift = sum(flag for _, flag in positions)
    for index, flag in positions:
        p = snapshot.events[index].probability
        known *= p if flag else 1 - p
    if not known:
        raise ValueError("conditioning event has zero probability")
    return (Fraction(),) * shift + _unobserved(snapshot.root, positions), known
