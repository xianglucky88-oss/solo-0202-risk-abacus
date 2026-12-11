"""Recombine only the sibling factors of a withheld event."""

from .polynomial import UNIT, multiply


def without(node, position):
    if not node.start <= position < node.stop:
        raise IndexError(position)
    masses = UNIT
    while node.left is not None:
        if position < node.left.stop:
            masses = multiply(masses, node.right.masses)
            node = node.left
        else:
            masses = multiply(masses, node.left.masses)
            node = node.right
    return masses
