"""Recompute a path in the immutable convolution tree."""

from .factors import bernoulli
from .tree import Node, join


def leaf(node, index, probability):
    if not node.start <= index < node.stop:
        raise IndexError(index)
    if node.left is None:
        return Node(node.start, node.stop, bernoulli(probability))
    if index < node.left.stop:
        return join(leaf(node.left, index, probability), node.right)
    return join(node.left, leaf(node.right, index, probability))
