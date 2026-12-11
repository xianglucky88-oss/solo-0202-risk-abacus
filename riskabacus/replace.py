"""Copy the union of affected paths and join each changed ancestor once."""

from .patches import divide
from .tree import factor, join


def many(node, changes):
    if not changes:
        return node
    if node.left is None:
        return factor(node.start, changes[0][1])
    left, right = divide(changes, node.left.stop)
    return join(many(node.left, left), many(node.right, right))


def leaf(node, index, probability):
    if not node.start <= index < node.stop:
        raise IndexError(index)
    return many(node, ((index, probability),))
