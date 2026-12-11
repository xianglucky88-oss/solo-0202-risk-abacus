"""Share bounded conditional sublaws across overlays on one immutable snapshot."""

from dataclasses import dataclass
from fractions import Fraction

from .factors import bernoulli
from .patches import divide
from .polynomial import UNIT
from .prefixlaw import Summary, convolve


@dataclass(frozen=True)
class Work:
    sublaws_computed: int
    sublaws_reused: int
    prefix_convolutions: int
    cached_sublaws: int


class ScenarioCache:
    def __init__(self, count, capacity):
        self.count = count
        self.capacity = capacity
        self.entries = {}
        self.computed = self.reused = self.convolutions = 0

    def evaluate(self, node, overlay):
        key = (node.start, node.stop, overlay)
        if key in self.entries:
            self.reused += 1
            return self.entries[key]
        self.computed += 1
        reading = self._calculate(node, overlay)
        if len(self.entries) < self.capacity:
            self.entries[key] = reading
        return reading

    def _calculate(self, node, overlay):
        if not overlay:
            return Summary(node.masses[:self.count], node.mean)
        if node.left is None:
            _, probability, outcome = overlay[0]
            if outcome is None:
                return Summary(bernoulli(probability)[:self.count], probability)
            evidence = probability if outcome else 1 - probability
            return Summary(UNIT[:self.count], Fraction(), evidence)
        l_edits, r_edits = divide(overlay, node.left.stop)
        left = self.evaluate(node.left, l_edits)
        if not left.evidence:
            return left
        right = self.evaluate(node.right, r_edits)
        if not right.evidence:
            return right
        if self.count and left.prefix != UNIT and right.prefix != UNIT:
            self.convolutions += 1
        return Summary(
            convolve(left.prefix, right.prefix, self.count),
            left.mean + right.mean,
            left.evidence * right.evidence,
        )

    def work(self):
        return Work(self.computed, self.reused, self.convolutions, len(self.entries))
