"""Bind one independent Bernoulli factor to a stable event identity."""

from dataclasses import dataclass

from .probability import exact


@dataclass(frozen=True)
class Event:
    name: str
    probability: object

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("event name must be nonempty")
        object.__setattr__(self, "probability", exact(self.probability))
