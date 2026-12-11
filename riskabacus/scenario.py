"""Rank scenario risks using shared conditional sublaws and exact tail metrics."""

from dataclasses import dataclass
from fractions import Fraction

from .observations import bind
from .patches import changes_for
from .prefixlaw import at_capacity
from .risk import Risk
from .scenario_cache import ScenarioCache, Work


@dataclass(frozen=True)
class Scenario:
    name: str
    risk: Risk | None
    evidence: Fraction


@dataclass(frozen=True)
class Evaluation:
    ranked: tuple[Scenario, ...]
    impossible: tuple[Scenario, ...]
    work: Work


def _overlay(snapshot, changes, observations):
    probabilities = {i: event.probability for i, event in changes}
    outcomes = dict(observations)
    return tuple(
        (i, probabilities.get(i, snapshot.events[i].probability), outcomes.get(i))
        for i in sorted(probabilities.keys() | outcomes.keys())
    )


def score_options(snapshot, capacity, options, *, outcomes=None, cache_entries=4096):
    if type(capacity) is not int or capacity < 0:
        raise ValueError("capacity must be a nonnegative integer")
    if type(cache_entries) is not int or cache_entries < 0:
        raise ValueError("cache_entries must be a nonnegative integer")
    if not options:
        raise ValueError("no candidate scenarios")
    observations = bind(snapshot, {} if outcomes is None else outcomes)
    shift = sum(flag for _, flag in observations)
    overlays = tuple(
        (name, _overlay(snapshot, changes_for(snapshot, changes), observations))
        for name, changes in options.items()
    )
    prefix_size = min(len(snapshot.events) + 1, max(0, capacity - shift + 1))
    cache = ScenarioCache(prefix_size, cache_entries)
    ranked, impossible = [], []
    for name, overlay in overlays:
        reading = cache.evaluate(snapshot.root, overlay)
        risk = at_capacity(reading, capacity, shift)
        result = Scenario(name, risk, reading.evidence)
        (impossible if risk is None else ranked).append(result)
    ranked.sort(key=lambda entry: (
        entry.risk.exceedance, entry.risk.expected_excess, entry.name
    ))
    return Evaluation(tuple(ranked), tuple(impossible), cache.work())


def select(snapshot, capacity, options):
    return tuple((row.name, row.risk) for row in score_options(snapshot, capacity, options).ranked)
