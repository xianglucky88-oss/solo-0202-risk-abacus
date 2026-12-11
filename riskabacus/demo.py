"""Run qualified-count examples, including exact rare and deterministic events."""

import sys
from fractions import Fraction as F

from .aggregate import merge
from .allocation import minimum
from .attribution import given_exceedance
from .audit import verify
from .calibration import max_cdf_error
from .compare import delta
from .condition import observed
from .cumulative import inclusive
from .distribution import masses
from .event import Event
from .fold import sequential
from .influence import slope
from .intervention import projected
from .moments import summary
from .ordering import ranking
from .revisions import revise
from .risk import measure
from .scenario import score_options, select
from .snapshot import compile
from .support import endpoints
from .tails import exceed


def run(flow):
    events = (
        Event("clock", 1),
        Event("heater", "1/2"),
        Event("board", "1/3"),
        Event("spare", 0),
    )
    state = compile(events)
    if flow == "law":
        assert masses(state) == (0, F(1, 3), F(1, 2), F(1, 6), 0)
        assert endpoints(state) == (1, 3) and masses(state) == sequential(events)
    elif flow == "tail":
        assert inclusive(masses(state), 2) == F(5, 6)
        reading = minimum(state, "1/6")
        assert (reading.capacity, reading.exceedance, reading.expected_excess) == (
            2,
            F(1, 6),
            F(1, 6),
        )
        rare = compile((Event("rare", F(1, 10**100)),))
        assert exceed(masses(rare), 0) == F(1, 10**100)
    elif flow == "attribution":
        assert dict(ranking(state, 2))["board"] == F(1, 6)
        assert given_exceedance(state, "board", 2) == 1
        law, probability = observed(state, {"heater": False})
        assert probability == F(1, 2) and law == (0, F(2, 3), F(1, 3), 0)
    elif flow == "updates":
        updated = revise(state, {"board": 0})
        assert updated.root.right is state.root.right and delta(state, updated)[1] == F(
            1, 6
        )
        assert masses(state) != masses(updated)
    elif flow == "policy":
        assert projected(state, "board", 0, 2) == 0
        ranks = select(state, 1, {"board": {"board": 0}, "heater": {"heater": 0}})
        assert ranks[0][0] == "heater" and ranks[0][1] == measure(
            revise(state, {"heater": 0}), 1
        )
    elif flow == "audit":
        merged = merge(compile(events[:2]), compile(events[2:]))
        assert verify(merged) and max_cdf_error(state, masses(merged)) == 0
    elif flow == "merge":
        grouped = merge(compile(events[:1]), compile(events[1:]))
        assert masses(grouped) == masses(state)
        try:
            merge(grouped, state)
        except ValueError:
            pass
        else:
            raise AssertionError("duplicate identities were counted twice")
    elif flow == "condition":
        law, probability = observed(state, {"board": True, "spare": False})
        assert probability == F(1, 3) and law == (0, 0, F(1, 2), F(1, 2))
        try:
            observed(state, {"spare": True})
        except ValueError:
            pass
        else:
            raise AssertionError("zero-mass conditioning event accepted")
    elif flow == "sensitivity":
        original = measure(state, 1).exceedance
        altered = measure(revise(state, {"board": F(2, 3)}), 1).exceedance
        assert altered - original == F(1, 3) * slope(state, "board", 1)
        assert masses(state) == sequential(events)
    elif flow == "joint_revision":
        updated = revise(state, {"board": "1/4", "clock": "3/4"})
        assert updated.root.right is state.root.right
        assert masses(updated) == sequential(updated.events)
        try:
            revise(state, {"board": "1/4", "clock": 2})
        except ValueError:
            assert masses(state) == sequential(events)
        else:
            raise AssertionError("invalid batch was accepted")
    elif flow == "scenario_reuse":
        options = {
            "base": {},
            "joint-a": {"board": "1/4", "heater": "1/4"},
            "joint-b": {"board": "1/4", "heater": "3/4"},
            "contradiction": {"spare": 1},
        }
        outcomes = {"clock": True, "spare": False}
        report = score_options(state, 1, options, outcomes=outcomes)
        direct = score_options(state, 1, options, outcomes=outcomes, cache_entries=0)
        assert report.ranked == direct.ranked and report.impossible == direct.impossible
        assert report.work.sublaws_computed < direct.work.sublaws_computed
        assert report.impossible[0].name == "contradiction"
        assert report.ranked[0].name == "joint-a"
        assert report.ranked[0].risk.exceedance == F(7, 16)
        assert report.ranked[0].risk.expected_excess == F(1, 2)
        print(f"{flow} PASS ({report.work.sublaws_computed}/{direct.work.sublaws_computed} sublaws)")
        return
    elif flow == "moments":
        mean, variance = summary(events)
        assert mean == F(11, 6) and variance == F(17, 36)
        law = masses(state)
        assert sum(i * mass for i, mass in enumerate(law)) == mean
        assert sum((i - mean) ** 2 * mass for i, mass in enumerate(law)) == variance
    else:
        raise ValueError(flow)
    print(f"{flow} PASS")


if __name__ == "__main__":
    run(sys.argv[1])
