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
from . import tiering


def _calibration_case():
    """The shared demo batch used by the ``calibration`` workflow check."""
    epsilon = F(1, 10**12)
    tiers = (
        tiering.Tier(
            "steady",
            (tiering.Accident(100, F(1, 2)), tiering.Accident(250, F(1, 2))),
        ),
        tiering.Tier(
            "elevated",
            (tiering.Accident(150, F(1, 2)), tiering.Accident(300, F(1, 2))),
        ),
        tiering.Tier(
            "severe",
            (
                tiering.Accident(100, F(1, 10)),
                tiering.Accident(400, F(1, 10)),
                tiering.Accident(1000000, epsilon),
            ),
        ),
    )
    training = tuple(
        tiering.Window(name, low, high)
        for name, low, high in (
            ("w-atom-0", 0, 0),
            ("w-band-0-100", 0, 100),
            ("w-band-100-300", 100, 300),
            ("w-atom-150", 150, 150),
            ("w-band-250-350", 250, 350),
            ("w-atom-350", 350, 350),
            ("w-atom-400", 400, 400),
            ("w-atom-450", 450, 450),
            ("w-atom-500", 500, 500),
            ("w-band-100-500", 100, 500),
            ("w-band-0-500", 0, 500),
        )
    )
    holdout = tuple(
        tiering.Window(name, low, high, threshold)
        for name, low, high, threshold in (
            ("h-band-0-100", 0, 100, 100),
            ("h-band-250-450", 250, 450, 450),
            ("h-band-400-500", 400, 500, 500),
            ("h-band-0-1000500", 0, 1000500, 1000000),
            ("h-zero-tail", 0, 100, 200),
            ("h-true-zero", 0, 500, 1000600),
        )
    )
    first = (
        ("w-atom-0", "w-band-0-100", "w-band-100-300"),
        ("w-atom-150", "w-band-250-350", "w-atom-350", "w-atom-400"),
        ("w-atom-450", "w-atom-500", "w-band-100-500", "w-band-0-500"),
    )
    second = (
        ("w-band-0-500", "w-atom-500"),
        ("w-atom-450", "w-atom-400", "w-atom-350"),
        ("w-atom-150", "w-band-250-350"),
        ("w-band-100-500",),
        ("w-atom-0", "w-band-0-100", "w-band-100-300"),
    )
    batches = (
        tiering.BatchGate(
            "B-alpha",
            ("w-atom-0", "w-band-0-100", "w-atom-150", "w-band-250-350"),
            "-5.30",
        ),
        tiering.BatchGate(
            "B-beta",
            ("w-atom-350", "w-atom-400", "w-atom-450", "w-band-100-500"),
            "-9.10",
        ),
        tiering.BatchGate(
            "B-gamma",
            ("w-atom-500", "w-band-100-300", "w-band-0-500"),
            "-6.75",
        ),
    )
    return tiers, training, holdout, first, second, batches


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
    elif flow == "calibration":
        tiers, training, holdout, first, second, batches = _calibration_case()
        initial = (F(1, 2), F(1, 4), F(1, 4))
        reference = tiering.calibrate(
            tiers, training, holdout, initial_weights=initial,
            gates=batches, allocation=first,
        )
        alternate = tiering.calibrate(
            tiers, training, holdout, initial_weights=initial,
            gates=batches, allocation=second,
        )
        plain = tiering.calibrate(tiers, training, holdout, initial_weights=initial)
        assert tiering.compare_reports(reference, alternate).ok
        assert tiering.independent_audit(reference, tiers, training, holdout).ok
        assert tiering.independent_audit(alternate, tiers, training, holdout).ok
        assert reference.weights == alternate.weights == plain.weights
        assert reference.likelihood_after == alternate.likelihood_after
        assert reference.log_likelihood_after == alternate.log_likelihood_after
        assert reference.nondecreasing
        assert reference.weights != reference.initial_weights
        assert sum(reference.weights) == 1 and all(w >= 0 for w in reference.weights)
        assert all(sum(row.new_posterior) == 1 for row in reference.training)
        assert all(row.met for row in reference.gates)
        assert any(row.floor > row.before for row in reference.gates)
        assert reference.zero_tail and not reference.zero_tail[0].probability
        assert any(0 < row.probability < F(1, 10**12) for row in reference.holdout)
        assert not reference.incomplete
        assert tiering.count_law(tiers[0]) == tiering.count_law(tiers[1])
        assert tiering.claim_law(tiers[0]) != tiering.claim_law(tiers[1])
        for tier in tiers:
            assert tiering.claim_law(tier) == tiering.enumerate_claim_law(tier)
        listed = tiering.calibrate(
            tiers,
            training + (tiering.Window("partial", 0, None),),
            holdout,
            initial_weights=initial,
        )
        assert [row.name for row in listed.incomplete] == ["partial"]
        assert listed.weights == reference.weights
        assert listed.likelihood_after == reference.likelihood_after
        try:
            tiering.calibrate(
                tiers, (tiering.Window("partial", 0, None),), holdout
            )
        except tiering.NoTrainingWindows:
            pass
        else:
            raise AssertionError("no complete training window still published weights")
        try:
            tiering.calibrate(
                tiers, training, holdout + (tiering.Window("impossible", 200, 240, 220),)
            )
        except tiering.UncalibratableBatch as blocked:
            assert blocked.windows == ("impossible",)
        else:
            raise AssertionError("an impossible complete window was accepted")
        try:
            tiering.calibrate(
                tiers, training, holdout,
                gates=(tiering.BatchGate("too-high", ("w-atom-0",), "-0.1"),),
            )
        except tiering.GateFailure:
            pass
        else:
            raise AssertionError("a missed batch floor was accepted")
        print(f"{flow} PASS ({len(reference.training)} train / {len(reference.holdout)} holdout)")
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
