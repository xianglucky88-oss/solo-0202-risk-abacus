"""Independent verification for riskabacus.stockout.

The reference implementation here is written independently from the module:
it uses exact Fraction arithmetic for the small hand cases and a separate
floating enumeration for randomized cross-checks.  Gradients are checked by
central finite differences.
"""

import math
import random
import sys
from fractions import Fraction

sys.path.insert(0, "/workspace")

from riskabacus.stockout import (  # noqa: E402
    CENSORED,
    Arrival,
    Censored,
    Engine,
    Exhausted,
    Window,
    Withdrawal,
    compile_window,
    holdout_survival,
    outcome_law,
    train_batch,
)


def sigmoid(z):
    if z >= 0:
        e = math.exp(-z)
        return 1.0 / (1.0 + e)
    e = math.exp(z)
    return e / (1.0 + e)


def adjusted_probability(arrival, offsets):
    base = Fraction(arrival.baseline)
    if base in (0, 1):
        return float(base)
    p = float(base)
    z = math.log(p / (1 - p)) + offsets[arrival.category]
    return sigmoid(z)


def reference_simulate(window, successes):
    """Independent simulation; successes maps arrival event id -> bool."""

    stock = window.initial_stock
    for event in sorted(window.events, key=lambda e: (e.shift, e.order)):
        if isinstance(event, Withdrawal):
            stock -= event.pieces
            if stock <= 0:
                return Exhausted(event.shift)
        else:
            base = Fraction(event.baseline)
            fired = base == 1 or (base not in (0, 1) and successes[event.event_id])
            if fired:
                stock += event.pieces
    return CENSORED


def reference_law(window, offsets, stop_shift=None):
    random_events = [
        e for e in window.events
        if isinstance(e, Arrival) and Fraction(e.baseline) not in (0, 1)
    ]
    probs = {e.event_id: adjusted_probability(e, offsets) for e in random_events}
    total = 0.0
    buckets = {}
    for mask in range(1 << len(random_events)):
        successes = {
            e.event_id: bool((mask >> i) & 1)
            for i, e in enumerate(random_events)
        }
        weight = 1.0
        for i, e in enumerate(random_events):
            weight *= probs[e.event_id] if (mask >> i) & 1 else 1 - probs[e.event_id]
        timeline = window.events
        if stop_shift is not None:
            timeline = [e for e in timeline if e.shift <= stop_shift]
        trimmed = Window(
            window.window_id, window.initial_stock, tuple(timeline),
            CENSORED, window.complete,
        )
        outcome = reference_simulate(trimmed, successes)
        key = "censor" if isinstance(outcome, Censored) else outcome.shift
        buckets[key] = buckets.get(key, 0.0) + weight
        total += weight
    return total, buckets


def approx(a, b, tol=1e-12):
    scale = max(1.0, abs(a), abs(b))
    return abs(a - b) <= tol * scale


def test_deterministic_endpoints_and_ordering():
    # Fixed arrival always succeeds; arrival order 0 precedes withdrawal order 1.
    events = (
        Arrival("a1", 0, 0, 5, "fast", 1),
        Withdrawal(0, 1, 6),
        Arrival("a2", 0, 2, 10, "slow", 0),  # impossible, never adds stock
    )
    win = Window("ord", 3, events, CENSORED)
    engine = Engine([win])
    report = engine.train({"fast": 0.7, "slow": -2.0})
    assert report.total_nll == -math.log(1.0)
    assert report.gradient == {}
    loss = report.window_losses[0]
    assert loss.probability == 1.0 and not loss.structural_zero

    # Swap the order: withdrawal first exhausts before the guaranteed arrival.
    swapped = (
        Withdrawal(0, 0, 6),
        Arrival("a1", 0, 1, 5, "fast", 1),
        Arrival("a2", 0, 2, 10, "slow", 0),
    )
    win2 = Window("ord2", 3, swapped, Exhausted(0))
    report2 = Engine([win2]).train({"fast": 0.0, "slow": 0.0})
    assert report2.total_nll == 0.0
    print("ordering/endpoints OK")


def test_hand_computed_single_category():
    # stock 2; shift 0 withdrawal of 2 exhausts unless the one arrival (2 pcs)
    # succeeds first.  One random arrival, baseline 1/2, offset 0 -> p=1/2.
    events = (
        Arrival("r", 0, 0, 2, "c", Fraction(1, 2)),
        Withdrawal(0, 1, 2),
    )
    exhausted = Window("e", 2, events, Exhausted(0))
    censored = Window("c", 2, events, CENSORED)
    offsets = {"c": 0.0}

    rep_e = Engine([exhausted]).train(offsets)
    assert approx(rep_e.total_nll, math.log(2))
    # d -ln p(fail)/d offset, p(fail)=sigmoid(-z): gradient = sigmoid(z)=1/2
    assert approx(rep_e.gradient["c"], 0.5)

    rep_c = Engine([censored]).train(offsets)
    assert approx(rep_c.total_nll, math.log(2))
    # -ln p(success): gradient = -p(fail) = -1/2
    assert approx(rep_c.gradient["c"], -0.5)

    # Independent reference and exact-Fraction probability at offset 0.
    total, buckets = reference_law(exhausted, offsets)
    assert approx(total, 1.0)
    assert approx(buckets[0], 0.5) and approx(buckets["censor"], 0.5)
    print("hand case OK")


def reference_gradient(window, offsets, observation=None):
    """Independent score-method gradient written separately from the module."""

    if observation is None:
        observation = window.observation
    random_events = [
        e for e in window.events
        if isinstance(e, Arrival) and Fraction(e.baseline) not in (0, 1)
    ]
    probs = [adjusted_probability(e, offsets) for e in random_events]
    categories = sorted({e.category for e in random_events})
    numerator = {c: 0.0 for c in categories}
    evidence = 0.0
    for mask in range(1 << len(random_events)):
        successes = {
            e.event_id: bool((mask >> i) & 1)
            for i, e in enumerate(random_events)
        }
        weight = 1.0
        for i, e in enumerate(random_events):
            weight *= probs[i] if (mask >> i) & 1 else 1 - probs[i]
        outcome = reference_simulate(window, successes)
        if (isinstance(observation, Censored) and isinstance(outcome, Censored)) or (
            isinstance(outcome, Exhausted)
            and isinstance(observation, Exhausted)
            and outcome.shift == observation.shift
        ):
            evidence += weight
            for category in categories:
                score = 0.0
                for i, e in enumerate(random_events):
                    if e.category != category:
                        continue
                    # d/d offset of log configuration weight = x - p.
                    score += ((mask >> i) & 1) - probs[i]
                numerator[category] += weight * score
    if evidence == 0.0:
        return 0.0, {c: 0.0 for c in categories}
    # Negative log-likelihood gradient is minus the evidence score.
    return evidence, {c: -numerator[c] / evidence for c in categories}


def contract_tolerance(reference_value):
    return max(1e-9, 1e-9 * abs(reference_value))


def test_reference_gradient_contract(seed=99, trials=60):
    rng = random.Random(seed)
    categories = ["alpha", "beta", "gamma", "delta"]
    for trial in range(trials):
        n_random = rng.randint(1, 8)
        events = [Withdrawal(rng.randint(0, 3), 0, rng.randint(1, 6))]
        used = set()
        for i in range(n_random):
            category = categories[rng.randrange(4)]
            used.add(category)
            events.append(Arrival(
                f"r{i}", rng.randint(0, 3), i + 1,
                rng.randint(1, 5), category,
                Fraction(rng.randint(1, 8), rng.randint(9, 12)),
            ))
        for i in range(rng.randint(0, 3)):
            events.append(Arrival(
                f"f{i}", rng.randint(0, 3), 10 + i,
                rng.randint(1, 4), categories[rng.randrange(4)],
                rng.choice((0, 1)),
            ))
        offsets = {c: rng.uniform(-3, 3) for c in categories}
        provisional = Window("w", rng.randint(1, 10), tuple(events), CENSORED)
        total, buckets = reference_law(provisional, offsets)
        key = rng.choice(list(buckets))
        observation = CENSORED if key == "censor" else Exhausted(key)
        win = Window("w", provisional.initial_stock, tuple(events), observation)
        law = outcome_law(compile_window(win), offsets)
        evidence, grad_ref = reference_gradient(win, offsets)
        assert approx(law.probability, evidence, 1e-12)
        for category in used:
            tolerance = contract_tolerance(grad_ref[category])
            assert abs(law.grad[category] - grad_ref[category]) <= tolerance, (
                trial, category, law.grad[category], grad_ref[category]
            )
    print(f"reference gradient 1e-9 contract OK ({trials} windows, {len(categories)} categories)")


def test_finite_difference_random_windows(seed=1234, trials=40):
    rng = random.Random(seed)
    categories = ["x", "y", "z"]
    for trial in range(trials):
        n_random = rng.randint(0, 8)
        n_fixed = rng.randint(0, 3)
        n_withdrawals = rng.randint(1, 5)
        stock = rng.randint(1, 8)
        events = []
        order_counter = 0
        for i in range(n_withdrawals):
            shift = rng.randint(0, 3)
            events.append(Withdrawal(shift, order_counter, rng.randint(1, 5)))
            order_counter += 1
        for i in range(n_fixed):
            shift = rng.randint(0, 3)
            events.append(Arrival(
                f"fix{i}", shift, order_counter, rng.randint(1, 4),
                categories[rng.randrange(3)], rng.choice((0, 1)),
            ))
            order_counter += 1
        used_categories = set()
        for i in range(n_random):
            shift = rng.randint(0, 3)
            category = categories[rng.randrange(3)]
            used_categories.add(category)
            events.append(Arrival(
                f"r{i}", shift, order_counter, rng.randint(1, 4),
                category, Fraction(rng.randint(1, 5), rng.randint(6, 10)),
            ))
            order_counter += 1
        offsets = {c: rng.uniform(-2, 2) for c in categories}
        provisional = Window("w", stock, tuple(events), CENSORED)
        total, buckets = reference_law(provisional, offsets)
        assert approx(total, 1.0, 1e-10)
        # Pick an observation with positive support.
        key = rng.choice(list(buckets))
        observation = CENSORED if key == "censor" else Exhausted(key)
        win = Window("w", stock, tuple(events), observation)
        compiled = compile_window(win)
        law = outcome_law(compiled, offsets)
        assert approx(law.probability, buckets[key], 1e-10), (trial, law.probability, buckets[key])

        eps = 1e-6
        for category in categories:
            if category not in law.grad:
                assert category not in used_categories
                continue
            bumped = dict(offsets)
            bumped[category] += eps
            backed = dict(offsets)
            backed[category] -= eps
            p_plus = outcome_law(compiled, bumped).probability
            p_minus = outcome_law(compiled, backed).probability
            numerical = -(math.log(p_plus) - math.log(p_minus)) / (2 * eps)
            analytical = law.grad[category]
            assert approx(numerical, analytical, 1e-6), (
                trial, category, numerical, analytical
            )
    print(f"finite differences OK ({trials} random windows)")


def test_censoring_holdout_and_allocation():
    events = (
        Arrival("r0", 0, 0, 3, "c", Fraction(1, 2)),
        Withdrawal(0, 1, 4),
        Withdrawal(1, 0, 2),
    )
    win = Window("h", 3, events, CENSORED)
    missing = Window("hm", 2, (Withdrawal(0, 0, 1),), None, complete=False)
    offsets = {"c": 0.0}
    engine = Engine([win, missing])
    # Through end of shift 0: survive only if arrival succeeds (stock 6 -> 2).
    report0 = engine.holdout(offsets, 0)
    surv0 = report0.survival[0]
    assert approx(surv0.survival, 0.5) and surv0.surviving == 1
    assert report0.incomplete == ("hm",)
    # Through shift 1: even with arrival, stock 2 then withdrawal 2 exhausts.
    report1 = engine.holdout(offsets, 1)
    surv1 = report1.survival[0]
    assert surv1.survival == 0.0 and surv1.surviving == 0
    total, buckets = reference_law(win, offsets, stop_shift=0)
    assert approx(buckets["censor"], 0.5)
    print("holdout OK")


def test_structural_zero_missing_and_empty_batch():
    # Withdrawal exceeds stock in shift 0 before any arrival can help.
    impossible = Window(
        "zero", 1,
        (Withdrawal(0, 0, 2), Arrival("late", 1, 0, 5, "c", Fraction(1, 2))),
        CENSORED,
    )
    good = Window(
        "good", 5,
        (Arrival("g", 0, 0, 1, "c", Fraction(1, 2)), Withdrawal(0, 1, 2)),
        CENSORED,
    )
    missing = Window("miss", 2, (Withdrawal(0, 0, 1),), None, complete=False)
    engine = Engine([impossible, good, missing])
    report = engine.train({"c": 0.0})
    assert report.valid and math.isinf(report.total_nll) and report.gradient is None
    assert report.zero_support == ("zero",)
    assert report.incomplete == ("miss",)
    zero_loss = next(row for row in report.window_losses if row.window_id == "zero")
    assert zero_loss.structural_zero and zero_loss.probability == 0.0
    assert zero_loss.gradient == {"c": 0.0} and zero_loss.support_counts == {"c": 0}

    only_missing = Engine([missing]).train({"c": 0.0})
    assert not only_missing.valid and only_missing.total_nll is None
    assert only_missing.incomplete == ("miss",)

    # Functional shortcuts keep the same identities.
    shortcut = train_batch([impossible, good, missing], {"c": 0.0})
    assert shortcut.zero_support == ("zero",) and shortcut.incomplete == ("miss",)
    surv = holdout_survival([good], {"c": 0.0}, 0)
    assert surv.survival[0].window_id == "good" and surv.incomplete == ()
    print("structural zero / missing / empty OK")


def test_extreme_offsets_stability():
    events = (
        Arrival("r", 0, 0, 4, "c", Fraction(1, 1000)),
        Withdrawal(0, 1, 3),
    )
    win = Window("e", 2, events, Exhausted(0))  # observed failure
    offsets = {"c": 45.0}  # success becomes near-certain, failure extremely rare
    law = outcome_law(compile_window(win), offsets)
    assert 0.0 < law.probability < 1e-15
    # Gradient of -ln p(failure): p(failure)=sigmoid(-(z0+b)) -> sigmoid(z0+b).
    p0 = 1 / 1000
    expected = sigmoid(math.log(p0 / (1 - p0)) + 45.0)
    assert approx(law.grad["c"], expected, 1e-9)
    print("extreme offset stability OK")


def test_allocation_identity():
    w1 = Window("a", 3, (Withdrawal(0, 0, 2),), Exhausted(0))
    w2 = Window(
        "b", 4,
        (Arrival("r", 0, 0, 2, "c", Fraction(1, 2)), Withdrawal(0, 1, 5)),
        Exhausted(0),
    )
    engine = Engine([w1, w2])
    alloc = engine.allocate({"c": 0.3}, ("a",), ("b",), 0)
    direct_train = engine.train({"c": 0.3}, ("a",))
    direct_hold = engine.holdout({"c": 0.3}, 0, ("b",))
    assert alloc.training == direct_train and alloc.holdout == direct_hold
    print("allocation OK")


def test_validation_rules():
    # More than eight random arrivals is rejected.
    too_many = tuple(
        Arrival(f"r{i}", 0, i, 1, "c", Fraction(1, 2)) for i in range(9)
    )
    try:
        Window("too", 5, too_many, CENSORED)
    except ValueError:
        pass
    else:
        raise AssertionError("nine random arrivals were accepted")

    # Exactly eight is the supported bound.
    eight = tuple(
        Arrival(f"r{i}", 0, i, 1, "c", Fraction(1, 2)) for i in range(8)
    )
    assert compile_window(Window("ok", 5, eight, CENSORED)).width == 8

    # Same shift/order position cannot hold two actions.
    clash = (
        Withdrawal(1, 0, 1),
        Arrival("r", 1, 0, 1, "c", Fraction(1, 2)),
    )
    try:
        Window("clash", 5, clash, CENSORED)
    except ValueError:
        pass
    else:
        raise AssertionError("duplicate shift/order position was accepted")
    print("validation rules OK")


def test_representative_batch_and_timing():
    # Many registered withdrawals but only a little reachable stock: early
    # exhaustion makes the later timeline irrelevant to the observed shift.
    rng = random.Random(7)
    windows = []
    for w in range(6):
        events = [Withdrawal(0, 9, rng.randint(2, 4))]
        events.extend(
            Withdrawal(shift, order, rng.randint(1, 3))
            for shift in range(1, 6) for order in range(4)
        )
        for i in range(rng.randint(1, 8)):
            events.append(Arrival(
                f"r{w}-{i}", rng.randint(0, 2), 10 + i,
                rng.randint(1, 2), rng.choice(["metal", "seal"]),
                Fraction(rng.randint(1, 4), 10),
            ))
        provisional = Window(f"w{w}", rng.randint(1, 3), tuple(events), CENSORED)
        _, buckets = reference_law(provisional, {"metal": 0.2, "seal": -0.4})
        key = rng.choice(list(buckets))
        observation = CENSORED if key == "censor" else Exhausted(key)
        windows.append(Window(
            f"w{w}", provisional.initial_stock, tuple(events), observation
        ))
    engine = Engine(windows)
    import time
    start = time.perf_counter()
    report = engine.train({"metal": 0.2, "seal": -0.4})
    holdout = engine.holdout({"metal": 0.2, "seal": -0.4}, 5)
    elapsed = time.perf_counter() - start
    assert report.valid and report.gradient is not None
    assert len(holdout.survival) == len(windows)
    for row in report.window_losses:
        ref_evidence, _ = reference_gradient(
            next(w for w in windows if w.window_id == row.window_id),
            {"metal": 0.2, "seal": -0.4},
        )
        assert abs(row.probability - ref_evidence) <= contract_tolerance(ref_evidence)
    assert elapsed < 5.0
    print(f"representative batch OK in {elapsed * 1000:.1f} ms")


def test_two_whole_window_allocations_and_timing():
    # Two disjoint whole-window allocations of the same complete inputs, with
    # more categories but identical scale; both use the same parameter version.
    rng = random.Random(2026)
    many_categories = [f"cat{k}" for k in range(8)]
    windows = []
    for w in range(8):
        events = [Withdrawal(0, 0, rng.randint(1, 4))]
        for i in range(rng.randint(1, 8)):
            events.append(Arrival(
                f"r{w}-{i}", rng.randint(0, 3), i + 1,
                rng.randint(1, 3), many_categories[rng.randrange(8)],
                Fraction(rng.randint(1, 5), 10),
            ))
        provisional = Window(f"w{w}", rng.randint(1, 6), tuple(events), CENSORED)
        offsets = {c: rng.uniform(-2, 2) for c in many_categories}
        _, buckets = reference_law(provisional, offsets)
        key = rng.choice(list(buckets))
        observation = CENSORED if key == "censor" else Exhausted(key)
        windows.append(Window(
            f"w{w}", provisional.initial_stock, tuple(events), observation
        ))
    offsets = {c: (-0.3 + 0.17 * i) for i, c in enumerate(many_categories)}
    engine = Engine(windows)
    ids = [window.window_id for window in windows]
    first, second = tuple(ids[:4]), tuple(ids[4:])

    import time
    start = time.perf_counter()
    alloc_a = engine.allocate(offsets, first, second, 3)
    alloc_b = engine.allocate(offsets, second, first, 3)
    elapsed = time.perf_counter() - start

    # Each complete window is trained in one allocation and held out in the
    # other, with the identical versioned offsets.
    assert {r.window_id for r in alloc_a.training.window_losses} == set(first)
    assert {r.window_id for r in alloc_b.holdout.survival} == set(first)
    assert {r.window_id for r in alloc_b.training.window_losses} == set(second)
    assert {r.window_id for r in alloc_a.holdout.survival} == set(second)

    for window in windows:
        _, buckets = reference_law(window, offsets, stop_shift=3)
        reference_survival = buckets.get("censor", 0.0)
        for alloc in (alloc_a, alloc_b):
            match = [
                row for row in alloc.holdout.survival
                if row.window_id == window.window_id
            ]
            if match:
                assert abs(match[0].survival - reference_survival) <= (
                    contract_tolerance(reference_survival)
                )
    assert elapsed < 5.0
    print(f"two allocations / 8 categories OK in {elapsed * 1000:.1f} ms")


if __name__ == "__main__":
    test_deterministic_endpoints_and_ordering()
    test_hand_computed_single_category()
    test_reference_gradient_contract()
    test_finite_difference_random_windows()
    test_censoring_holdout_and_allocation()
    test_structural_zero_missing_and_empty_batch()
    test_extreme_offsets_stability()
    test_allocation_identity()
    test_validation_rules()
    test_representative_batch_and_timing()
    test_two_whole_window_allocations_and_timing()
    print("ALL CHECKS PASS")
