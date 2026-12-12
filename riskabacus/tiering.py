"""Calibrate shared risk-tier weights from inclusive claim-band receipts.

Each settlement window belongs to exactly one unreported risk tier.  Within a
tier the registered accidents pay independently, so the tier fixes an exact
sparse law over total claims.  A receipt reports only an inclusive band of that
total -- the accident-count law is deliberately ignored, because two tiers can
have the same count law and different claim amounts.

The tier weights are shared by the whole batch and are fitted by maximum
likelihood over the complete training windows.  All probabilities, evidences
and weights are exact :class:`~fractions.Fraction` values.  Decimal arithmetic
is used only for the EM fixed point (which has no rational closed form), for
logarithms, and for comparison limits; the published weights are quantized
onto a 10^-15 simplex grid before their likelihood is rechecked exactly.
"""

from dataclasses import dataclass
from decimal import Decimal, InvalidOperation, ROUND_HALF_EVEN, localcontext
from fractions import Fraction
from itertools import product

from .probability import exact

__all__ = [
    "Accident",
    "Tier",
    "Window",
    "TrainingReading",
    "AllocationGroup",
    "HoldoutReading",
    "IncompleteWindow",
    "GateReading",
    "BatchGate",
    "Fit",
    "Calibration",
    "Check",
    "Comparison",
    "CalibrationError",
    "UncalibratableBatch",
    "NoTrainingWindows",
    "GateFailure",
    "claim_law",
    "count_law",
    "enumerate_claim_law",
    "band_mass",
    "tail_mass",
    "posterior",
    "tail_probability",
    "log_likelihood",
    "fit_weights",
    "calibrate",
    "compare_reports",
    "independent_audit",
    "tolerance",
]

_PRECISION = 80
_QUANTUM = 10 ** 15
_ZERO = Fraction()
_ONE = Fraction(1)


@dataclass(frozen=True)
class Accident:
    """One independent claim inside a risk tier."""

    amount: int
    probability: object

    def __post_init__(self):
        if isinstance(self.amount, bool) or not isinstance(self.amount, int):
            raise TypeError("claim amount must be an integer")
        if self.amount < 0:
            raise ValueError("claim amount must be nonnegative")
        object.__setattr__(self, "probability", exact(self.probability))


@dataclass(frozen=True)
class Tier:
    """A latent risk tier with independently paying registered accidents."""

    name: str
    accidents: tuple

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("tier name must be nonempty")
        rows = tuple(self.accidents)
        if any(not isinstance(row, Accident) for row in rows):
            raise TypeError("tier accidents must be Accident values")
        object.__setattr__(self, "accidents", rows)


@dataclass(frozen=True)
class Window:
    """A settlement window and its observed receipt.

    ``low`` and ``high`` are the inclusive endpoints of the reported claim band
    in the common integer unit.  ``threshold`` is only used by holdout windows:
    the claim amount named in the work order.
    """

    name: str
    low: int | None = None
    high: int | None = None
    threshold: int | None = None

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("window name must be nonempty")


@dataclass(frozen=True)
class TrainingReading:
    name: str
    low: int
    high: int
    old_posterior: tuple
    new_posterior: tuple
    old_evidence: Fraction
    new_evidence: Fraction


@dataclass(frozen=True)
class HoldoutReading:
    """A holdout window; it never contributes to the fitted likelihood.

    ``probability`` is the unconditional mixture tail under the new weights --
    the work-order quantity.  ``conditional_probability`` additionally updates
    the tier mixture by this window's own band receipt and is ``None`` only when
    that receipt is impossible.  ``zero_tail`` marks a genuine exact zero.
    """

    name: str
    low: int
    high: int
    threshold: int
    old_posterior: tuple
    new_posterior: tuple
    old_band_evidence: Fraction
    new_band_evidence: Fraction
    old_probability: Fraction
    probability: Fraction
    conditional_probability: Fraction | None
    defined: bool

    @property
    def zero_tail(self):
        return self.defined and not self.probability


@dataclass(frozen=True)
class IncompleteWindow:
    name: str
    side: str
    reason: str


@dataclass(frozen=True)
class GateReading:
    name: str
    windows: tuple
    floor: Decimal
    before: Decimal
    after: Decimal
    met: bool


@dataclass(frozen=True)
class BatchGate:
    """A representative small batch with a pre-published log-likelihood floor."""

    name: str
    windows: tuple
    floor: object

    def __post_init__(self):
        if not isinstance(self.name, str) or not self.name:
            raise ValueError("batch name must be nonempty")
        members = tuple(
            row.name if isinstance(row, Window) else row for row in self.windows
        )
        if any(not isinstance(name, str) or not name for name in members):
            raise TypeError("batch gates name windows")
        object.__setattr__(self, "windows", members)
        if not self.windows:
            raise ValueError("a batch gate needs at least one training window")
        if isinstance(self.floor, float):
            raise TypeError("gate floors must be exact, not binary floating point")
        try:
            floor = _decimal(self.floor)
        except (InvalidOperation, TypeError, ValueError) as error:
            raise TypeError("gate floor must be a rational or decimal") from error
        if not floor.is_finite():
            raise ValueError("gate floor must be finite")
        object.__setattr__(self, "floor", floor)


@dataclass(frozen=True)
class AllocationGroup:
    name: str
    windows: tuple
    old_evidence: Fraction
    new_evidence: Fraction


@dataclass(frozen=True)
class Fit:
    """One maximum-likelihood weight version and its training evidence.

    ``allocation`` is the grouping actually requested; ``groups`` records the
    exact evidence of each group so callers can verify that the product over
    groups equals ``likelihood_after`` regardless of how the batch was split.
    """

    tier_names: tuple
    initial_weights: tuple
    weights: tuple
    allocation: tuple
    groups: tuple
    likelihood_before: Fraction
    likelihood_after: Fraction
    log_likelihood_before: Decimal
    log_likelihood_after: Decimal
    iterations: int


@dataclass(frozen=True)
class Calibration:
    """A fitted weight version plus every training and holdout reading.

    ``weights`` is the published simplex point.  ``training`` carries each
    complete training window's tier probabilities under the old and new
    versions.  ``holdout`` carries the new-version tail probabilities, with
    ``zero_tail`` listing windows whose tail is exactly zero -- distinct from
    arbitrarily small positive tails, which keep full precision.
    """

    tier_names: tuple
    initial_weights: tuple
    weights: tuple
    allocation: tuple
    groups: tuple
    training: tuple
    holdout: tuple
    zero_tail: tuple
    incomplete: tuple
    gates: tuple
    likelihood_before: Fraction
    likelihood_after: Fraction
    log_likelihood_before: Decimal
    log_likelihood_after: Decimal
    iterations: int

    @property
    def nondecreasing(self):
        limit = tolerance(self.log_likelihood_before)
        return self.log_likelihood_after >= self.log_likelihood_before - limit


class CalibrationError(ValueError):
    """A batch cannot be calibrated under the declared tier laws."""


class UncalibratableBatch(CalibrationError):
    """One or more complete windows cannot occur under any tier.

    Both settlement sides are checked: an impossible training receipt cannot be
    fitted, and an impossible holdout receipt means the declared tier laws
    contradict the batch.  ``windows`` lists every offending window identity in
    canonical name order and ``details`` pairs each name with its side.
    """

    def __init__(self, details):
        self.details = tuple(sorted(details, key=lambda row: (row[0], row[1])))
        self.windows = tuple(row[0] for row in self.details)
        rendered = ", ".join(f"{name} ({side})" for name, side in self.details)
        super().__init__(
            "complete windows impossible under every tier: " + rendered
        )


class NoTrainingWindows(CalibrationError):
    """No complete training window remains, so no new weight version exists.

    ``incomplete`` keeps the side and reason for every supplied window, so the
    missing receipts are still on the record even though nothing was fitted.
    """

    def __init__(self, incomplete=()):
        self.incomplete = tuple(incomplete)
        self.windows = tuple(row.name for row in self.incomplete)
        rendered = ", ".join(f"{row.name} ({row.side})" for row in self.incomplete)
        detail = f": {rendered}" if rendered else ""
        super().__init__("no complete training window remains" + detail)


class GateFailure(CalibrationError):
    def __init__(self, names):
        self.batches = tuple(names)
        super().__init__(
            "pre-published batch likelihood floors not met: "
            + ", ".join(self.batches)
        )


@dataclass(frozen=True)
class Check:
    field: str
    reference: object
    observed: object
    error: Decimal
    limit: Decimal
    ok: bool


@dataclass(frozen=True)
class Comparison:
    checks: tuple

    @property
    def ok(self):
        return all(row.ok for row in self.checks)

    @property
    def worst(self):
        return max((row.error for row in self.checks), default=Decimal(0))

    @property
    def failures(self):
        return tuple(row for row in self.checks if not row.ok)


def _require_int(value, label):
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{label} must be an integer")
    if value < 0:
        raise ValueError(f"{label} must be nonnegative")
    return value


def _decimal(value):
    """Convert an exact rational or a decimal string to ``Decimal``.

    Binary floats are rejected on purpose: they would inject rounding before
    the exact arithmetic has a chance to run.
    """
    if isinstance(value, Decimal):
        return value
    if isinstance(value, Fraction):
        return Decimal(value.numerator) / Decimal(value.denominator)
    if isinstance(value, bool) or isinstance(value, float):
        raise TypeError("expected an exact rational value")
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        return Decimal(value)
    raise TypeError("expected an exact rational value")


def claim_law(tier):
    """Return the exact sparse law of total claims for ``tier``.

    The result is a tuple of ``(amount, mass)`` pairs sorted by amount.  Equal
    amounts are merged, so zero-amount accidents and duplicate claim values do
    not change the law.
    """
    if not isinstance(tier, Tier):
        raise TypeError("claim_law expects a Tier")
    law = {0: _ONE}
    for accident in tier.accidents:
        updated = {}
        for amount, mass in law.items():
            updated[amount] = updated.get(amount, _ZERO) + mass * (
                1 - accident.probability
            )
            raised = amount + accident.amount
            updated[raised] = updated.get(raised, _ZERO) + (
                mass * accident.probability
            )
        law = {amount: mass for amount, mass in updated.items() if mass}
    return tuple(sorted(law.items()))


def enumerate_claim_law(tier):
    """Independent dense enumeration used to audit :func:`claim_law`."""
    if not isinstance(tier, Tier):
        raise TypeError("enumerate_claim_law expects a Tier")
    if len(tier.accidents) > 18:
        raise ValueError("reference enumerator is limited to 18 accidents")
    totals = {}
    for flags in product((0, 1), repeat=len(tier.accidents)):
        amount = 0
        mass = _ONE
        for accident, flag in zip(tier.accidents, flags):
            amount += accident.amount * flag
            mass *= accident.probability if flag else 1 - accident.probability
        if mass:
            totals[amount] = totals.get(amount, _ZERO) + mass
    return tuple(sorted(totals.items()))


def count_law(tier):
    """Exact law of the accident count only -- reported, never fitted.

    Two tiers can share this law while paying different claim amounts, which is
    exactly why the receipts are banded by claim value and not by accident count.
    """
    if not isinstance(tier, Tier):
        raise TypeError("count_law expects a Tier")
    law = [_ONE]
    for accident in tier.accidents:
        widened = [Fraction()] * (len(law) + 1)
        for count, mass in enumerate(law):
            widened[count] += mass * (1 - accident.probability)
            widened[count + 1] += mass * accident.probability
        law = widened
    return tuple(law)


def band_mass(law, low, high):
    """Inclusive mass in ``[low, high]`` for a sparse ``(amount, mass)`` law."""
    low = _require_int(low, "band lower endpoint")
    high = _require_int(high, "band upper endpoint")
    if low > high:
        raise ValueError("band lower endpoint exceeds upper endpoint")
    return sum((mass for amount, mass in law if low <= amount <= high), _ZERO)


def tail_mass(law, threshold):
    """Inclusive mass at or above ``threshold`` for a sparse law."""
    threshold = _require_int(threshold, "claim threshold")
    return sum((mass for amount, mass in law if amount >= threshold), _ZERO)


def _band_tail(law, low, high, threshold):
    return sum(
        (
            mass
            for amount, mass in law
            if low <= amount <= high and amount >= threshold
        ),
        _ZERO,
    )


def _laws(tiers):
    rows = tuple(tiers)
    if any(not isinstance(tier, Tier) for tier in rows):
        raise TypeError("tiers must be Tier values")
    names = tuple(tier.name for tier in rows)
    if len(set(names)) != len(names):
        raise ValueError("duplicate tier identity")
    if not names:
        raise ValueError("at least one tier is required")
    return tuple(claim_law(tier) for tier in rows)


def _weights(initial, count):
    if initial is None:
        return (Fraction(1, count),) * count
    rows = tuple(exact(value) for value in initial)
    if len(rows) != count:
        raise ValueError("one initial weight is required per tier")
    if any(value <= 0 for value in rows):
        raise ValueError("initial weights must be positive")
    if sum(rows) != 1:
        raise ValueError("initial weights must sum to one")
    return rows


def _posterior_from_rows(weights, row):
    total = sum((w * q for w, q in zip(weights, row)), _ZERO)
    if not total:
        raise ValueError("receipt impossible under every tier")
    return tuple(w * q / total for w, q in zip(weights, row))


def posterior(tiers, weights, low, high):
    """Tier posterior probabilities conditional on an inclusive band receipt."""
    laws = _laws(tiers)
    weights = tuple(exact(value) for value in weights)
    if len(weights) != len(laws):
        raise ValueError("one weight is required per tier")
    if sum(weights) != 1 or any(value < 0 for value in weights):
        raise ValueError("weights must be nonnegative and sum to one")
    row = tuple(band_mass(law, low, high) for law in laws)
    return _posterior_from_rows(weights, row)


def tail_probability(tiers, weights, threshold, *, low=None, high=None):
    """Probability that claims reach ``threshold`` under ``weights``.

    With no band the answer is the plain mixture tail.  With a band it is the
    same tail restricted to windows whose receipt falls inside the inclusive
    band, still under the supplied (un-updated) tier weights.  An impossible
    band raises rather than silently returning zero; a genuine zero tail is
    returned as ``Fraction(0)``.
    """
    laws = _laws(tiers)
    weights = tuple(exact(value) for value in weights)
    if len(weights) != len(laws):
        raise ValueError("one weight is required per tier")
    if sum(weights) != 1 or any(value < 0 for value in weights):
        raise ValueError("weights must be nonnegative and sum to one")
    threshold = _require_int(threshold, "claim threshold")
    if low is None and high is None:
        return sum((w * tail_mass(law, threshold) for w, law in zip(weights, laws)), _ZERO)
    if low is None or high is None:
        raise ValueError("a band needs both endpoints")
    row = tuple(band_mass(law, low, high) for law in laws)
    if not any(row):
        raise ValueError("band receipt is impossible under every tier")
    return sum(
        (w * _band_tail(law, low, high, threshold) for w, law in zip(weights, laws)),
        _ZERO,
    )


def _logs(rows, weights):
    with localcontext() as context:
        context.prec = _PRECISION
        total = Decimal(0)
        for evidence in rows:
            value = sum((w * q for w, q in zip(weights, evidence)), _ZERO)
            total += _decimal(value).ln()
        return total


def log_likelihood(tiers, windows, weights):
    """Exact-training total log-likelihood of the supplied band receipts."""
    laws = _laws(tiers)
    rows = tuple(
        tuple(band_mass(law, window.low, window.high) for law in laws)
        for window in windows
    )
    return _logs(rows, tuple(exact(value) for value in weights))


def _likelihood(rows, weights):
    product_ = _ONE
    for evidence in rows:
        product_ *= sum((w * q for w, q in zip(weights, evidence)), _ZERO)
    return product_


def _fit_decimal(rows, initial):
    """EM for a shared-weight mixture of tier band probabilities."""
    with localcontext() as context:
        context.prec = _PRECISION
        weights = [_decimal(value) for value in initial]
        decimals = [[_decimal(value) for value in row] for row in rows]
        iterations = 0
        for iterations in range(1, 20001):
            credit = [Decimal(0)] * len(weights)
            for row in decimals:
                scale = sum((w * q for w, q in zip(weights, row)), Decimal(0))
                for index in range(len(weights)):
                    credit[index] += weights[index] * row[index] / scale
            updated = [value / Decimal(len(decimals)) for value in credit]
            total = sum(updated, Decimal(0))
            updated = [value / total for value in updated]
            change = max(abs(a - b) for a, b in zip(updated, weights))
            weights = updated
            if change <= Decimal("1e-45"):
                break
        return weights, iterations


def _exact_step(rows, weights):
    """One exact EM step; it cannot reduce the training likelihood."""
    credit = [_ZERO] * len(weights)
    for evidence in rows:
        scale = sum((w * q for w, q in zip(weights, evidence)), _ZERO)
        if not scale:
            raise CalibrationError("training receipt has zero mixture mass")
        for index in range(len(weights)):
            credit[index] += weights[index] * evidence[index] / scale
    updated = tuple(value / len(rows) for value in credit)
    total = sum(updated)
    return tuple(value / total for value in updated)


def _quantize(values):
    """Round nonnegative decimals onto a common simplex grid, preserving the sum.

    Each value is rounded to the nearest 10^-15; the small residue is applied to
    the largest entries, so the result stays nonnegative and sums to exactly one.
    """
    scaled = [
        int((value * _QUANTUM).to_integral_value(rounding=ROUND_HALF_EVEN))
        for value in values
    ]
    if any(value < 0 for value in scaled):
        raise CalibrationError("weight quantization left the simplex")
    residue = _QUANTUM - sum(scaled)
    order = sorted(range(len(scaled)), key=lambda index: scaled[index], reverse=True)
    if residue:
        position = 0
        step = 1 if residue > 0 else -1
        for _ in range(abs(residue)):
            # Downward rounding always has enough positive mass to absorb the
            # residue, so this loop cannot push an entry below zero.
            while step < 0 and scaled[order[position % len(order)]] == 0:
                position += 1
            index = order[position % len(order)]
            scaled[index] += step
            position += 1
    if any(value < 0 for value in scaled):
        raise CalibrationError("weight quantization left the simplex")
    return tuple(Fraction(value, _QUANTUM) for value in scaled)


def _window_problem(window, side):
    """Return a missing-field reason, or raise on malformed endpoint values.

    A window with an endpoint left unpublished is *incomplete* and is listed
    aside rather than fitted.  A published but malformed endpoint (wrong type,
    negative amount, reversed band) is invalid input and is rejected outright.
    """
    if not isinstance(window, Window):
        raise TypeError("windows must be Window values")
    missing = [
        label
        for label, value in (("lower", window.low), ("upper", window.high))
        if value is None
    ]
    if missing:
        return f"{side} receipt is missing its " + " and ".join(missing) + " endpoint"
    _require_int(window.low, "band lower endpoint")
    _require_int(window.high, "band upper endpoint")
    if window.low > window.high:
        raise ValueError(f"{window.name}: band lower endpoint exceeds upper endpoint")
    if side == "holdout":
        if window.threshold is None:
            return "holdout threshold is missing"
        _require_int(window.threshold, "claim threshold")
    return None


def _collect(training, holdout):
    seen = set()
    incomplete = []
    train_ready = []
    hold_ready = []
    for side, windows, ready in (
        ("train", tuple(training), train_ready),
        ("holdout", tuple(holdout), hold_ready),
    ):
        for window in windows:
            if not isinstance(window, Window):
                raise TypeError("windows must be Window values")
            if window.name in seen:
                raise ValueError("duplicate window identity")
            seen.add(window.name)
            problem = _window_problem(window, side)
            if problem is not None:
                incomplete.append(IncompleteWindow(window.name, side, problem))
            else:
                ready.append(window)
    return tuple(train_ready), tuple(hold_ready), tuple(incomplete)


def _window_name(row):
    if isinstance(row, Window):
        return row.name
    if not isinstance(row, str) or not row:
        raise TypeError("allocation entries must be window names or Window values")
    return row


def _allocate(windows, allocation):
    """Validate a whole-window allocation and return windows in that order.

    An allocation is a sequence of groups; every group is a sequence of whole
    windows.  The groups must partition the same complete training set exactly
    once.  ``None`` means one group in canonical name order.
    """
    by_name = {window.name: window for window in windows}
    if allocation is None:
        order = tuple(sorted(by_name))
        return order, (order,)
    groups = []
    used = []
    for group in allocation:
        if isinstance(group, (str, Window)):
            raise TypeError("an allocation group must be a sequence of windows")
        members = tuple(_window_name(row) for row in group)
        if not members:
            raise ValueError("an allocation group must not be empty")
        groups.append(members)
        used.extend(members)
    if len(used) != len(set(used)):
        raise ValueError("allocation assigns a window more than once")
    if set(used) != set(by_name):
        raise ValueError("allocation must cover the complete training batch")
    try:
        rows = tuple(by_name[name] for name in used)
    except KeyError as error:
        raise ValueError(f"allocation names an unknown window: {error.args[0]}") from None
    return used, tuple(groups)


def fit_weights(tiers, windows, *, initial_weights=None, allocation=None):
    """Fit shared tier weights to complete training windows.

    ``allocation`` only chooses how whole windows are grouped and ordered.  Each
    whole window contributes its own band evidence, so the exact likelihood is
    invariant to the split; the decimal EM accumulator follows the requested
    order and its drift is many orders below the comparison limit.  The fitted
    point is accepted only if the exact training log-likelihood did not fall
    outside the declared tolerance.
    """
    tiers = tuple(tiers)
    laws = _laws(tiers)
    names = tuple(tier.name for tier in tiers)
    initial = _weights(initial_weights, len(tiers))
    windows = tuple(windows)
    if any(not isinstance(window, Window) for window in windows):
        raise TypeError("windows must be Window values")
    for window in windows:
        problem = _window_problem(window, "train")
        if problem is not None:
            raise ValueError(f"training window {window.name}: {problem}")
    if not windows:
        raise NoTrainingWindows("no complete training window remains")
    if len({window.name for window in windows}) != len(windows):
        raise ValueError("duplicate training window identity")
    order, groups = _allocate(windows, allocation)
    by_name = {window.name: window for window in windows}
    rows_by_name = {
        name: tuple(band_mass(law, by_name[name].low, by_name[name].high) for law in laws)
        for name in order
    }
    impossible = tuple(name for name in order if not any(rows_by_name[name]))
    if impossible:
        raise UncalibratableBatch(tuple((name, "train") for name in impossible))

    # Walk the batch in the requested whole-window order.  Exact arithmetic makes
    # the likelihood invariant to the split; only the decimal EM accumulation
    # sees the order, and its drift stays far inside the comparison limit.
    rows = tuple(rows_by_name[name] for name in order)
    before_product = _likelihood(rows, initial)
    before_log = _logs(rows, initial)
    limit = tolerance(before_log)
    fitted, iterations = _fit_decimal(rows, initial)
    weights = _quantize(fitted)
    after_product = _likelihood(rows, weights)
    after_log = _logs(rows, weights)
    if after_log < before_log - limit:
        # The only plausible cause is grid rounding after a converged EM run.
        # One exact EM step is monotone from the grid point, so retry there.
        refined = _exact_step(rows, weights)
        refined_product = _likelihood(rows, refined)
        refined_log = _logs(rows, refined)
        if refined_log >= before_log - limit and refined_log > after_log:
            weights, after_product, after_log = refined, refined_product, refined_log
        else:  # pragma: no cover - EM monotonicity makes this unreachable
            raise CalibrationError(
                "training log-likelihood fell outside the allowed tolerance"
            )
    if sum(weights) != 1 or any(value < 0 for value in weights):
        raise CalibrationError("fitted weights are not a simplex point")
    group_details = tuple(
        AllocationGroup(
            " + ".join(group),
            group,
            _likelihood_rows(rows_by_name, group, initial),
            _likelihood_rows(rows_by_name, group, weights),
        )
        for group in groups
    )
    return Fit(
        names,
        initial,
        weights,
        groups,
        group_details,
        before_product,
        after_product,
        before_log,
        after_log,
        iterations,
    )


def _likelihood_rows(rows_by_name, names, weights):
    product_ = _ONE
    for name in names:
        product_ *= sum(
            (w * q for w, q in zip(weights, rows_by_name[name])), _ZERO
        )
    return product_


def _gate_members(gate, training_names):
    members = tuple(_window_name(row) for row in gate.windows)
    for name in members:
        if name not in training_names:
            raise ValueError(f"gate {gate.name} names an unknown training window")
    if len(set(members)) != len(members):
        raise ValueError(f"gate {gate.name} repeats a training window")
    return members


def calibrate(
    tiers,
    training,
    holdout=(),
    *,
    initial_weights=None,
    gates=(),
    allocation=None,
    require_movement=False,
):
    """Fit shared tier weights, then report training and holdout readings.

    Failures are explicit:

    * no complete training window -> :class:`NoTrainingWindows`;
    * any complete window (training or holdout) impossible under every tier ->
      :class:`UncalibratableBatch`, naming every such window and its side;
    * a pre-published small-batch floor not met -> :class:`GateFailure`.

    Incomplete windows are never fitted and are returned in
    ``calibration.incomplete``.  Holdout windows never enter the likelihood.
    With ``require_movement``, a request that cannot improve the training
    log-likelihood within tolerance is rejected instead of publishing the
    initial weights unchanged.
    """
    tiers = tuple(tiers)
    laws = _laws(tiers)
    names = tuple(tier.name for tier in tiers)
    train_ready, hold_ready, incomplete = _collect(training, holdout)
    if not train_ready:
        raise NoTrainingWindows(incomplete)

    # A complete receipt that no tier can produce makes the whole batch
    # uncalibratable -- on either side, and before any weight version exists.
    train_rows = {
        window.name: tuple(band_mass(law, window.low, window.high) for law in laws)
        for window in train_ready
    }
    hold_rows = {
        window.name: tuple(band_mass(law, window.low, window.high) for law in laws)
        for window in hold_ready
    }
    impossible = tuple(
        [(name, "train") for name in sorted(train_rows) if not any(train_rows[name])]
        + [
            (name, "holdout")
            for name in sorted(hold_rows)
            if not any(hold_rows[name])
        ]
    )
    if impossible:
        raise UncalibratableBatch(impossible)

    initial = _weights(initial_weights, len(tiers))
    by_name = {window.name: window for window in train_ready}
    rows_by_name = train_rows

    # Batch floors are published with the work order, so they are checked
    # against the initial readout before any fitting happens.
    gates = tuple(gates)
    if any(not isinstance(gate, BatchGate) for gate in gates):
        raise TypeError("gates must be BatchGate values")
    if len({gate.name for gate in gates}) != len(gates):
        raise ValueError("duplicate batch gate identity")
    training_names = set(by_name)
    gate_members = []
    gate_before = []
    for gate in gates:
        members = _gate_members(gate, training_names)
        before = _logs(tuple(rows_by_name[name] for name in members), initial)
        gate_members.append(members)
        gate_before.append(before)
    # The work order publishes these floors before calibration and requires at
    # least one of them to sit above the initial readout, so the gate cannot be
    # satisfied without actually fitting.
    if gates and not any(
        row.floor > before for row, before in zip(gates, gate_before)
    ):
        raise ValueError("at least one gate floor must exceed its initial reading")

    fit = fit_weights(
        tiers,
        train_ready,
        initial_weights=initial,
        allocation=allocation,
    )
    initial, weights = fit.initial_weights, fit.weights
    gate_readings = []
    for gate, members, before in zip(gates, gate_members, gate_before):
        after = _logs(tuple(rows_by_name[name] for name in members), weights)
        gate_readings.append(
            GateReading(gate.name, members, gate.floor, before, after, after >= gate.floor)
        )
    unmet = tuple(row.name for row in gate_readings if not row.met)
    if unmet:
        raise GateFailure(unmet)
    if require_movement and weights == initial:
        raise CalibrationError(
            "calibration did not move the weights; no new version published"
        )

    training_details = []
    for name in sorted(by_name):
        window = by_name[name]
        row = rows_by_name[name]
        old_total = sum((w * q for w, q in zip(initial, row)), _ZERO)
        new_total = sum((w * q for w, q in zip(weights, row)), _ZERO)
        training_details.append(
            TrainingReading(
                name,
                window.low,
                window.high,
                tuple(w * q / old_total for w, q in zip(initial, row)),
                tuple(w * q / new_total for w, q in zip(weights, row)),
                old_total,
                new_total,
            )
        )

    holdout_details = []
    zero_tail = []
    for window in sorted(hold_ready, key=lambda item: item.name):
        row = hold_rows[window.name]
        old_total = sum((w * q for w, q in zip(initial, row)), _ZERO)
        new_total = sum((w * q for w, q in zip(weights, row)), _ZERO)
        defined = bool(new_total)
        old_numerator = sum(
            (w * tail_mass(law, window.threshold) for w, law in zip(initial, laws)),
            _ZERO,
        )
        new_numerator = sum(
            (w * tail_mass(law, window.threshold) for w, law in zip(weights, laws)),
            _ZERO,
        )
        conditional = None
        if defined:
            conditional_numerator = sum(
                (
                    w * _band_tail(law, window.low, window.high, window.threshold)
                    for w, law in zip(weights, laws)
                ),
                _ZERO,
            )
            conditional = conditional_numerator / new_total
        detail = HoldoutReading(
            window.name,
            window.low,
            window.high,
            window.threshold,
            tuple(
                (w * q / old_total if old_total else _ZERO)
                for w, q in zip(initial, row)
            ),
            tuple(
                (w * q / new_total if new_total else _ZERO)
                for w, q in zip(weights, row)
            ),
            old_total,
            new_total,
            old_numerator,
            new_numerator,
            conditional,
            defined,
        )
        holdout_details.append(detail)
        if not new_numerator:
            zero_tail.append(detail)

    return Calibration(
        names,
        initial,
        weights,
        fit.allocation,
        fit.groups,
        tuple(training_details),
        tuple(holdout_details),
        tuple(zero_tail),
        incomplete,
        tuple(gate_readings),
        fit.likelihood_before,
        fit.likelihood_after,
        fit.log_likelihood_before,
        fit.log_likelihood_after,
        fit.iterations,
    )


def tolerance(reference):
    """Declared comparison limit: max(1e-9, |reference| * 1e-9)."""
    with localcontext() as context:
        context.prec = _PRECISION
        magnitude = abs(_decimal(reference))
        return max(Decimal("1e-9"), magnitude * Decimal("1e-9"))


def _check(field, reference, observed):
    with localcontext() as context:
        context.prec = _PRECISION
        left = _decimal(reference)
        right = _decimal(observed)
        error = abs(left - right)
        limit = tolerance(left)
    return Check(field, reference, observed, error, limit, error <= limit)


def _training_index(report):
    return {row.name: row for row in report.training}


def _holdout_index(report):
    return {row.name: row for row in report.holdout}


def _indexed_tuple(reference, candidate, field, labels):
    for index, label in enumerate(labels):
        yield _check(
            f"{field}[{label}]",
            reference[index],
            candidate[index] if index < len(candidate) else Fraction(-1),
        )


def compare_reports(reference, candidate):
    """Compare two whole-window allocations, taking ``reference`` as truth.

    Every finite result is checked: weights, both posterior versions, per-window
    training evidence, total likelihoods, log-likelihoods, and holdout band and
    tail probabilities.
    """
    checks = []
    same_names = reference.tier_names == candidate.tier_names
    checks.append(
        Check(
            "tier names",
            reference.tier_names,
            candidate.tier_names,
            Decimal(0) if same_names else Decimal(1),
            Decimal(0),
            same_names,
        )
    )
    labels = reference.tier_names
    checks.extend(_indexed_tuple(reference.weights, candidate.weights, "weight", labels))
    left, right = _training_index(reference), _training_index(candidate)
    for name in sorted(set(left) | set(right)):
        if name not in left or name not in right:
            checks.append(_check(f"training[{name}] presence", Fraction(1), Fraction(0)))
            continue
        a, b = left[name], right[name]
        checks.extend(
            _indexed_tuple(a.old_posterior, b.old_posterior, f"training[{name}].old_posterior", labels)
        )
        checks.extend(
            _indexed_tuple(a.new_posterior, b.new_posterior, f"training[{name}].new_posterior", labels)
        )
        checks.append(_check(f"training[{name}].old_evidence", a.old_evidence, b.old_evidence))
        checks.append(_check(f"training[{name}].new_evidence", a.new_evidence, b.new_evidence))
    lh, rh = _holdout_index(reference), _holdout_index(candidate)
    for name in sorted(set(lh) | set(rh)):
        if name not in lh or name not in rh:
            checks.append(_check(f"holdout[{name}] presence", Fraction(1), Fraction(0)))
            continue
        a, b = lh[name], rh[name]
        checks.extend(
            _indexed_tuple(a.old_posterior, b.old_posterior, f"holdout[{name}].old_posterior", labels)
        )
        checks.extend(
            _indexed_tuple(a.new_posterior, b.new_posterior, f"holdout[{name}].new_posterior", labels)
        )
        checks.append(_check(f"holdout[{name}].old_band_evidence", a.old_band_evidence, b.old_band_evidence))
        checks.append(_check(f"holdout[{name}].new_band_evidence", a.new_band_evidence, b.new_band_evidence))
        checks.append(_check(f"holdout[{name}].old_probability", a.old_probability, b.old_probability))
        checks.append(_check(f"holdout[{name}].probability", a.probability, b.probability))
        if a.conditional_probability is None or b.conditional_probability is None:
            checks.append(
                _check(
                    f"holdout[{name}].conditional-defined",
                    Fraction(int(a.conditional_probability is not None)),
                    Fraction(int(b.conditional_probability is not None)),
                )
            )
        else:
            checks.append(
                _check(
                    f"holdout[{name}].conditional_probability",
                    a.conditional_probability,
                    b.conditional_probability,
                )
            )
    checks.append(
        _check("likelihood_before", reference.likelihood_before, candidate.likelihood_before)
    )
    checks.append(
        _check("likelihood_after", reference.likelihood_after, candidate.likelihood_after)
    )
    checks.append(
        _check("log_likelihood_before", reference.log_likelihood_before, candidate.log_likelihood_before)
    )
    checks.append(
        _check("log_likelihood_after", reference.log_likelihood_after, candidate.log_likelihood_after)
    )
    left_gates = {row.name: row for row in reference.gates}
    right_gates = {row.name: row for row in candidate.gates}
    for name in sorted(set(left_gates) | set(right_gates)):
        if name not in left_gates or name not in right_gates:
            checks.append(_check(f"gate[{name}] presence", Fraction(1), Fraction(0)))
            continue
        a, b = left_gates[name], right_gates[name]
        checks.append(_check(f"gate[{name}].before", a.before, b.before))
        checks.append(_check(f"gate[{name}].after", a.after, b.after))
        checks.append(_check(f"gate[{name}].met", Fraction(int(a.met)), Fraction(int(b.met))))
    left_incomplete = tuple(sorted(row.name for row in reference.incomplete))
    right_incomplete = tuple(sorted(row.name for row in candidate.incomplete))
    same_incomplete = left_incomplete == right_incomplete
    checks.append(
        Check(
            "incomplete windows",
            left_incomplete,
            right_incomplete,
            Decimal(0) if same_incomplete else Decimal(1),
            Decimal(0),
            same_incomplete,
        )
    )
    left_zero = tuple(sorted(row.name for row in reference.zero_tail))
    right_zero = tuple(sorted(row.name for row in candidate.zero_tail))
    same_zero = left_zero == right_zero
    checks.append(
        Check(
            "true-zero tails",
            left_zero,
            right_zero,
            Decimal(0) if same_zero else Decimal(1),
            Decimal(0),
            same_zero,
        )
    )
    return Comparison(tuple(checks))


def independent_audit(report, tiers, training, holdout=()):
    """Recheck every reading from the reported versions' actual weights.

    The tier laws are rebuilt by dense enumeration rather than the sparse
    convolution used during fitting.  Old readings use ``report.initial_weights``
    and new readings use ``report.weights``.
    """
    tiers = tuple(tiers)
    names = tuple(tier.name for tier in tiers)
    if names != report.tier_names:
        raise ValueError("tiers do not match the calibration report")
    laws = tuple(enumerate_claim_law(tier) for tier in tiers)
    initial, weights = report.initial_weights, report.weights
    windows = {window.name: window for window in tuple(training) + tuple(holdout)}
    checks = []
    checks.append(_check("audit initial weight sum", Fraction(1), sum(initial)))
    checks.append(_check("audit fitted weight sum", Fraction(1), sum(weights)))
    for index, name in enumerate(names):
        if initial[index] < 0 or weights[index] < 0:
            checks.append(_check(f"audit nonnegative weight[{name}]", Fraction(1), Fraction(0)))
    train_rows = []
    for reading in report.training:
        window = windows.get(reading.name)
        if window is None:
            checks.append(_check(f"audit training[{reading.name}] presence", Fraction(1), Fraction(0)))
            continue
        row = tuple(band_mass(law, window.low, window.high) for law in laws)
        train_rows.append(row)
        old_total = sum((w * q for w, q in zip(initial, row)), _ZERO)
        new_total = sum((w * q for w, q in zip(weights, row)), _ZERO)
        for index, name in enumerate(names):
            checks.append(
                _check(
                    f"audit training[{reading.name}].old_posterior[{name}]",
                    reading.old_posterior[index],
                    initial[index] * row[index] / old_total,
                )
            )
            checks.append(
                _check(
                    f"audit training[{reading.name}].new_posterior[{name}]",
                    reading.new_posterior[index],
                    weights[index] * row[index] / new_total,
                )
            )
        checks.append(_check(f"audit training[{reading.name}].old_evidence", reading.old_evidence, old_total))
        checks.append(_check(f"audit training[{reading.name}].new_evidence", reading.new_evidence, new_total))
    checks.append(
        _check("audit log_likelihood_before", report.log_likelihood_before, _logs(tuple(train_rows), initial))
    )
    checks.append(
        _check("audit log_likelihood_after", report.log_likelihood_after, _logs(tuple(train_rows), weights))
    )
    for reading in report.holdout:
        window = windows.get(reading.name)
        if window is None:
            checks.append(_check(f"audit holdout[{reading.name}] presence", Fraction(1), Fraction(0)))
            continue
        row = tuple(band_mass(law, window.low, window.high) for law in laws)
        old_total = sum((w * q for w, q in zip(initial, row)), _ZERO)
        new_total = sum((w * q for w, q in zip(weights, row)), _ZERO)
        checks.append(_check(f"audit holdout[{reading.name}].old_band_evidence", reading.old_band_evidence, old_total))
        checks.append(_check(f"audit holdout[{reading.name}].new_band_evidence", reading.new_band_evidence, new_total))
        for index, name in enumerate(names):
            if old_total:
                checks.append(
                    _check(
                        f"audit holdout[{reading.name}].old_posterior[{name}]",
                        reading.old_posterior[index],
                        initial[index] * row[index] / old_total,
                    )
                )
            if new_total:
                checks.append(
                    _check(
                        f"audit holdout[{reading.name}].new_posterior[{name}]",
                        reading.new_posterior[index],
                        weights[index] * row[index] / new_total,
                    )
                )
        old_numerator = sum(
            (w * tail_mass(law, window.threshold) for w, law in zip(initial, laws)), _ZERO
        )
        new_numerator = sum(
            (w * tail_mass(law, window.threshold) for w, law in zip(weights, laws)), _ZERO
        )
        checks.append(_check(f"audit holdout[{reading.name}].old_probability", reading.old_probability, old_numerator))
        checks.append(_check(f"audit holdout[{reading.name}].probability", reading.probability, new_numerator))
        if reading.conditional_probability is not None and new_total:
            conditional = sum(
                (
                    w * _band_tail(law, window.low, window.high, window.threshold)
                    for w, law in zip(weights, laws)
                ),
                _ZERO,
            ) / new_total
            checks.append(
                _check(
                    f"audit holdout[{reading.name}].conditional_probability",
                    reading.conditional_probability,
                    conditional,
                )
            )
    return Comparison(tuple(checks))
