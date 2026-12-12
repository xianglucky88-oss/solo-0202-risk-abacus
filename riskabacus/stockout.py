"""Spare-parts depletion likelihood, gradients and holdout survival.

A window starts with positive inventory.  Events are registered by shift and
then by their actual within-shift order.  Deterministic withdrawals consume
stock; independent arrival events add a known number of pieces when they
succeed.  An arrival event has a baseline success probability; every arrival
of the same category shares one versioned log-odds offset.  Events that are
certain (baseline 1) or impossible (baseline 0) keep their probability and are
never parameterized.

Stock is depleted the first time a withdrawal would take it to zero or below.
Later replenishment never rewrites that record.  A complete window therefore
carries exactly one observation: the shift of the first crossing, or
censorship when stock is still positive after the last registered event.

Small batches have at most eight random arrival actions per window, so the
joint Bernoulli law is evaluated by direct enumeration (at most 256
configurations).  All probabilities and gradients are computed in log space;
structural zero observations (zero supporting configurations) are reported as
true zeros rather than rounded away.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from math import exp, log, log1p

from .probability import exact

_INF = float("inf")
_SIGMOID_CLIP = 700.0


# --------------------------------------------------------------------------- #
# Input entities
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class Withdrawal:
    """A deterministic consumption action."""

    shift: int
    order: int
    pieces: int

    def __post_init__(self):
        if type(self.shift) is not int or self.shift < 0:
            raise ValueError("shift must be a nonnegative integer")
        if type(self.order) is not int or self.order < 0:
            raise ValueError("order must be a nonnegative integer")
        if type(self.pieces) is not int or self.pieces <= 0:
            raise ValueError("withdrawal pieces must be a positive integer")


@dataclass(frozen=True)
class Arrival:
    """An independent replenishment event that succeeds with some probability."""

    event_id: str
    shift: int
    order: int
    pieces: int
    category: str
    baseline: object

    def __post_init__(self):
        if not isinstance(self.event_id, str) or not self.event_id:
            raise ValueError("arrival event id must be a nonempty string")
        if not isinstance(self.category, str) or not self.category:
            raise ValueError("arrival category must be a nonempty string")
        if type(self.shift) is not int or self.shift < 0:
            raise ValueError("shift must be a nonnegative integer")
        if type(self.order) is not int or self.order < 0:
            raise ValueError("order must be a nonnegative integer")
        if type(self.pieces) is not int or self.pieces <= 0:
            raise ValueError("arrival pieces must be a positive integer")
        object.__setattr__(self, "baseline", exact(self.baseline))


@dataclass(frozen=True)
class Exhausted:
    """Observation: inventory first reached zero or below in ``shift``."""

    shift: int

    def __post_init__(self):
        if type(self.shift) is not int or self.shift < 0:
            raise ValueError("exhaustion shift must be a nonnegative integer")


@dataclass(frozen=True)
class Censored:
    """Observation: inventory was still positive at the end of the window."""


CENSORED = Censored()


@dataclass(frozen=True)
class Window:
    """A registered spare-parts window.

    ``complete=False`` marks a window whose full input could not be delivered
    (missing pieces).  Such windows are never trained on and are listed
    separately; their observation may be ``None``.
    """

    window_id: str
    initial_stock: int
    events: tuple
    observation: object = None
    complete: bool = True

    def __post_init__(self):
        if not isinstance(self.window_id, str) or not self.window_id:
            raise ValueError("window id must be a nonempty string")
        if type(self.initial_stock) is not int or self.initial_stock <= 0:
            raise ValueError("initial stock must be a positive integer")
        if not isinstance(self.events, tuple):
            object.__setattr__(self, "events", tuple(self.events))
        seen_ids = set()
        seen_keys = set()
        random_arrivals = 0
        for event in self.events:
            if not isinstance(event, (Withdrawal, Arrival)):
                raise TypeError("window events must be Withdrawal or Arrival")
            key = (event.shift, event.order)
            if key in seen_keys:
                raise ValueError(
                    f"duplicate action position shift={event.shift} order={event.order}"
                )
            seen_keys.add(key)
            if isinstance(event, Arrival):
                if event.event_id in seen_ids:
                    raise ValueError(f"duplicate arrival event id {event.event_id!r}")
                seen_ids.add(event.event_id)
                if event.baseline not in (0, 1):
                    random_arrivals += 1
        if random_arrivals > 8:
            raise ValueError("small batches allow at most eight random arrivals per window")
        if self.complete and not isinstance(self.observation, (Exhausted, Censored)):
            raise TypeError("complete windows require an Exhausted/Censored observation")
        if not isinstance(self.complete, bool):
            raise TypeError("complete must be a boolean")


# --------------------------------------------------------------------------- #
# Compiled window: deterministic ordering plus the random arrival index
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class CompiledWindow:
    window: Window
    timeline: tuple
    random: tuple
    categories: tuple
    positions: dict

    @property
    def width(self):
        return len(self.random)


def _baseline_float(baseline):
    return baseline.numerator / baseline.denominator


def compile_window(window):
    """Order the registered actions and isolate the parameterized arrivals."""

    timeline = tuple(
        sorted(window.events, key=lambda event: (event.shift, event.order))
    )
    random, categories, positions = [], [], {}
    for position, event in enumerate(timeline):
        if isinstance(event, Arrival) and event.baseline not in (0, 1):
            bit = len(random)
            random.append((position, event))
            categories.append(event.category)
            positions[position] = bit
    return CompiledWindow(window, timeline, tuple(random), tuple(categories), positions)


# --------------------------------------------------------------------------- #
# Parameterized Bernoulli factors in log space
# --------------------------------------------------------------------------- #


def _logit(p):
    # p is a strict float in (0, 1) here.
    return log(p / (1.0 - p))


def _log_sigmoid(z):
    """Stable log(sigmoid(z)) = -softplus(-z)."""

    if z >= 0.0:
        return -log1p(exp(-z))
    return z - log1p(exp(z))


def _factor_log_odds(arrival, offset):
    p0 = _baseline_float(arrival.baseline)
    z = _logit(p0) + offset
    if z > _SIGMOID_CLIP:
        z = _SIGMOID_CLIP
    elif z < -_SIGMOID_CLIP:
        z = -_SIGMOID_CLIP
    return z


# --------------------------------------------------------------------------- #
# Single configuration simulation
# --------------------------------------------------------------------------- #


def _simulate(compiled, mask, stop_shift=None):
    """Return the outcome for one success/failure configuration.

    The outcome is either ``CENSORED`` or the ``Exhausted`` shift of the first
    crossing.  Actions strictly after ``stop_shift`` are ignored.
    """

    stock = compiled.window.initial_stock
    for position, event in enumerate(compiled.timeline):
        if stop_shift is not None and event.shift > stop_shift:
            break
        if isinstance(event, Arrival):
            if event.baseline == 1:
                stock += event.pieces
            elif event.baseline == 0:
                continue
            elif mask & (1 << compiled.positions[position]):
                stock += event.pieces
        else:
            stock -= event.pieces
            if stock <= 0:
                return Exhausted(event.shift)
    return CENSORED


def _outcome_matches(observed, outcome):
    if isinstance(observed, Censored):
        return isinstance(outcome, Censored)
    return isinstance(outcome, Exhausted) and outcome.shift == observed.shift


# --------------------------------------------------------------------------- #
# Joint law of a window
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class OutcomeLaw:
    probability: float
    log_probability: float
    grad: dict
    counts: dict
    width: int


def _normalized_offsets(offsets, categories):
    if not isinstance(offsets, Mapping):
        raise TypeError("offsets must be a category -> number mapping")
    resolved = {}
    for category in categories:
        if category not in offsets:
            raise KeyError(f"missing log-odds offset for category {category!r}")
        value = float(offsets[category])
        if value != value or value in (_INF, -_INF):
            raise ValueError("offsets must be finite")
        resolved[category] = value
    return resolved


def _configuration_log_weights(compiled, resolved):
    """Log probability of every success/failure configuration."""

    factors = [
        _factor_log_odds(arrival, resolved[arrival.category])
        for _, arrival in compiled.random
    ]
    width = compiled.width
    weights = []
    for mask in range(1 << width):
        log_weight = 0.0
        for bit, z in enumerate(factors):
            log_weight += _log_sigmoid(z) if (mask >> bit) & 1 else _log_sigmoid(-z)
        weights.append(log_weight)
    return factors, weights


def outcome_law(compiled, offsets, observation=None):
    """Probability of the observed outcome and its offset gradient.

    Returns the structural support count per category alongside the floating
    point probability.  A zero probability is an exact structural zero.
    """

    window = compiled.window
    if observation is None:
        observation = window.observation
    resolved = _normalized_offsets(offsets, compiled.categories)
    factors, log_weights = _configuration_log_weights(compiled, resolved)

    matched = [
        mask
        for mask in range(1 << compiled.width)
        if _outcome_matches(observation, _simulate(compiled, mask))
    ]
    categories = tuple(resolved)
    if not matched:
        return OutcomeLaw(
            0.0,
            _INF,
            {category: 0.0 for category in categories},
            {category: 0 for category in categories},
            compiled.width,
        )

    log_total = _logsumexp(log_weights)
    log_match = _logsumexp(log_weights[mask] for mask in matched)
    probability = exp(log_match - log_total)

    # Within-outcome normalized configuration weights keep the gradient stable
    # even when the observation itself is extremely rare.
    conditioned = [
        (mask, exp(log_weights[mask] - log_match)) for mask in matched
    ]
    grad, counts = {}, {}
    for category in categories:
        bits = tuple(
            bit
            for bit, (_, arrival) in enumerate(compiled.random)
            if arrival.category == category
        )
        supported = 0
        conditional_success = 0.0
        for mask, weight in conditioned:
            successes = sum((mask >> bit) & 1 for bit in bits)
            if successes:
                supported += 1
            conditional_success += weight * successes
        marginal_success = sum(_sigmoid(factors[bit]) for bit in bits)
        value = marginal_success - conditional_success
        grad[category] = 0.0 if value == 0.0 else value
        counts[category] = supported
    return OutcomeLaw(probability, -log(probability), grad, counts, compiled.width)


def _sigmoid(z):
    if z >= 0.0:
        e = exp(-z)
        return 1.0 / (1.0 + e)
    e = exp(z)
    return e / (1.0 + e)


def _logsumexp(values):
    values = tuple(values)
    peak = max(values)
    return peak + log(sum(exp(value - peak) for value in values))


# --------------------------------------------------------------------------- #
# Public result entities
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class WindowLoss:
    window_id: str
    observation: object
    probability: float
    nll: float
    gradient: dict
    support_counts: dict
    structural_zero: bool


@dataclass(frozen=True)
class BatchReport:
    valid: bool
    total_nll: object
    gradient: object
    categories: tuple
    window_losses: tuple
    incomplete: tuple
    zero_support: tuple


@dataclass(frozen=True)
class Survival:
    window_id: str
    through_shift: int
    survival: float
    configurations: int
    surviving: int


@dataclass(frozen=True)
class HoldoutReport:
    through_shift: int
    survival: tuple
    incomplete: tuple


@dataclass(frozen=True)
class AllocationReport:
    categories: tuple
    training: BatchReport
    holdout: HoldoutReport


# --------------------------------------------------------------------------- #
# Engine: compile once, evaluate many versions
# --------------------------------------------------------------------------- #


class Engine:
    """Reusable compiler and evaluator for a fixed collection of windows."""

    def __init__(self, windows):
        ids = [window.window_id for window in windows]
        if len(set(ids)) != len(ids):
            raise ValueError("window ids must be unique")
        self._windows = tuple(windows)
        self._compiled = {
            window.window_id: self._compile(window) for window in windows
        }
        self.categories = tuple(
            sorted({
                category
                for compiled in self._compiled.values()
                for category in compiled.categories
            })
        )

    @staticmethod
    def _compile(window):
        return compile_window(window)

    def compiled(self, window_id):
        return self._compiled[window_id]

    def train(self, offsets, window_ids=None):
        """Total negative log-likelihood and per-category gradient."""

        selected = self._select(window_ids)
        incomplete = tuple(
            window.window_id for window in selected if not window.complete
        )
        complete = [window for window in selected if window.complete]
        if not complete:
            return BatchReport(
                valid=False,
                total_nll=None,
                gradient=None,
                categories=self.categories,
                window_losses=(),
                incomplete=incomplete,
                zero_support=(),
            )

        gradient = {category: 0.0 for category in self.categories}
        losses = []
        zero_support = []
        infinite = False
        total = 0.0
        for window in complete:
            compiled = self._compiled[window.window_id]
            law = outcome_law(compiled, offsets)
            loss = WindowLoss(
                window.window_id,
                window.observation,
                law.probability,
                law.log_probability,
                dict(law.grad),
                dict(law.counts),
                law.probability == 0.0,
            )
            losses.append(loss)
            if loss.structural_zero:
                infinite = True
                zero_support.append(window.window_id)
                continue
            total += law.log_probability
            for category, value in law.grad.items():
                gradient[category] += value

        if infinite:
            return BatchReport(
                valid=True,
                total_nll=_INF,
                gradient=None,
                categories=self.categories,
                window_losses=tuple(losses),
                incomplete=incomplete,
                zero_support=tuple(zero_support),
            )
        return BatchReport(
            valid=True,
            total_nll=total,
            gradient=gradient,
            categories=self.categories,
            window_losses=tuple(losses),
            incomplete=incomplete,
            zero_support=(),
        )

    def holdout(self, offsets, through_shift, window_ids=None):
        """Probability that each complete window stays positive to a shift.

        Windows whose input could not be delivered are not evaluated; their
        ids are returned in ``HoldoutReport.incomplete``.
        """

        if type(through_shift) is not int or through_shift < 0:
            raise ValueError("through_shift must be a nonnegative integer")
        selected = self._select(window_ids)
        incomplete = tuple(
            window.window_id for window in selected if not window.complete
        )
        report = []
        for window in selected:
            if not window.complete:
                continue
            compiled = self._compiled[window.window_id]
            report.append(self._survival(compiled, offsets, through_shift))
        return HoldoutReport(through_shift, tuple(report), incomplete)

    def _survival(self, compiled, offsets, through_shift):
        resolved = _normalized_offsets(offsets, compiled.categories)
        _, log_weights = _configuration_log_weights(compiled, resolved)
        log_total = _logsumexp(log_weights)
        surviving_logs = [
            log_weights[mask]
            for mask in range(1 << compiled.width)
            if isinstance(
                _simulate(compiled, mask, stop_shift=through_shift), Censored
            )
        ]
        if not surviving_logs:
            survival = 0.0
        elif len(surviving_logs) == len(log_weights):
            survival = 1.0
        else:
            survival = exp(_logsumexp(surviving_logs) - log_total)
        return Survival(
            compiled.window.window_id,
            through_shift,
            survival,
            len(log_weights),
            len(surviving_logs),
        )

    def allocate(self, offsets, training_ids, holdout_ids, through_shift):
        """Same-version results for both whole-window allocations."""

        training = self.train(offsets, training_ids)
        holdout = self.holdout(offsets, through_shift, holdout_ids)
        return AllocationReport(self.categories, training, holdout)

    def _select(self, window_ids):
        if window_ids is None:
            return self._windows
        index = {window.window_id: window for window in self._windows}
        missing = [name for name in window_ids if name not in index]
        if missing:
            raise KeyError(f"unknown window ids: {tuple(missing)}")
        if len(set(window_ids)) != len(window_ids):
            raise ValueError("window id selection must not repeat")
        return tuple(index[name] for name in window_ids)


def train_batch(windows, offsets):
    """Functional shortcut: compile a batch and evaluate its training loss."""

    return Engine(tuple(windows)).train(offsets)


def holdout_survival(windows, offsets, through_shift):
    """Functional shortcut for holdout survival over a batch."""

    return Engine(tuple(windows)).holdout(offsets, through_shift)
