"""Compare a vector of supplied count masses to a canonical nominal risk law."""

from .paired_calibration import (
    PairedBatchResult,
    PairedInputError,
    evaluate_batch,
    evaluate_receipts,
    evaluate_windows,
    score_window,
)
from .probability import exact


def max_cdf_error(snapshot, forecast):
    nominal = snapshot.root.masses
    measured = tuple(map(exact, forecast))
    if len(measured) != len(nominal) or sum(measured) != 1:
        raise ValueError("forecast must be normalized on the same support")
    running = worst = 0
    for a, b in zip(nominal, measured):
        running += a - b
        worst = max(worst, abs(running))
    return worst
