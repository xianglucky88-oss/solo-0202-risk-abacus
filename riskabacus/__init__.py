"""Exact law and threshold analysis for independent heterogeneous risks."""

from .allocation import minimum
from .event import Event
from .paired_calibration import (
    PairedBatchResult,
    PairedInputError,
    evaluate_batch,
    evaluate_receipts,
    evaluate_windows,
)
from .revisions import revise
from .risk import measure
from .scenario import score_options
from .snapshot import compile

__all__ = [
    "Event",
    "compile",
    "measure",
    "minimum",
    "revise",
    "score_options",
    "evaluate_batch",
    "evaluate_windows",
    "evaluate_receipts",
    "PairedBatchResult",
    "PairedInputError",
]
