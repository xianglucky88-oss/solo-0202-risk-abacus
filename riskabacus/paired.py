"""Compatibility module for paired roster alarm calibration.

The implementation lives in :mod:`riskabacus.paired_calibration`; this module
provides the shorter import path ``riskabacus.paired``.
"""

from .paired_calibration import *  # noqa: F401,F403
from .paired_calibration import (  # noqa: F401
    CanonicalWindow,
    DeviceSpec,
    Fragment,
    IncompleteWindow,
    PairedBatchResult,
    PairedInputError,
    VersionCatalog,
    WindowResult,
    assemble_windows,
    build_catalog,
    calibrate_paired_batch,
    enumerate_window_reference,
    evaluate_batch,
    evaluate_receipts,
    evaluate_windows,
    main,
    normalize_outcome,
    normalize_side,
    parse_receipts,
    score_window,
    sigmoid_from_logit,
)
