"""Command-line entry point for paired roster calibration.

Using this module avoids the runpy warning that can occur when
``riskabacus.__init__`` eagerly imports the implementation module and the
implementation is also executed with ``python -m``.
"""

from .paired_calibration import main

if __name__ == "__main__":
    raise SystemExit(main())
