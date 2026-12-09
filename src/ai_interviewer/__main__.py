"""Module entry point for ``python -m ai_interviewer``."""

from __future__ import annotations

import sys

from ai_interviewer.cli import main

if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
