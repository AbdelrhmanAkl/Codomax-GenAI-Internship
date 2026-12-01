"""Validated tool implementations exposed through the shared package."""

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from codomax_shared.tools import TOOLS, current_datetime, safe_calculate, search_text

__all__ = ["TOOLS", "current_datetime", "safe_calculate", "search_text"]
