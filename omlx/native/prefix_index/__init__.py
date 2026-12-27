# SPDX-License-Identifier: Apache-2.0
"""Optional native C++20/nanobind loader for UP7-P6 prefix index core."""

from __future__ import annotations

import importlib
from typing import Any


def load_native_prefix_index() -> Any | None:
    """Return the compiled _omlx_prefix_index module if present, else None."""
    try:
        return importlib.import_module(f"{__package__}._omlx_prefix_index")
    except ImportError:
        return None
