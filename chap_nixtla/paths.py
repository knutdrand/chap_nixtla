"""Resolve the chap-format CSV directory in a portable way.

Resolution order:

1. ``$CHAP_DATA_DIR`` environment variable (export it from your shell or
   .env to point at wherever you keep the chap-format CSVs).
2. ``./data`` inside the project root, if it exists.
3. ``/Users/knutdr/Data/CH`` — the original local default, kept as a
   fallback so the author's machine keeps working without env tweaks.

Use ``data_dir()`` everywhere instead of hard-coding the path.
"""

from __future__ import annotations

import os
from pathlib import Path

_PROJECT_ROOT = Path(__file__).resolve().parents[1]
_LEGACY_DEFAULT = Path("/Users/knutdr/Data/CH")


def data_dir() -> Path:
    env = os.environ.get("CHAP_DATA_DIR")
    if env:
        return Path(env).expanduser().resolve()
    local = _PROJECT_ROOT / "data"
    if local.exists():
        return local
    return _LEGACY_DEFAULT
