"""Lightweight helpers for OCRBench V2 scoring.

Kept dependency-free (only stdlib + optional numpy) so unit tests can import
these without pulling in the heavy dataset deps (jieba/nltk/apted/zss) that
``ocrbench_v2.py`` requires at module top.
"""

import math

try:
    import numpy as np
except ImportError:  # pragma: no cover - numpy is virtually always present
    np = None


def normalize_answer_value(value):
    """Coerce a dataset answer value to a comparable string.

    pandas-read CSV fields can be None / NaN / bytes / numpy scalars, and a
    bare ``str()`` turns those into ``"None"`` / ``"nan"`` / ``"b'abc'"`` — text
    that can spuriously match a prediction and inflate the score. Map them to
    safe strings instead: None/NaN -> "" (no match), bytes -> decoded, numeric
    (incl. numpy scalars) -> ``str()``, str -> unchanged.

    The empty string is intentionally returned for absent values; callers must
    skip empty answers before scoring, because ``"" in predict`` is always True.
    """
    if value is None:
        return ""
    if isinstance(value, (bytes, bytearray)):
        return value.decode(errors="replace")
    if isinstance(value, bool):
        return str(value)
    if isinstance(value, (int, float)):
        if isinstance(value, float) and math.isnan(value):
            return ""
        return str(value)
    if np is not None:
        try:
            if isinstance(value, (np.integer, np.floating)):
                if np.isnan(value):
                    return ""
                return str(value)
        except (TypeError, ValueError):
            pass
    return str(value)
