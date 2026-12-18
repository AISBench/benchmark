"""Lightweight helpers for OCRBench V2 scoring.

Kept dependency-free (only stdlib + optional numpy) so unit tests can import
these without pulling in the heavy dataset deps (jieba/nltk/apted/zss) that
``ocrbench_v2.py`` requires at module top.

The pure scoring helpers (``levenshtein_distance``, ``vqa_score``) live here so
the ``"" in predict`` empty-answer regression is exercised by CI rather than
being skipped behind an availability guard.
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


def levenshtein_distance(s1, s2):
    """Levenshtein edit distance between two strings (pure stdlib)."""
    if len(s1) > len(s2):
        s1, s2 = s2, s1

    distances = range(len(s1) + 1)
    for i2, c2 in enumerate(s2):
        distances_ = [i2 + 1]
        for i1, c1 in enumerate(s1):
            if c1 == c2:
                distances_.append(distances[i1])
            else:
                distances_.append(1 + min((distances[i1], distances[i1 + 1], distances_[-1])))
        distances = distances_
    return distances[-1]


def vqa_score(answer, predict, *, split_sep, max_items, anls_threshold=0.5):
    """Score a single normalised answer against a prediction.

    This is the dependency-free scoring core shared by ``vqa_evaluation``,
    ``vqa_evaluation_case_sensitive`` and ``cn_vqa_evaluation``. The caller is
    responsible for normalising both ``answer`` and ``predict`` (lowercasing,
    whitespace handling) before calling, and for skipping empty answers — an
    empty ``answer`` returns 0 here so the ``"" in predict`` trap cannot inflate
    the score.

    Args:
        answer: normalised candidate answer string (already lowercased/stripped
            by the caller). An empty answer scores 0.
        predict: normalised prediction string.
        split_sep: separator used to count answer items (``" "`` for en VQA,
            ``","`` for cn VQA).
        max_items: item count threshold; answers with fewer items use exact
            substring match, longer ones use ANLS.
        anls_threshold: ANLS acceptance threshold (default 0.5).

    Returns:
        float score in [0, 1].
    """
    # Empty answers must score 0: ``"" in predict`` is always True, so without
    # this guard None/NaN/undecodable answers would stably score 1.
    if not answer:
        return 0
    if len(answer.split(split_sep)) < max_items:
        return 1 if answer in predict else 0
    dist = levenshtein_distance(predict, answer)
    length = max(len(predict), len(answer))
    anls_value = 0.0 if length == 0 else 1 - float(dist) / float(length)
    if anls_value >= anls_threshold:
        return anls_value
    return 0
