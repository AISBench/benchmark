"""Shared per-request latency derivation for performance reports.

All returned values are in seconds and unscaled; callers apply their own unit
conversion (e.g. perf_batch multiplies by 1000 for milliseconds) so that the
numbers and units rendered in reports stay unchanged.
"""

import numpy as np

from ais_bench.benchmark.utils.prompt import is_mm_prompt


def request_token_counts(record, count_tokens=None):
    """Use service usage when present, including zero, and encode only missing counts."""
    input_tokens, output_tokens = record.get("input_tokens"), record.get("output_tokens")
    prompt, prediction = record.get("input"), record.get("prediction")
    if input_tokens is None and prompt is not None:
        if is_mm_prompt(prompt):
            input_tokens = 0
        elif count_tokens is not None:
            input_tokens = count_tokens(prompt)
    if output_tokens is None and prediction is not None and count_tokens is not None:
        output_tokens = count_tokens(prediction)
    return input_tokens, output_tokens


def derive_request_metrics(time_points, output_tokens, *, stream_end_time=None) -> dict:
    """Derive latency/TTFT/TPOT/ITL from a request's time points (seconds).

    - latency: total request duration
    - ttft: time to first token
    - tpot: per-output-token time after the first token; None when unavailable
    - itl: array of inter-token gaps, empty when there are fewer than 3 points

    The input dtype is not coerced, so integer time points keep their original
    numeric type just like the callers did before.

    With a separate stream end time, the remaining points after the start are
    text chunk arrivals. They reveal TTFT but cannot establish token timing
    within a chunk, even when the service reports a total output token count.
    """
    if stream_end_time is not None:
        return {
            "latency": stream_end_time - time_points[0],
            "ttft": time_points[1] - time_points[0] if len(time_points) > 1 else None,
            "tpot": None,
            "itl": np.array([]),
        }

    latency = time_points[-1] - time_points[0]
    ttft = time_points[1] - time_points[0]
    tpot = None
    if (output_tokens is not None
            and not isinstance(output_tokens, bool)
            and output_tokens > 1):
        tpot = (latency - ttft) / (output_tokens - 1)
    itl = np.diff(time_points[1:]) if len(time_points) > 2 else np.array([])
    return {"latency": latency, "ttft": ttft, "tpot": tpot, "itl": itl}
