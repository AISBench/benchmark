"""Virtual Prefix Cache accounting for the inference service simulator.

The tracker mirrors vLLM's block-level prefix caching closely enough for smoke
tests: prompts are split into fixed-size blocks, block keys are chained through
the SHA-256 of the parent block, and each engine keeps an LRU set of cached
blocks together with cumulative ``queries``/``hits`` counters.

Because the counters live in process memory, the simulator must run with a
single worker (``PROCESS_NUM=1``) when Prefix Cache metrics are asserted.
"""

from __future__ import annotations

import hashlib
import threading
from collections import OrderedDict
from typing import Any, Iterable

DEFAULT_CONFIG: dict[str, Any] = {
    "enabled": True,
    "block_size": 16,
    "num_blocks": 1024,
    "engine_labels": ["engine-0"],
    "token_mode": "whitespace",
    "chars_per_token": 4,
}


def _positive_int(value: Any, default: int) -> int:
    """Return a positive integer from a loosely typed config value."""
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return parsed if parsed > 0 else default


class _EngineState:
    """Per-engine cache blocks and cumulative counters."""

    def __init__(self) -> None:
        self.cache: "OrderedDict[str, None]" = OrderedDict()
        self.queries = 0
        self.hits = 0


class PrefixCacheTracker:
    """Record prompts and expose Prometheus-style Prefix Cache metrics."""

    def __init__(self, config: dict[str, Any] | None = None) -> None:
        merged = dict(DEFAULT_CONFIG)
        merged.update(config or {})
        self.enabled = bool(merged.get("enabled", True))
        self.block_size = _positive_int(merged.get("block_size"), 16)
        self.num_blocks = _positive_int(merged.get("num_blocks"), 1024)
        labels = merged.get("engine_labels") or ["engine-0"]
        if not isinstance(labels, list):
            labels = [labels]
        self.engine_labels = [str(label) for label in labels]
        self.token_mode = str(merged.get("token_mode", "whitespace"))
        self.chars_per_token = _positive_int(merged.get("chars_per_token"), 4)
        self._engines: dict[str, _EngineState] = {}
        self._lock = threading.Lock()

    # -- accounting -----------------------------------------------------
    def _tokens(self, text: str) -> list[str]:
        """Approximate tokenizer output with a configurable strategy."""
        if self.token_mode == "char":
            size = self.chars_per_token
            return [text[index:index + size] for index in range(0, len(text), size)]
        return text.split()

    def _blocks(self, tokens: list[str]) -> Iterable[list[str]]:
        size = self.block_size
        for start in range(0, len(tokens) - size + 1, size):
            yield tokens[start:start + size]

    def _engine(self, rank: int) -> _EngineState:
        if rank < 0:
            rank = 0
        if rank < len(self.engine_labels):
            label = self.engine_labels[rank]
        else:
            label = f"engine-{rank}"
        return self._engines.setdefault(label, _EngineState())

    def record(self, prompt: Any, rank: int = 0) -> None:
        """Account one prompt against the engine selected by ``rank``."""
        if not self.enabled or not isinstance(prompt, str) or not prompt:
            return
        blocks = list(self._blocks(self._tokens(prompt)))
        if not blocks:
            return
        with self._lock:
            engine = self._engine(rank)
            chained = True
            parent = ""
            for block in blocks:
                engine.queries += 1
                key = hashlib.sha256(
                    (parent + "\x1f" + " ".join(block)).encode("utf-8")
                ).hexdigest()
                parent = key
                if chained and key in engine.cache:
                    engine.hits += 1
                    engine.cache.move_to_end(key)
                    continue
                # A miss breaks the chain: later blocks are cached but not hits.
                chained = False
                engine.cache[key] = None
                if len(engine.cache) > self.num_blocks:
                    engine.cache.popitem(last=False)

    def reset(self) -> None:
        """Clear every cached block and reset the cumulative counters."""
        with self._lock:
            self._engines.clear()

    # -- reporting ------------------------------------------------------
    def metrics_text(self) -> str:
        """Render Prefix Cache counters in Prometheus exposition format."""
        if not self.enabled:
            return ""
        with self._lock:
            lines = [
                "# HELP vllm:prefix_cache_queries_total Number of prefix cache queries.",
                "# TYPE vllm:prefix_cache_queries_total counter",
            ]
            for label in self.engine_labels:
                state = self._engines.get(label)
                lines.append(
                    f'vllm:prefix_cache_queries_total{{engine="{label}"}} '
                    f'{state.queries if state else 0}.0'
                )
            lines.extend([
                "# HELP vllm:prefix_cache_hits_total Number of prefix cache hits.",
                "# TYPE vllm:prefix_cache_hits_total counter",
            ])
            for label in self.engine_labels:
                state = self._engines.get(label)
                lines.append(
                    f'vllm:prefix_cache_hits_total{{engine="{label}"}} '
                    f'{state.hits if state else 0}.0'
                )
            lines.extend([
                "# HELP vllm:kv_cache_usage_perc KV cache usage percentage.",
                "# TYPE vllm:kv_cache_usage_perc gauge",
            ])
            for label in self.engine_labels:
                state = self._engines.get(label)
                used = len(state.cache) if state else 0
                lines.append(
                    f'vllm:kv_cache_usage_perc{{engine="{label}"}} '
                    f'{used / self.num_blocks:.6f}'
                )
            return "\n".join(lines) + "\n"


_TRACKER: PrefixCacheTracker | None = None
_TRACKER_LOCK = threading.Lock()


def configure_tracker(config: dict[str, Any] | None = None) -> PrefixCacheTracker:
    """Install the process-wide tracker using the simulator config section."""
    global _TRACKER
    with _TRACKER_LOCK:
        _TRACKER = PrefixCacheTracker(config)
        return _TRACKER


def get_tracker() -> PrefixCacheTracker:
    """Return the process-wide tracker, creating a default one if needed."""
    global _TRACKER
    with _TRACKER_LOCK:
        if _TRACKER is None:
            _TRACKER = PrefixCacheTracker({})
        return _TRACKER
