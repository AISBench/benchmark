import sys
from pathlib import Path

import pytest

pytest.importorskip("flask")
pytest.importorskip("yaml")

SIM_DIR = Path(__file__).resolve().parents[4] / "tools" / "infer_serve_simulator"
sys.path.insert(0, str(SIM_DIR))

import flask_service  # noqa: E402
from prefix_cache_state import configure_tracker  # noqa: E402

PROMPT = "token " * 200


def _metric(text: str, name: str, label: str) -> float:
    prefix = f'{name}{{engine="{label}"}}'
    for line in text.splitlines():
        if line.startswith(prefix):
            return float(line.split()[-1])
    raise AssertionError(f"metric not found: {prefix}")


class TestPrefixCacheHTTP:
    def setup_method(self):
        configure_tracker({
            "enabled": True,
            "block_size": 16,
            "num_blocks": 1024,
            "engine_labels": ["engine-0"],
            "token_mode": "char",
            "chars_per_token": 4,
        })
        flask_service.app.config["TESTING"] = True
        self.client = flask_service.app.test_client()

    def _complete(self, headers=None):
        response = self.client.post(
            "/v1/completions",
            json={"model": "qwen", "prompt": PROMPT, "max_tokens": 1, "stream": False},
            headers=headers or {},
        )
        assert response.status_code == 200

    def _chat(self):
        response = self.client.post(
            "/v1/chat/completions",
            json={
                "model": "qwen",
                "messages": [{"role": "user", "content": PROMPT}],
                "max_tokens": 1,
                "stream": False,
            },
        )
        assert response.status_code == 200

    def test_request_updates_metrics_and_reset_clears_them(self):
        self._complete()
        metrics = self.client.get("/metrics").get_data(as_text=True)
        assert _metric(metrics, "vllm:prefix_cache_queries_total", "engine-0") > 0

        assert self.client.post("/reset_prefix_cache").status_code == 200
        metrics = self.client.get("/metrics").get_data(as_text=True)
        assert _metric(metrics, "vllm:prefix_cache_queries_total", "engine-0") == 0
        assert _metric(metrics, "vllm:prefix_cache_hits_total", "engine-0") == 0
        assert _metric(metrics, "vllm:kv_cache_usage_perc", "engine-0") == 0

    def test_chat_request_updates_metrics(self):
        self._chat()
        metrics = self.client.get("/metrics").get_data(as_text=True)
        assert _metric(metrics, "vllm:prefix_cache_queries_total", "engine-0") > 0

    def test_rank_header_routes_to_matching_engine(self):
        configure_tracker({
            "enabled": True,
            "block_size": 16,
            "num_blocks": 1024,
            "engine_labels": ["engine-0", "engine-1"],
            "token_mode": "char",
            "chars_per_token": 4,
        })
        self._complete({"X-data-parallel-rank": "1"})
        metrics = self.client.get("/metrics").get_data(as_text=True)
        assert _metric(metrics, "vllm:prefix_cache_queries_total", "engine-1") > 0
        assert _metric(metrics, "vllm:prefix_cache_queries_total", "engine-0") == 0
