import importlib.util
import unittest
from pathlib import Path

MODULE_PATH = (
    Path(__file__).resolve().parents[4]
    / "tools"
    / "infer_serve_simulator"
    / "prefix_cache_state.py"
)
SPEC = importlib.util.spec_from_file_location("simulator_prefix_cache_state", MODULE_PATH)
prefix_cache_state = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(prefix_cache_state)


def prompt(words):
    return " ".join(f"w{index}" for index in range(words))


class TestPrefixCacheTracker(unittest.TestCase):
    def make_tracker(self, **overrides):
        config = {
            "enabled": True,
            "block_size": 4,
            "num_blocks": 64,
            "engine_labels": ["engine-0"],
            "token_mode": "whitespace",
        }
        config.update(overrides)
        return prefix_cache_state.PrefixCacheTracker(config)

    def test_first_request_only_misses(self):
        tracker = self.make_tracker()
        tracker.record(prompt(8), 0)
        text = tracker.metrics_text()
        self.assertIn('vllm:prefix_cache_queries_total{engine="engine-0"} 2.0', text)
        self.assertIn('vllm:prefix_cache_hits_total{engine="engine-0"} 0.0', text)

    def test_repeated_request_hits_every_block(self):
        tracker = self.make_tracker()
        tracker.record(prompt(8), 0)
        tracker.record(prompt(8), 0)
        text = tracker.metrics_text()
        self.assertIn('vllm:prefix_cache_queries_total{engine="engine-0"} 4.0', text)
        self.assertIn('vllm:prefix_cache_hits_total{engine="engine-0"} 2.0', text)

    def test_shared_prefix_only_hits_matching_blocks(self):
        tracker = self.make_tracker()
        tracker.record("a b c d e f g h", 0)
        tracker.record("a b c d i j k l", 0)
        # 第二个请求只有第一个块命中。
        self.assertIn(
            'vllm:prefix_cache_hits_total{engine="engine-0"} 1.0',
            tracker.metrics_text(),
        )

    def test_lru_eviction_drops_old_blocks(self):
        tracker = self.make_tracker(num_blocks=2)
        tracker.record(prompt(8), 0)
        tracker.record("x y z p q r s t", 0)
        tracker.record(prompt(8), 0)
        # 两个旧块均被淘汰，再次请求全部为 miss。
        self.assertIn(
            'vllm:prefix_cache_hits_total{engine="engine-0"} 0.0',
            tracker.metrics_text(),
        )

    def test_reset_clears_blocks_and_counters(self):
        tracker = self.make_tracker()
        tracker.record(prompt(8), 0)
        tracker.reset()
        text = tracker.metrics_text()
        self.assertIn('vllm:prefix_cache_queries_total{engine="engine-0"} 0.0', text)
        self.assertIn('vllm:kv_cache_usage_perc{engine="engine-0"} 0.000000', text)

    def test_rank_routes_to_configured_engine_label(self):
        tracker = self.make_tracker(engine_labels=["engine-0", "engine-1"])
        tracker.record(prompt(8), 1)
        text = tracker.metrics_text()
        self.assertIn('vllm:prefix_cache_queries_total{engine="engine-1"} 2.0', text)
        self.assertIn('vllm:prefix_cache_queries_total{engine="engine-0"} 0.0', text)

    def test_char_token_mode_approximates_tokens(self):
        tracker = self.make_tracker(token_mode="char", chars_per_token=2)
        tracker.record("abcdefgh", 0)  # 8 字符 / 2 = 4 token = 1 块
        self.assertIn(
            'vllm:prefix_cache_queries_total{engine="engine-0"} 1.0',
            tracker.metrics_text(),
        )

    def test_disabled_tracker_reports_nothing(self):
        tracker = self.make_tracker(enabled=False)
        tracker.record(prompt(8), 0)
        self.assertEqual(tracker.metrics_text(), "")

    def test_short_prompt_below_block_size_is_ignored(self):
        tracker = self.make_tracker()
        tracker.record("a b", 0)
        self.assertIn(
            'vllm:prefix_cache_queries_total{engine="engine-0"} 0.0',
            tracker.metrics_text(),
        )

    def test_quoted_false_enabled_is_parsed_as_disabled(self):
        self.assertFalse(prefix_cache_state.PrefixCacheTracker({"enabled": "false"}).enabled)
        self.assertTrue(prefix_cache_state.PrefixCacheTracker({"enabled": "true"}).enabled)

    def test_block_key_disambiguates_char_blocks(self):
        left = prefix_cache_state.PrefixCacheTracker._block_key("", ["a ", "b"])
        right = prefix_cache_state.PrefixCacheTracker._block_key("", ["a", " b"])
        self.assertNotEqual(left, right)

    def test_out_of_range_rank_is_reported_in_metrics(self):
        tracker = self.make_tracker(engine_labels=["engine-0"])
        tracker.record(prompt(8), 3)
        self.assertIn(
            'vllm:prefix_cache_queries_total{engine="engine-3"} 2.0',
            tracker.metrics_text(),
        )

    def test_miss_on_existing_block_moves_it_to_mru(self):
        tracker = self.make_tracker(block_size=2, num_blocks=2)
        tracker.record("a b c d", 0)
        first = prefix_cache_state.PrefixCacheTracker._block_key("", ["a", "b"])
        second = prefix_cache_state.PrefixCacheTracker._block_key(first, ["c", "d"])
        engine = tracker._engines["engine-0"]
        # 构造“父块已淘汰、子块仍在”的陈旧状态。
        del engine.cache[first]
        tracker.record("a b c d", 0)
        self.assertEqual(list(engine.cache)[-1], second)

    def test_duplicate_engine_labels_are_rejected(self):
        with self.assertRaises(ValueError):
            self.make_tracker(engine_labels=["engine-0", "engine-0"])

    def test_out_of_range_rank_label_collision_is_rejected(self):
        tracker = self.make_tracker(engine_labels=["engine-1"], block_size=1)
        tracker.record(prompt(8), 0)
        with self.assertRaises(ValueError):
            tracker.record(prompt(8), 1)


if __name__ == "__main__":
    unittest.main()
