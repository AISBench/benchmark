import asyncio
import importlib.util
import sys
import unittest
from pathlib import Path
from types import ModuleType
from unittest.mock import patch


class _Registry:
    def register_module(self):
        return lambda cls: cls


class _FakeAISLogger:
    def debug(self, *args, **kwargs):
        pass


class _FakeGenInferencer:
    events = []
    fail_sequences = set()
    base_data_list = []
    on_start = None

    def __init__(self, *args, **kwargs):
        self.init_args = args
        self.init_kwargs = kwargs

    def get_data_list(self, retriever):
        return [dict(item) for item in self.base_data_list]

    async def do_request(self, data, token_bucket, session):
        sequence = int(data["lane_sequence"])
        input_length = int(data["input_length"])
        self.events.append(("start", data.get("group_id"), data.get("dp_rank"), sequence, input_length))
        if self.on_start is not None:
            await self.on_start(data)
        await asyncio.sleep(0)
        if sequence in self.fail_sequences:
            self.events.append(("fail", data.get("group_id"), data.get("dp_rank"), sequence, input_length))
            raise RuntimeError(f"boom-{sequence}")
        self.events.append(("end", data.get("group_id"), data.get("dp_rank"), sequence, input_length))
        return sequence


def _load_inferencer_module():
    module_path = (
        Path(__file__).resolve().parents[1]
        / "ais_bench_prefix_cache"
        / "openicl"
        / "icl_inferencer"
        / "prefix_cache_gen_inferencer.py"
    )
    module_name = "_prefix_cache_gen_inferencer_test_module"
    module = importlib.util.module_from_spec(
        importlib.util.spec_from_file_location(module_name, module_path)
    )

    packages = {
        name: ModuleType(name)
        for name in (
            "ais_bench",
            "ais_bench.benchmark",
            "ais_bench.benchmark.utils",
            "ais_bench.benchmark.utils.logging",
            "ais_bench.benchmark.openicl",
            "ais_bench.benchmark.openicl.icl_inferencer",
        )
    }
    for package in packages.values():
        package.__path__ = []
    gen_module = ModuleType(
        "ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer"
    )
    gen_module.GenInferencer = _FakeGenInferencer
    registry_module = ModuleType("ais_bench.benchmark.registry")
    registry_module.ICL_INFERENCERS = _Registry()
    logger_module = ModuleType("ais_bench.benchmark.utils.logging.logger")
    logger_module.AISLogger = _FakeAISLogger
    stubs = packages | {
        gen_module.__name__: gen_module,
        registry_module.__name__: registry_module,
        logger_module.__name__: logger_module,
        module_name: module,
    }
    with patch.dict(sys.modules, stubs):
        assert module is not None
        assert module.__spec__ is not None
        assert module.__spec__.loader is not None
        module.__spec__.loader.exec_module(module)
    return module


class PrefixCacheInferencerTest(unittest.TestCase):
    def test_cold_lane_sends_short_to_long_despite_reverse_task_creation(self):
        module = _load_inferencer_module()
        inferencer = module.PrefixCacheGenInferencer.__new__(
            module.PrefixCacheGenInferencer
        )
        inferencer._lane_sequencer = module.LaneSequencer()
        _FakeGenInferencer.events = []

        async def exercise():
            tasks = []
            for sequence, input_length in ((2, 32), (1, 16), (0, 8)):
                tasks.append(
                    asyncio.create_task(
                        inferencer.do_request(
                            {
                                "cache_mode": "cold",
                                "group_id": "group-0",
                                "dp_rank": 0,
                                "lane_sequence": sequence,
                                "input_length": input_length,
                                "shared_prefix_tokens": 128,
                            },
                            None,
                            None,
                        )
                    )
                )
                await asyncio.sleep(0)
            self.assertEqual(await asyncio.gather(*tasks), [2, 1, 0])

        asyncio.run(exercise())
        self.assertEqual(
            _FakeGenInferencer.events,
            [
                ("start", "group-0", 0, 0, 8),
                ("end", "group-0", 0, 0, 8),
                ("start", "group-0", 0, 1, 16),
                ("end", "group-0", 0, 1, 16),
                ("start", "group-0", 0, 2, 32),
                ("end", "group-0", 0, 2, 32),
            ],
        )

    def test_no_shared_prefix_bypasses_lane_serialization(self):
        module = _load_inferencer_module()
        inferencer = module.PrefixCacheGenInferencer()
        _FakeGenInferencer.events = []

        source_rows = [
            {
                "dp_rank": 0,
                "group_id": "group-0",
                "lane_sequence": seq,
                "cache_mode": "cold",
                "shared_prefix_tokens": 0,
            }
            for seq in range(3)
        ]
        retriever = type(
            "Retriever",
            (),
            {"dataset_reader": type("Reader", (), {"dataset": {"test": source_rows}})()},
        )()
        _FakeGenInferencer.base_data_list = [
            {"input_length": 4096} for _ in source_rows
        ]
        data_list = inferencer.get_data_list(retriever)

        async def exercise():
            with patch.object(inferencer._lane_sequencer, "wait_turn") as wait_turn:
                tasks = [
                    asyncio.create_task(inferencer.do_request(item, None, None))
                    for item in reversed(data_list)
                ]
                outcomes = await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)
                wait_turn.assert_not_called()
                return outcomes

        self.assertEqual(asyncio.run(exercise()), [2, 1, 0])

    def test_mixed_zero_and_nonzero_cold_lane_serializes_without_deadlock(self):
        module = _load_inferencer_module()
        inferencer = module.PrefixCacheGenInferencer()
        _FakeGenInferencer.events = []

        source_rows = [
            {
                "dp_rank": 0,
                "group_id": "group-0",
                "lane_sequence": seq,
                "cache_mode": "cold",
                "shared_prefix_tokens": shared,
            }
            for seq, shared in enumerate((0, 16, 16, 16))
        ]
        retriever = type(
            "Retriever",
            (),
            {"dataset_reader": type("Reader", (), {"dataset": {"test": source_rows}})()},
        )()
        _FakeGenInferencer.base_data_list = [
            {"input_length": 32} for _ in source_rows
        ]
        data_list = inferencer.get_data_list(retriever)

        async def exercise():
            tasks = [
                asyncio.create_task(inferencer.do_request(item, None, None))
                for item in reversed(data_list)
            ]
            return await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)

        outcomes = asyncio.run(exercise())
        self.assertEqual(outcomes, [3, 2, 1, 0])
        self.assertEqual(
            _FakeGenInferencer.events,
            [
                ("start", "group-0", 0, 0, 32),
                ("end", "group-0", 0, 0, 32),
                ("start", "group-0", 0, 1, 32),
                ("end", "group-0", 0, 1, 32),
                ("start", "group-0", 0, 2, 32),
                ("end", "group-0", 0, 2, 32),
                ("start", "group-0", 0, 3, 32),
                ("end", "group-0", 0, 3, 32),
            ],
        )

    def test_all_zero_lane_parallel_while_mixed_lane_serializes(self):
        module = _load_inferencer_module()
        inferencer = module.PrefixCacheGenInferencer()
        _FakeGenInferencer.events = []

        source_rows = [
            {"dp_rank": 0, "group_id": "group-zero", "lane_sequence": 0, "cache_mode": "cold", "shared_prefix_tokens": 0},
            {"dp_rank": 0, "group_id": "group-zero", "lane_sequence": 1, "cache_mode": "cold", "shared_prefix_tokens": 0},
            {"dp_rank": 0, "group_id": "group-mixed", "lane_sequence": 0, "cache_mode": "cold", "shared_prefix_tokens": 0},
            {"dp_rank": 0, "group_id": "group-mixed", "lane_sequence": 1, "cache_mode": "cold", "shared_prefix_tokens": 16},
        ]
        retriever = type(
            "Retriever",
            (),
            {"dataset_reader": type("Reader", (), {"dataset": {"test": source_rows}})()},
        )()
        _FakeGenInferencer.base_data_list = [{"input_length": 32} for _ in source_rows]
        data_list = inferencer.get_data_list(retriever)

        self.assertIn(("group-zero", 0), inferencer._zero_prefix_cold_lanes)
        self.assertNotIn(("group-mixed", 0), inferencer._zero_prefix_cold_lanes)

        async def exercise():
            tasks = [
                asyncio.create_task(inferencer.do_request(data_list[1], None, None)),
                asyncio.create_task(inferencer.do_request(data_list[0], None, None)),
                asyncio.create_task(inferencer.do_request(data_list[3], None, None)),
                asyncio.create_task(inferencer.do_request(data_list[2], None, None)),
            ]
            return await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)

        self.assertEqual(asyncio.run(exercise()), [1, 0, 1, 0])
        mixed_events = [e for e in _FakeGenInferencer.events if e[1] == "group-mixed"]
        self.assertEqual(
            mixed_events,
            [
                ("start", "group-mixed", 0, 0, 32),
                ("end", "group-mixed", 0, 0, 32),
                ("start", "group-mixed", 0, 1, 32),
                ("end", "group-mixed", 0, 1, 32),
            ],
        )

    def test_init_and_get_data_list_attach_route_metadata_and_reject_mismatch(self):
        module = _load_inferencer_module()
        inferencer = module.PrefixCacheGenInferencer("pos", max_out_len=16)
        self.assertIsInstance(inferencer._lane_sequencer, module.LaneSequencer)
        self.assertEqual(inferencer.init_args, ("pos",))
        self.assertEqual(inferencer.init_kwargs, {"max_out_len": 16})

        source_rows = [
            {"dp_rank": 0, "group_id": "g0", "lane_sequence": 0, "cache_mode": "cold", "shared_prefix_tokens": 0},
            {"dp_rank": 1, "group_id": "g1", "lane_sequence": 2, "cache_mode": "warmup"},
        ]
        retriever = type(
            "Retriever",
            (),
            {"dataset_reader": type("Reader", (), {"dataset": {"test": source_rows}})()},
        )()
        _FakeGenInferencer.base_data_list = [{"max_out_len": 8}, {"max_out_len": 16}]
        attached = inferencer.get_data_list(retriever)
        self.assertEqual(attached[0]["group_id"], "g0")
        self.assertEqual(attached[0]["cache_mode"], "cold")
        self.assertEqual(attached[0]["shared_prefix_tokens"], 0)
        self.assertEqual(attached[1]["dp_rank"], 1)
        self.assertEqual(attached[1]["lane_sequence"], 2)
        self.assertNotIn("shared_prefix_tokens", attached[1])

        _FakeGenInferencer.base_data_list = [{"max_out_len": 8}]
        with self.assertRaises(ValueError):
            inferencer.get_data_list(retriever)

    def test_non_cold_modes_dispatch_without_lane_serialization(self):
        module = _load_inferencer_module()
        inferencer = module.PrefixCacheGenInferencer()
        _FakeGenInferencer.events, _FakeGenInferencer.fail_sequences = [], set()

        async def exercise():
            t1 = asyncio.create_task(inferencer.do_request({"cache_mode": "warmup", "group_id": "g0", "dp_rank": 0, "lane_sequence": 2, "input_length": 32}, None, None))
            t2 = asyncio.create_task(inferencer.do_request({"group_id": "g0", "dp_rank": 0, "lane_sequence": 0, "input_length": 8}, None, None))
            return await asyncio.wait_for(asyncio.gather(t1, t2), timeout=1.0)

        self.assertEqual(asyncio.run(exercise()), [2, 0])
        self.assertEqual(_FakeGenInferencer.events[:2], [("start", "g0", 0, 2, 32), ("start", "g0", 0, 0, 8)])

    def test_cold_lane_advances_after_failure_and_keeps_distinct_lanes_parallel(self):
        module = _load_inferencer_module()
        inferencer = module.PrefixCacheGenInferencer()
        _FakeGenInferencer.events, _FakeGenInferencer.fail_sequences = [], {0}

        async def exercise():
            rank0_started = asyncio.Event()
            rank1_started = asyncio.Event()

            async def barrier(data):
                if data["lane_sequence"] != 0:
                    return
                if data["dp_rank"] == 0:
                    rank0_started.set()
                    await asyncio.wait_for(rank1_started.wait(), timeout=1.0)
                elif data["dp_rank"] == 1:
                    rank1_started.set()
                    await asyncio.wait_for(rank0_started.wait(), timeout=1.0)

            _FakeGenInferencer.on_start = staticmethod(barrier)
            a1 = asyncio.create_task(inferencer.do_request({"cache_mode": "cold", "group_id": "g0", "dp_rank": 0, "lane_sequence": 1, "input_length": 16}, None, None))
            a0 = asyncio.create_task(inferencer.do_request({"cache_mode": "cold", "group_id": "g0", "dp_rank": 0, "lane_sequence": 0, "input_length": 8}, None, None))
            b0 = asyncio.create_task(inferencer.do_request({"cache_mode": "cold", "group_id": "g0", "dp_rank": 1, "lane_sequence": 0, "input_length": 8}, None, None))
            return await asyncio.wait_for(asyncio.gather(a0, a1, b0, return_exceptions=True), timeout=1.0)

        try:
            outcomes = asyncio.run(exercise())
        finally:
            _FakeGenInferencer.fail_sequences = set()
            _FakeGenInferencer.on_start = None

        self.assertIsInstance(outcomes[0], RuntimeError)
        self.assertEqual(str(outcomes[0]), "boom-0")
        self.assertEqual(outcomes[1], 1)
        self.assertIsInstance(outcomes[2], RuntimeError)
        self.assertEqual(str(outcomes[2]), "boom-0")
        self.assertEqual(
            set(_FakeGenInferencer.events[:2]),
            {("start", "g0", 0, 0, 8), ("start", "g0", 1, 0, 8)},
        )
        lane_a_events = [e for e in _FakeGenInferencer.events if e[2] == 0]
        self.assertEqual(lane_a_events, [("start", "g0", 0, 0, 8), ("fail", "g0", 0, 0, 8), ("start", "g0", 0, 1, 16), ("end", "g0", 0, 1, 16)])


    def test_zero_prefix_lane_bypass_survives_spawned_worker_rebuild(self):
        """Worker processes rebuild the inferencer without get_data_list; the
        per-data lane flag must still bypass serialization for pure P lanes."""
        module = _load_inferencer_module()
        parent = module.PrefixCacheGenInferencer()
        worker = module.PrefixCacheGenInferencer()
        _FakeGenInferencer.events = []

        source_rows = [
            {
                "dp_rank": 0,
                "group_id": "group-0",
                "lane_sequence": seq,
                "cache_mode": "cold",
                "shared_prefix_tokens": 0,
            }
            for seq in range(3)
        ]
        retriever = type(
            "Retriever",
            (),
            {"dataset_reader": type("Reader", (), {"dataset": {"test": source_rows}})()},
        )()
        _FakeGenInferencer.base_data_list = [{"input_length": 4096} for _ in source_rows]
        data_list = parent.get_data_list(retriever)

        self.assertEqual(worker._zero_prefix_cold_lanes, set())

        async def exercise():
            with patch.object(worker._lane_sequencer, "wait_turn") as wait_turn:
                tasks = [
                    asyncio.create_task(worker.do_request(item, None, None))
                    for item in reversed(data_list)
                ]
                outcomes = await asyncio.wait_for(asyncio.gather(*tasks), timeout=1.0)
                wait_turn.assert_not_called()
                return outcomes

        self.assertEqual(asyncio.run(exercise()), [2, 1, 0])


if __name__ == "__main__":
    unittest.main()
