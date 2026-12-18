from __future__ import annotations

import asyncio
from collections import defaultdict

from ais_bench.benchmark.openicl.icl_inferencer.icl_gen_inferencer import GenInferencer
from ais_bench.benchmark.registry import ICL_INFERENCERS
from ais_bench.benchmark.utils.logging.logger import AISLogger


logger = AISLogger()


class LaneSequencer:
    """按 lane 串行化同组请求的发送顺序（cold 模式专用）。

    同一 lane（group × DP rank）上的请求必须严格按 lane_sequence 依次发送，
    才能保证后续请求命中前序请求写入的缓存前缀。用 asyncio.Condition 实现
    类似"红绿灯"的排他放行。
    """

    def __init__(self):
        # 每个 lane 一个条件变量与"下一个允许的序号"游标。
        self._conditions: dict[tuple[str, int], asyncio.Condition] = defaultdict(asyncio.Condition)
        self._next: dict[tuple[str, int], int] = defaultdict(int)

    async def wait_turn(self, lane: tuple[str, int], sequence: int) -> None:
        """阻塞等待，直到 lane 的放行序号等于当前请求的 sequence。"""
        condition = self._conditions[lane]
        logger.debug(
            "[aisbench-inferencer] lane wait lane=%s sequence=%d next_allowed=%d",
            lane,
            sequence,
            self._next[lane],
        )
        async with condition:
            await condition.wait_for(lambda: self._next[lane] == sequence)
        logger.debug("[aisbench-inferencer] lane acquired lane=%s sequence=%d", lane, sequence)

    async def complete(self, lane: tuple[str, int]) -> None:
        """标记当前请求已完成，推进 lane 的放行序号并唤醒等待者。"""
        condition = self._conditions[lane]
        async with condition:
            self._next[lane] += 1
            condition.notify_all()
            logger.debug("[aisbench-inferencer] lane advanced lane=%s next_allowed=%d", lane, self._next[lane])


@ICL_INFERENCERS.register_module()
class PrefixCacheGenInferencer(GenInferencer):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._lane_sequencer = LaneSequencer()
        self._zero_prefix_cold_lanes: set[tuple[str, int]] = set()
        logger.debug(
            "[aisbench-inferencer] initialized class=%s args=%d kwargs_keys=%s",
            type(self).__name__,
            len(args),
            sorted(kwargs),
        )

    def get_data_list(self, retriever):
        logger.debug("[aisbench-inferencer] get_data_list start")
        data_list = super().get_data_list(retriever)
        source = retriever.dataset_reader.dataset["test"]
        if len(data_list) != len(source):
            raise ValueError("Prefix Cache Dataset order changed before inference")
        # 把每行请求的路由元数据（DP rank / group / lane / 缓存模式）透传到数据项，
        # 供 do_request 决定是否需要串行放行。
        lane_all_zero: dict[tuple[str, int], bool] = {}
        for index, data in enumerate(data_list):
            row = source[index]
            for field in ("dp_rank", "group_id", "lane_sequence", "cache_mode"):
                data[field] = row[field]
            if "shared_prefix_tokens" in row:
                data["shared_prefix_tokens"] = row["shared_prefix_tokens"]
            if data.get("cache_mode") == "cold" and data.get("dp_rank") is not None:
                lane = (str(data["group_id"]), int(data["dp_rank"]))
                raw_shared = data.get("shared_prefix_tokens")
                is_zero = (
                    raw_shared is not None
                    and not isinstance(raw_shared, bool)
                    and int(raw_shared) == 0
                )
                lane_all_zero[lane] = lane_all_zero.get(lane, True) and is_zero
            logger.debug(
                "[aisbench-inferencer] route attached index=%d group_id=%s dp_rank=%s lane_sequence=%s cache_mode=%s max_out_len=%s",
                index,
                data.get("group_id"),
                data.get("dp_rank"),
                data.get("lane_sequence"),
                data.get("cache_mode"),
                data.get("max_out_len"),
            )
        self._zero_prefix_cold_lanes = {
            lane for lane, all_zero in lane_all_zero.items() if all_zero
        }
        # Worker processes rebuild the inferencer from config and consume data_list
        # from shared memory without calling get_data_list again, so persist the
        # per-lane decision onto each data item as well.
        for data in data_list:
            if data.get("cache_mode") == "cold" and data.get("dp_rank") is not None:
                lane = (str(data["group_id"]), int(data["dp_rank"]))
                data["lane_all_zero"] = bool(lane_all_zero.get(lane, False))
            else:
                data["lane_all_zero"] = False
        logger.debug("[aisbench-inferencer] get_data_list complete rows=%d", len(data_list))
        return data_list

    async def do_request(self, data, token_bucket, session):
        # 仅 cold 模式需要串行：按 lane 放行，保证同组请求命中彼此写入的前缀缓存。
        # 当整条 (group_id, dp_rank) cold lane 的 shared_prefix_tokens 全为 0（纯 P）时，
        # 不存在 lane 顺序依赖，跳过串行以发挥 batch_size 并发；若混有非零前缀则整条
        # lane 仍需串行放行，避免序列中前面的 0 前缀请求跳过 complete() 导致死锁。
        if data.get("cache_mode") != "cold":
            logger.debug(
                "[aisbench-inferencer] request dispatch cache_mode=%s group_id=%s dp_rank=%s lane_sequence=%s serialized=false",
                data.get("cache_mode"),
                data.get("group_id"),
                data.get("dp_rank"),
                data.get("lane_sequence"),
            )
            result = await super().do_request(data, token_bucket, session)
            logger.debug(
                "[aisbench-inferencer] request complete cache_mode=%s group_id=%s dp_rank=%s lane_sequence=%s",
                data.get("cache_mode"),
                data.get("group_id"),
                data.get("dp_rank"),
                data.get("lane_sequence"),
            )
            return result
        lane = (str(data["group_id"]), int(data["dp_rank"]))
        if lane in getattr(self, "_zero_prefix_cold_lanes", ()) or data.get("lane_all_zero"):
            logger.debug(
                "[aisbench-inferencer] request dispatch cache_mode=cold lane=%s lane_sequence=%s serialized=false all_zero_lane=true",
                lane,
                data.get("lane_sequence"),
            )
            result = await super().do_request(data, token_bucket, session)
            logger.debug(
                "[aisbench-inferencer] request complete cache_mode=cold lane=%s lane_sequence=%s",
                lane,
                data.get("lane_sequence"),
            )
            return result
        sequence = int(data["lane_sequence"])
        logger.debug("[aisbench-inferencer] request queued cache_mode=cold lane=%s sequence=%d serialized=true", lane, sequence)
        await self._lane_sequencer.wait_turn(lane, sequence)
        try:
            logger.debug("[aisbench-inferencer] request dispatch cache_mode=cold lane=%s sequence=%d", lane, sequence)
            result = await super().do_request(data, token_bucket, session)
            logger.debug("[aisbench-inferencer] request complete cache_mode=cold lane=%s sequence=%d", lane, sequence)
            return result
        finally:
            # 无论成功失败都要放行下一个请求，避免死锁。
            await self._lane_sequencer.complete(lane)
