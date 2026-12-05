"""Bounded request-scoped prefix-utility eviction policy.

This module depends only on Python. vllm_plugin wraps it in the real upstream
ABC. All transfer ownership remains with the engine; this policy never edits KV
tensor values and only removes ready, unpinned, unprotected entries.
"""

import heapq
import math
from collections import OrderedDict
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from typing import Protocol

from kv_cache_lab.types import CostHints


class ChunkLike(Protocol):
    ref_cnt: int
    chunk_id: int


class ContextLike(Protocol):
    def get_offload_key_position(self, key: bytes) -> int | None: ...
    def get_state(self, cls: type): ...
    def set_state(self, val: object) -> None: ...


@dataclass
class _Entry:
    chunk: ChunkLike
    position: int
    reused: int
    last_used: int
    cost_ms: float
    serial: int


@dataclass
class _Finished:
    owner: object
    generation: int


class PrefixUtilityPolicy:
    """Request frequency decayed by age, with prefix order as a tie-break.

Score = cost_ms * (1 + log2(1 + reuses)) / (1 + age / 16).
Lower scores are evicted first; equal-score tails precede prefix heads.
Costs are uniform unless the caller explicitly attaches CostHints. This is a
soft retention preference, not a hard prefix-closure or performance guarantee.

Managers must serialize calls, as required by the upstream policy contract.
"""

    def __init__(self, cache_capacity: int):
        if isinstance(cache_capacity, bool) or not isinstance(cache_capacity, int):
            raise TypeError("cache_capacity must be an integer")
        if cache_capacity < 0:
            raise ValueError("cache_capacity must be nonnegative")
        self.cache_capacity = cache_capacity
        self._entries: dict[bytes, _Entry] = {}
        self._history: OrderedDict[bytes, tuple[int, int, float]] = OrderedDict()
        self._clock = 0
        self._serial = 0
        self._generation = 0

    def get(self, key: bytes) -> ChunkLike | None:
        entry = self._entries.get(key)
        return None if entry is None else entry.chunk

    @staticmethod
    def _cost(key: bytes, context: ContextLike, default: float) -> float:
        hints = context.get_state(CostHints)
        cost = default if hints is None else hints.recompute_ms.get(key, default)
        if isinstance(cost, bool) or not isinstance(cost, (int, float)):
            raise ValueError("recomputation cost must be a positive finite number")
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError("recomputation cost must be a positive finite number")
        return float(cost)

    def validate_insert_metadata(self, key: bytes, req_context: ContextLike) -> None:
        old_cost = self._history.get(key, (0, self._clock, 1.0))[2]
        self._cost(key, req_context, old_cost)
        position = req_context.get_offload_key_position(key)
        if position is not None and (type(position) is not int or position < 0):
            raise ValueError("token position must be a nonnegative integer")

    def insert(self, key: bytes, chunk: ChunkLike, req_context: ContextLike) -> None:
        if key in self._entries:
            raise ValueError("duplicate key insertion")
        if len(self._entries) >= self.cache_capacity:
            raise ValueError("manager must evict before inserting beyond capacity")
        self.validate_insert_metadata(key, req_context)
        reused, last_used, old_cost = self._history.get(key, (0, self._clock, 1.0))
        cost = self._cost(key, req_context, old_cost)
        position = req_context.get_offload_key_position(key)
        self._serial += 1
        self._entries[key] = _Entry(
            chunk, position or 0, reused, last_used, cost, self._serial
        )
        self._history.pop(key, None)

    def remove(self, key: bytes) -> None:
        # Failed stores must not create popularity history.
        del self._entries[key]

    def _finish(
        self, keys: Sequence[bytes], reused: set[bytes], req_context: ContextLike
    ) -> None:
        state = req_context.get_state(_Finished)
        if state is not None and state.owner is self and state.generation == self._generation:
            return
        # Validate every supplied hint before mutating any metadata.
        costs = {
            key: self._cost(key, req_context, self._entries[key].cost_ms)
            for key in keys
            if key in self._entries
        }
        self._clock += 1
        for key in dict.fromkeys(keys):
            entry = self._entries.get(key)
            if entry is None:
                continue
            if key in reused:
                entry.reused += 1
            entry.last_used = self._clock
            entry.cost_ms = costs[key]
            position = req_context.get_offload_key_position(key)
            if position is not None:
                entry.position = position
        req_context.set_state(_Finished(self, self._generation))

    def touch(self, keys: Iterable[bytes], req_context: ContextLike) -> None:
        materialized = list(keys)
        self._finish(materialized, set(materialized), req_context)

    def on_store_miss(self, keys: Iterable[bytes], req_context: ContextLike) -> None:
        # A pending store is not a second access; request finalization commits it.
        return

    def on_request_access(self, keys: Iterable[bytes], req_context: ContextLike) -> None:
        return

    def on_request_finished(
        self,
        key_groups: Sequence[Sequence[bytes]],
        insertion_only_keys: set[bytes],
        reused_keys: set[bytes],
        req_context: ContextLike,
    ) -> None:
        self._finish(
            [key for group in key_groups for key in group],
            reused_keys - insertion_only_keys,
            req_context,
        )

    def _score(self, entry: _Entry) -> tuple[float, int, int]:
        age = max(0, self._clock - entry.last_used)
        utility = entry.cost_ms * (1.0 + math.log2(1 + entry.reused)) / (1.0 + age / 16.0)
        return utility, -entry.position, entry.serial

    def evict(self, n: int, protected: set[bytes]) -> list[tuple[bytes, ChunkLike]] | None:
        if isinstance(n, bool) or not isinstance(n, int):
            raise TypeError("eviction count must be an integer")
        if n < 0:
            raise ValueError("eviction count must be nonnegative")
        if n == 0:
            return []
        candidates = [
            (key, entry)
            for key, entry in self._entries.items()
            if entry.chunk.ref_cnt == 0 and key not in protected
        ]
        if len(candidates) < n:
            return None
        selected = heapq.nsmallest(n, candidates, key=lambda pair: self._score(pair[1]))
        result = []
        for key, entry in selected:
            del self._entries[key]
            self._history[key] = (entry.reused, entry.last_used, entry.cost_ms)
            self._history.move_to_end(key)
            result.append((key, entry.chunk))
        while len(self._history) > 2 * self.cache_capacity:
            self._history.popitem(last=False)
        return result

    def mark_evictable(self, key: bytes) -> None:
        if key not in self._entries or self._entries[key].chunk.ref_cnt != 0:
            raise ValueError("mark_evictable requires a resident idle chunk")

    def mark_non_evictable(self, key: bytes) -> None:
        if key not in self._entries:
            raise KeyError(key)

    def clear(self) -> None:
        self._entries.clear()
        self._history.clear()
        self._clock = 0
        self._serial = 0
        self._generation += 1

    def describe(self) -> dict:
        return {
            "resident": len(self._entries),
            "history": len(self._history),
            "capacity_chunks": self.cache_capacity,
            "clock": self._clock,
            "cost_source": "caller CostHints or uniform 1.0; not automatic engine profiling",
        }

