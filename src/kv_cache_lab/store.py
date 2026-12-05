"""Single-threaded, bounded tensor store for replay (not vLLM's manager).

It models the upstream lifecycle: pending store, completed store, pinned load,
completed load, request finalization. Payloads may be real CPU KV tensors.
"""

from collections import deque
from dataclasses import dataclass, field
from typing import Any

from kv_cache_lab.policy import PrefixUtilityPolicy
from kv_cache_lab.reference.arc import ARCCachePolicy
from kv_cache_lab.reference.base import ChunkStatus
from kv_cache_lab.reference.lru import LRUCachePolicy
from kv_cache_lab.trace import Request, prefix_keys
from kv_cache_lab.types import CostHints, ReqContext


def make_policy(name: str, capacity: int):
    policies = {"prefix": PrefixUtilityPolicy, "lru": LRUCachePolicy, "arc": ARCCachePolicy}
    if name not in policies:
        raise ValueError(f"unknown policy: {name}")
    if type(capacity) is not int or capacity < 1:
        raise ValueError("capacity must be a positive integer")
    return policies[name](capacity)


@dataclass
class Access:
    context: ReqContext
    keys: list[bytes]
    hits: list[bytes]
    payloads: list[Any]
    inserted: set[bytes] = field(default_factory=set)
    reused: set[bytes] = field(default_factory=set)
    load_completed: bool = False
    finished: bool = False


class BlockStore:
    def __init__(self, policy: str, capacity: int, block_size: int, identity: str = "trace-v1"):
        self.policy = make_policy("lru" if policy == "none" else policy, capacity)
        self.enabled = policy != "none"
        self.capacity = capacity
        self.block_size = block_size
        if type(block_size) is not int or block_size <= 0:
            raise ValueError("block_size must be a positive integer")
        self.identity = identity
        self._free = deque(range(capacity))
        self._payloads: dict[int, Any] = {}
        self.evictions = 0
        self.skipped_stores = 0

    def lookup(self, request: Request, *, use_cost_hints: bool = False) -> Access:
        request.validate()
        keys = prefix_keys(request.tokens, self.block_size, self.identity + ":" + request.namespace)
        context = ReqContext(request.request_id)
        for i, key in enumerate(keys, 1):
            context.set_offload_key_position(key, i * self.block_size)
        if use_cost_hints:
            context.set_state(CostHints({key: request.estimated_ms_per_token * self.block_size for key in keys}))
        hits, payloads = [], []
        if self.enabled:
            for key in keys:
                chunk = self.policy.get(key)
                if chunk is None or not chunk.is_ready:
                    break
                if chunk.ref_cnt == 0:
                    self.policy.mark_non_evictable(key)
                chunk.ref_cnt += 1
                hits.append(key)
                payloads.append(self._payloads[chunk.chunk_id])
            self.policy.on_request_access(hits, context)
        return Access(context, keys, hits, payloads, reused=set(hits))

    def complete_load(self, access: Access) -> None:
        if access.load_completed:
            return
        for key in access.hits:
            chunk = self.policy.get(key)
            if chunk is None or chunk.ref_cnt < 1:
                raise RuntimeError("lost a pinned chunk")
            chunk.ref_cnt -= 1
            if chunk.ref_cnt == 0:
                self.policy.mark_evictable(key)
        access.load_completed = True

    def store(self, access: Access, payloads: dict[bytes, Any]) -> bool:
        if not self.enabled:
            return True
        if access.finished:
            raise ValueError("request already finished")
        if any(key not in access.keys for key in payloads):
            raise ValueError("payload is not part of this request")
        missing = [key for key in access.keys if key in payloads and self.policy.get(key) is None]
        validate = getattr(self.policy, "validate_insert_metadata", None)
        if validate is not None:
            for key in missing:
                validate(key, access.context)
        existing = {key for key in access.keys if self.policy.get(key) is not None}
        access.reused.update(existing - access.inserted)
        self.policy.on_store_miss(missing, access.context)
        self.policy.on_request_access([key for key in access.keys if key not in access.hits], access.context)
        required = len(missing) - len(self._free)
        if required > 0:
            evicted = self.policy.evict(required, set(access.keys))
            if evicted is None:
                self.skipped_stores += len(missing)
                return False
            for _, chunk in evicted:
                self._payloads.pop(chunk.chunk_id)
                self._free.append(chunk.chunk_id)
            self.evictions += len(evicted)
        for key in missing:
            slot = self._free.popleft()
            chunk = ChunkStatus(slot)
            try:
                self.policy.insert(key, chunk, access.context)
                self._payloads[slot] = payloads[key]
                chunk.ref_cnt = 0
                self.policy.mark_evictable(key)
            except Exception:
                # Preserve slot accounting even when an injected/extension
                # policy fails after allocation. Previously stored chunks stay
                # valid; a whole request-store is not promised transactional.
                if self.policy.get(key) is not None:
                    self.policy.remove(key)
                self._payloads.pop(slot, None)
                self._free.appendleft(slot)
                raise
            access.inserted.add(key)
        return True

    def finish(self, access: Access) -> None:
        if access.finished:
            return
        self.complete_load(access)
        if self.enabled:
            self.policy.on_request_finished(
                [access.keys], access.inserted - access.reused, access.reused, access.context
            )
        access.finished = True

    @property
    def resident_chunks(self) -> int:
        return len(self._payloads)

