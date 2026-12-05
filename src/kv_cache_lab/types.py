"""Small standalone equivalents of vLLM's policy-facing types.

Only the replay harness uses these types. The live adapter imports the real
CachePolicy/ChunkStatus/ReqContext from vLLM; it never installs a fake vllm module.
"""

from dataclasses import dataclass, field
from typing import Any, NewType, TypeVar

OffloadKey = NewType("OffloadKey", bytes)
T = TypeVar("T")


@dataclass
class ReqContext:
    req_id: str
    _state: dict[type, Any] = field(default_factory=dict, repr=False)
    _positions: dict[OffloadKey, int] = field(default_factory=dict, repr=False)

    def set_state(self, val: Any) -> None:
        self._state[type(val)] = val

    def get_state(self, cls: type[T]) -> T | None:
        return self._state.get(cls)

    def set_offload_key_position(self, key: OffloadKey, end_token: int) -> None:
        self._positions[key] = end_token

    def get_offload_key_position(self, key: OffloadKey) -> int | None:
        return self._positions.get(key)


@dataclass(frozen=True)
class CostHints:
    """Optional caller-supplied recomputation estimates in milliseconds.

vLLM does not supply these measurements automatically. Absent a hint, the live
policy uses uniform block cost and remains a frequency/age/prefix heuristic.
"""

    recompute_ms: dict[bytes, float]

