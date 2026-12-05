"""Real out-of-tree vLLM policy, imported only inside a vLLM environment."""

import inspect

from kv_cache_lab.policy import PrefixUtilityPolicy

try:
    from vllm.v1.kv_offload.cpu.policies.base import CachePolicy
except ImportError as exc:
    raise ImportError(
        "Install a compatible Linux/WSL vLLM build exposing the CPU CachePolicy API. "
        "Standalone replay uses kv_cache_lab.policy and does not need vLLM."
    ) from exc

_required = {
    "insert": ("self", "key", "chunk", "req_context"),
    "on_request_finished": (
        "self", "key_groups", "insertion_only_keys", "reused_keys", "req_context"
    ),
    "evict": ("self", "n", "protected"),
}
for _name, _parameters in _required.items():
    _method = getattr(CachePolicy, _name, None)
    if _method is None or tuple(inspect.signature(_method).parameters) != _parameters:
        raise RuntimeError(f"Unsupported vLLM CachePolicy signature: {_name}")


class PrefixUtilityCachePolicy(PrefixUtilityPolicy, CachePolicy):
    """A real CachePolicy subclass; inherited methods own only policy metadata."""

    def __init__(self, cache_capacity: int):
        CachePolicy.__init__(self, cache_capacity)
        PrefixUtilityPolicy.__init__(self, cache_capacity)

