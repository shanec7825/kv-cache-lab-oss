"""Deterministic trace simulation. No simulated time is labeled GPU latency."""

import hashlib
import json
import platform
from datetime import datetime, timezone

from kv_cache_lab import __version__
from kv_cache_lab.store import BlockStore
from kv_cache_lab.trace import Request


def percentile(values: list[float], p: float) -> float | None:
    if not values:
        return None
    ordered = sorted(values)
    index = (len(ordered) - 1) * p
    lower = int(index)
    upper = min(len(ordered) - 1, lower + 1)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (index - lower)


def replay(requests: list[Request], policy: str, capacity: int, block_size: int) -> dict:
    store = BlockStore(policy, capacity, block_size)
    records = []
    for request in requests:
        access = store.lookup(request, use_cost_hints=True)
        hit_tokens = len(access.hits) * block_size
        store.complete_load(access)
        store.store(access, {key: key for key in access.keys})
        store.finish(access)
        records.append({
            "request_id": request.request_id,
            "prompt_tokens": len(request.tokens),
            "cached_tokens": hit_tokens,
            "computed_tokens": len(request.tokens) - hit_tokens,
            "modeled_prefill_ms": (len(request.tokens) - hit_tokens) * request.estimated_ms_per_token,
        })
        if store.resident_chunks > capacity:
            raise AssertionError("cache exceeded its budget")
    total = sum(r["prompt_tokens"] for r in records)
    cached = sum(r["cached_tokens"] for r in records)
    return {
        "policy": policy,
        "requests": len(records),
        "capacity_chunks": capacity,
        "block_tokens": block_size,
        "cached_tokens": cached,
        "prompt_tokens": total,
        "cached_token_fraction": cached / total if total else 0.0,
        "modeled_prefill_ms": sum(r["modeled_prefill_ms"] for r in records),
        "evictions": store.evictions,
        "skipped_store_chunks": store.skipped_stores,
        "resident_chunks": store.resident_chunks,
        "records": records,
    }


def compare(requests: list[Request], capacity: int = 12, block_size: int = 16) -> dict:
    if not requests:
        raise ValueError("at least one request is required")
    for request in requests:
        request.validate()
    digest = hashlib.sha256(json.dumps([
        [r.request_id, r.tokens, r.namespace, r.estimated_ms_per_token] for r in requests
    ], separators=(",", ":")).encode()).hexdigest()
    return {
        "schema": 1,
        "kind": "offline-trace-simulation",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "package_version": __version__,
        "python": platform.python_version(),
        "trace_sha256": digest,
        "limits": [
            "Synthetic token trace; modeled_prefill_ms is a cost estimate, not measured TTFT.",
            "Identical logical chunk budgets; policy metadata overhead is not included in that budget.",
            "No GPU-resident prefix cache or concurrent engine scheduling is simulated.",
        ],
        "results": [replay(requests, name, capacity, block_size) for name in ("lru", "arc", "prefix")],
    }

