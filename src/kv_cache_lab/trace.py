"""Versioned synthetic token traces and collision-resistant prefix identities."""

import hashlib
import json
import math
import random
import struct
from dataclasses import asdict, dataclass
from pathlib import Path


@dataclass(frozen=True)
class Request:
    request_id: str
    tokens: tuple[int, ...]
    namespace: str = "public-demo"
    estimated_ms_per_token: float = 0.01

    def validate(self) -> None:
        if not self.request_id or not isinstance(self.request_id, str):
            raise ValueError("request_id must be a nonempty string")
        if not isinstance(self.namespace, str) or not self.namespace:
            raise ValueError("namespace must be a nonempty string")
        if not self.tokens or len(self.tokens) > 32768:
            raise ValueError("a request must contain 1..32768 token IDs")
        if any(type(t) is not int or not 0 <= t < 2**31 for t in self.tokens):
            raise ValueError("token IDs must be integers in [0, 2**31)")
        cost = self.estimated_ms_per_token
        if isinstance(cost, bool) or not isinstance(cost, (float, int)):
            raise ValueError("estimated_ms_per_token must be numeric")
        if not math.isfinite(cost) or cost <= 0:
            raise ValueError("estimated_ms_per_token must be positive and finite")
        if not math.isfinite(cost * len(self.tokens)):
            raise ValueError("estimated request cost overflows a finite number")


def prefix_keys(tokens: tuple[int, ...], block_size: int, namespace: str) -> list[bytes]:
    if type(block_size) is not int or block_size <= 0:
        raise ValueError("block_size must be a positive integer")
    parent = hashlib.sha256(namespace.encode("utf-8")).digest()
    keys = []
    # Keep at least one suffix token so a restored request computes its logits.
    for start in range(0, ((len(tokens) - 1) // block_size) * block_size, block_size):
        block = tokens[start : start + block_size]
        parent = hashlib.sha256(parent + struct.pack(f">{len(block)}I", *block)).digest()
        keys.append(parent + b"\x00\x00\x00\x00")
    return keys


def make_workload(name: str, count: int = 120, seed: int = 17, block_size: int = 16) -> list[Request]:
    if name not in {"scan", "phase-shift", "unique"}:
        raise ValueError("unknown workload")
    if type(count) is not int or not 1 <= count <= 10000:
        raise ValueError("count must be in 1..10000")
    if type(block_size) is not int or not 1 <= block_size <= 1024:
        raise ValueError("block_size must be in 1..1024")
    rng = random.Random(seed)

    def document(blocks: int) -> tuple[int, ...]:
        return tuple(rng.randrange(3, 8000) for _ in range(blocks * block_size))

    hot = [document(3) for _ in range(4)]
    result = []
    for i in range(count):
        if name == "unique":
            prefix = document(3 + i % 3)
        elif name == "phase-shift":
            phase = min(3, 4 * i // count)
            prefix = hot[phase] if i % 4 else document(5)
        else:
            prefix = document(6) if i % 5 in (2, 3) else hot[i % 2]
        # A varying tail makes full-response memoization impossible.
        tokens = prefix + (rng.randrange(3, 8000),)
        request = Request(f"{name}-{i:05d}", tokens)
        request.validate()
        result.append(request)
    return result


def write_trace(path: Path, requests: list[Request]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as stream:
        for request in requests:
            request.validate()
            stream.write(json.dumps({"schema": 1, **asdict(request)}, ensure_ascii=False) + "\n")


def read_trace(path: Path) -> list[Request]:
    if path.stat().st_size > 64 * 1024 * 1024:
        raise ValueError("trace exceeds the 64 MiB input limit")
    result = []
    seen = set()
    with path.open(encoding="utf-8-sig") as stream:
        for line_no, line in enumerate(stream, 1):
            if not line.strip():
                continue
            try:
                data = json.loads(line)
                if not isinstance(data, dict):
                    raise ValueError("each line must be a JSON object")
                schema = data.pop("schema")
                if type(schema) is not int or schema != 1:
                    raise ValueError("unsupported schema")
                if not isinstance(data.get("tokens"), list):
                    raise ValueError("tokens must be a JSON array")
                data["tokens"] = tuple(data["tokens"])
                request = Request(**data)
                request.validate()
                if request.request_id in seen:
                    raise ValueError("duplicate request_id")
            except (TypeError, ValueError, KeyError) as exc:
                raise ValueError(f"invalid trace line {line_no}: {exc}") from exc
            result.append(request)
            seen.add(request.request_id)
            if len(result) > 10000:
                raise ValueError("trace exceeds 10000 requests")
    if not result:
        raise ValueError("trace contains no requests")
    return result

