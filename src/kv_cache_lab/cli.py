import argparse
import hashlib
import json
import sys
from pathlib import Path

from kv_cache_lab.replay import compare
from kv_cache_lab.trace import make_workload, read_trace, write_trace


def save_json(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def vllm_config(cpu_bytes: int) -> dict:
    if cpu_bytes < 1:
        raise ValueError("cpu_bytes must be positive")
    return {
        "kv_connector": "OffloadingConnector",
        "kv_role": "kv_both",
        "kv_connector_extra_config": {
            "cpu_bytes_to_use": cpu_bytes,
            "eviction_policy": "PrefixUtilityCachePolicy",
            "cache_policy_module_path": "kv_cache_lab.vllm_plugin",
        },
    }


def verify_reference() -> dict:
    root = Path(__file__).parent / "reference"
    manifest = json.loads((root / "UPSTREAM.json").read_text(encoding="utf-8-sig"))
    checks = []
    for item in manifest["files"]:
        path = root / Path(item["path"]).name
        actual = hashlib.sha256(path.read_bytes()).hexdigest()
        checks.append({"file": path.name, "ok": actual == item["adapted_sha256"], "sha256": actual})
    return {"ok": all(c["ok"] for c in checks), "revision": manifest["revision"], "checks": checks}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="KV Cache Lab: policy replay and optional real GPU validation")
    sub = parser.add_subparsers(dest="command", required=True)
    generate = sub.add_parser("make-trace", help="write a reproducible synthetic token workload")
    generate.add_argument("--workload", choices=["scan", "phase-shift", "unique"], default="scan")
    generate.add_argument("--count", type=int, default=120)
    generate.add_argument("--seed", type=int, default=17)
    generate.add_argument("--block-size", type=int, default=16)
    generate.add_argument("--output", type=Path, required=True)
    replay = sub.add_parser("replay", help="compare pinned LRU/ARC and prefix policy; no GPU claimed")
    replay.add_argument("--trace", type=Path)
    replay.add_argument("--workload", choices=["scan", "phase-shift", "unique"], default="scan")
    replay.add_argument("--count", type=int, default=120)
    replay.add_argument("--seed", type=int, default=17)
    replay.add_argument("--capacity", type=int, default=12)
    replay.add_argument("--block-size", type=int, default=16)
    replay.add_argument("--output", type=Path, required=True)
    config = sub.add_parser("vllm-config", help="generate engine config without modifying installed settings")
    config.add_argument("--cpu-bytes", type=int, default=268435456)
    config.add_argument("--output", type=Path)
    sub.add_parser("verify-reference", help="verify all adapted upstream policy file hashes")
    gpu = sub.add_parser("gpu", help="run a local safetensors model with actual CPU KV offload")
    gpu.add_argument("--model", type=Path, required=True, help="already downloaded local model directory")
    gpu.add_argument("--count", type=int, default=24)
    gpu.add_argument("--seed", type=int, default=17)
    gpu.add_argument("--block-size", type=int, default=32)
    gpu.add_argument("--capacity", type=int, default=12)
    gpu.add_argument("--repeats", type=int, default=3)
    gpu.add_argument("--output", type=Path, required=True)
    args = parser.parse_args(argv)
    try:
        if args.command == "make-trace":
            requests = make_workload(args.workload, args.count, args.seed, args.block_size)
            write_trace(args.output, requests)
            print(f"Wrote {len(requests)} synthetic requests: {args.output}")
        elif args.command == "replay":
            requests = read_trace(args.trace) if args.trace else make_workload(args.workload, args.count, args.seed, args.block_size)
            result = compare(requests, args.capacity, args.block_size)
            save_json(args.output, result)
            print("Offline simulation (not GPU TTFT):")
            for row in result["results"]:
                print(f"  {row['policy']:6} cached={row['cached_token_fraction']:.1%} evictions={row['evictions']} skipped={row['skipped_store_chunks']}")
            print(f"Report: {args.output}")
        elif args.command == "vllm-config":
            result = vllm_config(args.cpu_bytes)
            if args.output:
                save_json(args.output, result)
                print(args.output)
            else:
                print(json.dumps(result, indent=2))
        elif args.command == "verify-reference":
            result = verify_reference()
            print(json.dumps(result, indent=2))
            return 0 if result["ok"] else 1
        elif args.command == "gpu":
            from kv_cache_lab.torch_benchmark import run_gpu
            result = run_gpu(args.model, args.count, args.seed, args.block_size, args.capacity, args.repeats)
            save_json(args.output, result)
            print(f"GPU report: {args.output}; correctness={result['correctness_passed']}; equal_memory_baselines={result['trial_cuda_baselines_equal']}")
            return 0 if result["correctness_passed"] and result["trial_cuda_baselines_equal"] else 1
    except (OSError, ValueError, ImportError, RuntimeError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    return 0

