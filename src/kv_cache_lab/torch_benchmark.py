"""Real local CUDA prefill with block-granular CPU KV offload.

This is an independent serial Transformers harness, NOT a running vLLM server.
It uses real model weights and tensors; policy baselines are the pinned upstream
algorithms. One predicted token is validated against an uncached FP32 oracle.
"""

import hashlib
import gc
import json
import platform
import random
import time
from datetime import datetime, timezone
from pathlib import Path

from kv_cache_lab.replay import percentile
from kv_cache_lab.store import BlockStore
from kv_cache_lab.trace import make_workload


def file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while block := stream.read(1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def _run_request(model, input_tensor, expected, store, request, torch, DynamicCache) -> tuple[dict, int]:
    """A function boundary releases every temporary GPU KV reference on return."""
    torch.cuda.synchronize()
    started = time.perf_counter()
    access = store.lookup(request)
    cached_tokens = len(access.hits) * store.block_size
    restored_bytes = 0
    saved_bytes = 0
    try:
        cache = None
        if access.payloads:
            layers = []
            for layer_idx in range(len(access.payloads[0])):
                key_cpu = torch.cat([p[layer_idx][0] for p in access.payloads], dim=2)
                value_cpu = torch.cat([p[layer_idx][1] for p in access.payloads], dim=2)
                restored_bytes += key_cpu.numel() * key_cpu.element_size()
                restored_bytes += value_cpu.numel() * value_cpu.element_size()
                layers.append((key_cpu.to("cuda"), value_cpu.to("cuda")))
            cache = DynamicCache.from_legacy_cache(tuple(layers))
        store.complete_load(access)
        output = model(input_ids=input_tensor[:, cached_tokens:], past_key_values=cache, use_cache=True)
        logits = output.logits[:, -1, :]
        predicted = int(logits.argmax(dim=-1).item())
        first_token_ms = (time.perf_counter() - started) * 1000
        payloads = {}
        if store.enabled:
            legacy = output.past_key_values.to_legacy_cache()
            for i, key in enumerate(access.keys):
                if store.policy.get(key) is not None:
                    continue
                begin, end = i * store.block_size, (i + 1) * store.block_size
                chunk_layers = []
                for key_gpu, value_gpu in legacy:
                    key_cpu = key_gpu[:, :, begin:end, :].to("cpu", copy=True).contiguous()
                    value_cpu = value_gpu[:, :, begin:end, :].to("cpu", copy=True).contiguous()
                    saved_bytes += key_cpu.numel() * key_cpu.element_size()
                    saved_bytes += value_cpu.numel() * value_cpu.element_size()
                    chunk_layers.append((key_cpu, value_cpu))
                payloads[key] = tuple(chunk_layers)
            store.store(access, payloads)
        store.finish(access)
        torch.cuda.synchronize()
        service_ms = (time.perf_counter() - started) * 1000
        max_abs_error = float((logits - expected).abs().max().item())
        numerically_close = bool(torch.allclose(logits, expected, rtol=2e-4, atol=2e-4))
        top1_matches = predicted == int(expected.argmax(dim=-1).item())
        host_bytes = sum(
            tensor.numel() * tensor.element_size()
            for payload in store._payloads.values()
            for pair in payload for tensor in pair
        )
        record = {
            "request_id": request.request_id,
            "prompt_tokens": len(request.tokens),
            "cached_tokens": cached_tokens,
            "local_first_token_ms": first_token_ms,
            "serial_service_ms": service_ms,
            "kv_loaded_bytes": restored_bytes,
            "kv_saved_bytes": saved_bytes,
            "max_abs_logit_error": max_abs_error,
            "top1_matches": top1_matches,
            "numerically_close": numerically_close,
            "correct": numerically_close and top1_matches,
        }
        return record, host_bytes
    finally:
        store.finish(access)


def run_gpu(model_path: Path, count: int, seed: int, block_size: int, capacity: int, repeats: int) -> dict:
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, DynamicCache

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; this command does not silently fall back to CPU")
    if not 1 <= count <= 1000 or not 1 <= repeats <= 20:
        raise ValueError("count must be 1..1000; repeats must be 1..20")
    if not 1 <= block_size <= 256 or capacity < 1:
        raise ValueError("block_size must be 1..256 and capacity must be positive")
    if not model_path.is_dir() or not (model_path / "config.json").is_file():
        raise ValueError("--model must be an existing local model directory")
    weights = sorted(model_path.glob("*.safetensors"))
    if not weights:
        raise ValueError("local safetensors weights are required")
    fingerprints = {path.name: file_hash(path) for path in [model_path / "config.json", *weights]}
    identity = json.dumps({"files": fingerprints, "dtype": "float32", "backend": "transformers-sdpa"}, sort_keys=True)
    torch.manual_seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = AutoModelForCausalLM.from_pretrained(
        str(model_path), local_files_only=True, trust_remote_code=False,
        use_safetensors=True, dtype=torch.float32, attn_implementation="sdpa",
    ).to("cuda").eval()
    requests = make_workload("scan", count, seed, block_size)
    if max(max(r.tokens) for r in requests) >= model.config.vocab_size:
        raise ValueError("model vocabulary is too small for this workload")
    if max(len(r.tokens) for r in requests) > model.config.max_position_embeddings:
        raise ValueError("workload exceeds model context capacity")

    device = torch.cuda.get_device_name()
    inputs = {r.request_id: torch.tensor([r.tokens], device="cuda") for r in requests}
    oracles = {}
    runs = []
    all_correct = True
    policy_order_rng = random.Random(seed)
    with torch.inference_mode():
        # Same process-level warmup for every policy; no policy-cache entries.
        for _ in range(3):
            model(input_ids=inputs[requests[0].request_id], use_cache=False)
        torch.cuda.synchronize()
        for request in requests:
            output = model(input_ids=inputs[request.request_id], use_cache=False)
            oracles[request.request_id] = output.logits[:, -1, :].clone()
        del output
        torch.cuda.synchronize()

        for repeat in range(repeats):
            order = ["none", "lru", "arc", "prefix"]
            policy_order_rng.shuffle(order)
            for policy_name in order:
                store = BlockStore(policy_name, capacity, block_size, identity)
                records = []
                peak_host_bytes = 0
                gc.collect()
                torch.cuda.synchronize()
                baseline_allocated = torch.cuda.memory_allocated()
                torch.cuda.reset_peak_memory_stats()
                for request in requests:
                    record, host_bytes = _run_request(
                        model, inputs[request.request_id], oracles[request.request_id],
                        store, request, torch, DynamicCache,
                    )
                    all_correct = all_correct and record["correct"]
                    peak_host_bytes = max(peak_host_bytes, host_bytes)
                    records.append(record)
                elapsed = sum(r["serial_service_ms"] for r in records) / 1000
                runs.append({
                    "repeat": repeat,
                    "policy": policy_name,
                    "order_in_repeat": order,
                    "request_count": len(records),
                    "local_first_token_p50_ms": percentile([r["local_first_token_ms"] for r in records], 0.5),
                    "local_first_token_p95_ms": percentile([r["local_first_token_ms"] for r in records], 0.95),
                    "serial_processing_requests_per_second": len(records) / elapsed,
                    "cached_tokens": sum(r["cached_tokens"] for r in records),
                    "kv_loaded_bytes": sum(r["kv_loaded_bytes"] for r in records),
                    "kv_saved_bytes": sum(r["kv_saved_bytes"] for r in records),
                    "resident_host_kv_peak_bytes": peak_host_bytes,
                    "baseline_cuda_allocated_bytes": baseline_allocated,
                    "peak_cuda_allocated_bytes": torch.cuda.max_memory_allocated(),
                    "evictions": store.evictions,
                    "skipped_store_chunks": store.skipped_stores,
                    "correctness_passed": all(r["correct"] for r in records),
                    "records": records,
                })
                print(f"repeat={repeat} policy={policy_name} p95={runs[-1]['local_first_token_p95_ms']:.2f}ms correct={runs[-1]['correctness_passed']}", flush=True)
                del store

    baselines = {run["baseline_cuda_allocated_bytes"] for run in runs}
    return {
        "schema": 1,
        "kind": "real-cuda-transformers-serial-kv-offload",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "device": device,
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "python": platform.python_version(),
        "model_name": model_path.name,
        "model_parameter_count": sum(p.numel() for p in model.parameters()),
        "model_files_sha256": fingerprints,
        "seed": seed,
        "block_tokens": block_size,
        "capacity_chunks": capacity,
        "repeats": repeats,
        "dtype": "float32",
        "correctness_passed": all_correct,
        "trial_cuda_baselines_equal": len(baselines) == 1,
        "limits": [
            "Actual pretrained model and GPU KV tensors; independent Transformers harness, not vLLM engine validation.",
            "Synthetic token IDs; one predicted token per request, no task-quality, ITL or concurrent-serving claim.",
            "Local first-token timing includes lookup, restore and prefill; excludes model loading and validation.",
            "Serial service time additionally includes CPU KV stores and policy finalization; throughput excludes oracle checks.",
            "Each trial starts cold; policy order is shuffled per repeat; results are specific to this workload and hardware.",
            "Policy metadata is outside the identical chunk payload budget. vLLM adapter does not receive timing hints automatically.",
        ],
        "runs": runs,
    }

