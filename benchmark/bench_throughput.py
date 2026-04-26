"""
bench_throughput.py — Benchmark 3: Sustained throughput + VRAM pressure.

Runs a sustained load for N seconds and measures:
  - Steady-state tokens/sec
  - Peak vs mean VRAM usage
  - Request completion rate over time

This is the "can it actually run in production" benchmark — it demonstrates
the server doesn't degrade or OOM under continuous load.

Usage:
    python bench_throughput.py --duration 60 --concurrency 4 --output bench_throughput.json
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx

SERVER_URL = "http://localhost:8000"

PROMPTS = [
    ("Explain how the Linux virtual memory subsystem works.", 64),
    ("What is the difference between L1, L2, and L3 cache?", 64),
    ("Describe how CUDA streams enable GPU parallelism.", 64),
    ("What is NUMA and why does it matter for HPC?", 64),
    ("Explain the OSI model layers briefly.", 50),
    ("What is a context switch?", 40),
    ("How does paging work in an OS?", 50),
    ("What are SIMD instructions used for?", 40),
]

_prompt_idx = 0
_lock = asyncio.Lock()


async def next_prompt():
    global _prompt_idx
    async with _lock:
        p = PROMPTS[_prompt_idx % len(PROMPTS)]
        _prompt_idx += 1
        return p


async def worker(client: httpx.AsyncClient, results: list, stop_event: asyncio.Event):
    """Keep sending requests until stop_event is set."""
    while not stop_event.is_set():
        prompt, max_tokens = await next_prompt()
        start = time.monotonic()
        try:
            resp = await client.post(
                f"{SERVER_URL}/generate/sync",
                json={"prompt": prompt, "max_tokens": max_tokens},
                timeout=120.0,
            )
            resp.raise_for_status()
            data = resp.json()
            data["wall_sec"] = time.monotonic() - start
            results.append(data)
        except Exception as e:
            results.append({"error": str(e), "wall_sec": time.monotonic() - start})


async def poll_metrics(snapshots: list, stop_event: asyncio.Event, interval: float = 5.0):
    """Periodically snapshot /metrics while the load test runs."""
    async with httpx.AsyncClient() as client:
        while not stop_event.is_set():
            try:
                r = await client.get(f"{SERVER_URL}/metrics", timeout=3.0)
                snap = r.json()
                snap["_snapshot_time"] = time.monotonic()
                snapshots.append(snap)
            except Exception:
                pass
            await asyncio.sleep(interval)


async def main(duration: int, concurrency: int, output: str):
    print(f"\n{'='*60}")
    print(f"SUSTAINED THROUGHPUT BENCHMARK")
    print(f"  Duration:    {duration}s")
    print(f"  Concurrency: {concurrency} workers")
    print(f"{'='*60}\n")

    async with httpx.AsyncClient() as client:
        try:
            h = await client.get(f"{SERVER_URL}/health", timeout=5.0)
            health = h.json()
            print(f"  Model  : {health.get('model', '').split('/')[-1]}")
            print(f"  GPU    : {health.get('device', {}).get('gpu_name', 'CPU')}")
            vram_total = health.get("device", {}).get("vram_total_gb", "?")
            vram_used = health.get("device", {}).get("vram_used_gb", "?")
            print(f"  VRAM   : {vram_used} GB used / {vram_total} GB total (at idle)\n")
        except Exception as e:
            print(f"Cannot reach server: {e}")
            return

    results = []
    snapshots = []
    stop_event = asyncio.Event()

    async with httpx.AsyncClient() as client:
        # Warmup
        print("  Warming up...", end=" ", flush=True)
        for _ in range(min(concurrency, 2)):
            await client.post(
                f"{SERVER_URL}/generate/sync",
                json={"prompt": "Hello", "max_tokens": 10},
                timeout=30.0,
            )
        print("done\n")

        print(f"  Running {duration}s sustained load...")
        wall_start = time.monotonic()

        workers = [asyncio.create_task(worker(client, results, stop_event))
                   for _ in range(concurrency)]
        metrics_task = asyncio.create_task(poll_metrics(snapshots, stop_event))

        await asyncio.sleep(duration)
        stop_event.set()
        await asyncio.gather(*workers, return_exceptions=True)
        metrics_task.cancel()

    total_wall = time.monotonic() - wall_start
    successes = [r for r in results if "tokens_generated" in r]
    total_tokens = sum(r["tokens_generated"] for r in successes)
    latencies = [r["total_latency_sec"] for r in successes if r.get("total_latency_sec")]
    ttfts = [r["ttft_sec"] for r in successes if r.get("ttft_sec")]

    rps = len(successes) / total_wall
    tps = total_tokens / total_wall

    print(f"\n  {'─'*50}")
    print(f"  RESULTS")
    print(f"  {'─'*50}")
    print(f"  Requests completed : {len(successes)} / {len(results)}")
    print(f"  Total tokens       : {total_tokens}")
    print(f"  Throughput         : {rps:.2f} req/s  |  {tps:.1f} tok/s")
    if latencies:
        print(f"  Latency mean       : {statistics.mean(latencies):.3f}s")
        print(f"  Latency P99        : {sorted(latencies)[max(0, int(len(latencies)*0.99)-1)]:.3f}s")
    if ttfts:
        print(f"  TTFT mean          : {statistics.mean(ttfts):.3f}s")
    print(f"  {'─'*50}\n")

    out = {
        "config": {
            "duration_sec": duration,
            "concurrency": concurrency,
            "model": health.get("model"),
            "gpu": health.get("device", {}).get("gpu_name"),
            "vram_total_gb": health.get("device", {}).get("vram_total_gb"),
        },
        "results": {
            "requests_completed": len(successes),
            "requests_total": len(results),
            "total_tokens": total_tokens,
            "tokens_per_sec": round(tps, 2),
            "requests_per_sec": round(rps, 3),
            "latency_mean_sec": round(statistics.mean(latencies), 3) if latencies else None,
            "latency_p99_sec": round(sorted(latencies)[max(0, int(len(latencies)*0.99)-1)], 3) if latencies else None,
            "ttft_mean_sec": round(statistics.mean(ttfts), 3) if ttfts else None,
        },
        "metric_snapshots": snapshots,
    }

    with open(output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"  Results saved → {output}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--duration", type=int, default=60)
    parser.add_argument("--concurrency", type=int, default=4)
    parser.add_argument("--output", default="bench_throughput.json")
    args = parser.parse_args()
    asyncio.run(main(args.duration, args.concurrency, args.output))
