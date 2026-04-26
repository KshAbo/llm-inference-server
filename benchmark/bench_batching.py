"""
bench_batching.py — Benchmark 1: Batching throughput & latency sweep.

Measures the core claim: "batching improves GPU utilisation."

Runs the server in both static and continuous batching modes across
batch sizes [1, 2, 4] and reports:
  - Tokens/sec for each configuration
  - Mean TTFT
  - Mean total latency

Usage (server must be running):
    # Terminal 1 — start server in static mode:
    BATCHING_MODE=static python main.py

    # Terminal 2 — run benchmark:
    python bench_batching.py --mode static --output bench_static.json

    # Then restart server in continuous mode and re-run:
    BATCHING_MODE=continuous python main.py
    python bench_batching.py --mode continuous --output bench_continuous.json

Results are saved as JSON for the CV summary script to consume.
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx

SERVER_URL = "http://localhost:8000"

# Fixed prompt and token count so results are comparable across runs
BENCH_PROMPT = (
    "Explain the architecture of a modern CPU pipeline, "
    "including fetch, decode, execute, and writeback stages."
)
BENCH_MAX_TOKENS = 80


async def send_one(client: httpx.AsyncClient) -> dict:
    start = time.monotonic()
    resp = await client.post(
        f"{SERVER_URL}/generate/sync",
        json={"prompt": BENCH_PROMPT, "max_tokens": BENCH_MAX_TOKENS},
        timeout=180.0,
    )
    resp.raise_for_status()
    data = resp.json()
    data["wall_sec"] = time.monotonic() - start
    return data


async def run_batch_size(n: int, warmup: int = 1) -> dict:
    """Send `n` concurrent requests and collect metrics."""

    async with httpx.AsyncClient() as client:
        # Warmup — not measured
        for _ in range(warmup):
            await send_one(client)

        # Measured run
        wall_start = time.monotonic()
        tasks = [send_one(client) for _ in range(n)]
        results = await asyncio.gather(*tasks, return_exceptions=True)
        total_wall = time.monotonic() - wall_start

    successes = [r for r in results if isinstance(r, dict) and "tokens_generated" in r]
    if not successes:
        return {"batch_size": n, "error": "all requests failed"}

    total_tokens = sum(r["tokens_generated"] for r in successes)
    latencies = [r["total_latency_sec"] for r in successes if r.get("total_latency_sec")]
    ttfts = [r["ttft_sec"] for r in successes if r.get("ttft_sec")]

    return {
        "batch_size": n,
        "n_requests": n,
        "n_success": len(successes),
        "total_wall_sec": round(total_wall, 3),
        "tokens_generated": total_tokens,
        "tokens_per_sec": round(total_tokens / total_wall, 1),
        "requests_per_sec": round(len(successes) / total_wall, 3),
        "latency_mean_sec": round(statistics.mean(latencies), 3) if latencies else None,
        "latency_max_sec": round(max(latencies), 3) if latencies else None,
        "ttft_mean_sec": round(statistics.mean(ttfts), 3) if ttfts else None,
    }


async def main(mode: str, output: str):
    print(f"\n{'='*60}")
    print(f"BATCHING BENCHMARK  |  mode={mode}")
    print(f"{'='*60}")
    print(f"Prompt tokens: ~{len(BENCH_PROMPT.split())} words  |  max_tokens={BENCH_MAX_TOKENS}")
    print()

    # Check server health
    async with httpx.AsyncClient() as client:
        try:
            h = await client.get(f"{SERVER_URL}/health", timeout=5.0)
            health = h.json()
            print(f"Server batching_mode : {health.get('batching_mode')}")
            print(f"Model                : {health.get('model', '').split('/')[-1]}")
            print(f"Device               : {health.get('device', {}).get('gpu_name', 'CPU')}")
            print()
        except Exception as e:
            print(f"[WARN] Could not reach server: {e}")
            return

    batch_sizes = [1, 2, 4]
    results = []

    for bs in batch_sizes:
        print(f"  Running batch_size={bs} ...", end=" ", flush=True)
        r = await run_batch_size(bs)
        results.append(r)
        print(f"  {r.get('tokens_per_sec', 'ERR')} tok/s   "
              f"lat={r.get('latency_mean_sec', '?')}s   "
              f"ttft={r.get('ttft_mean_sec', '?')}s")

    # Speedup vs batch_size=1
    baseline_tps = results[0].get("tokens_per_sec", 1)
    print(f"\n  Throughput speedup vs batch_size=1:")
    for r in results:
        tps = r.get("tokens_per_sec", 0)
        speedup = tps / baseline_tps if baseline_tps else 0
        print(f"    batch_size={r['batch_size']}:  {speedup:.2f}x")

    # Persist results
    out = {
        "mode": mode,
        "model": health.get("model", "unknown"),
        "gpu": health.get("device", {}).get("gpu_name", "unknown"),
        "results": results,
    }
    with open(output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Results saved → {output}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", default="continuous", help="Label for this run (static/continuous)")
    parser.add_argument("--output", default="bench_batching.json")
    args = parser.parse_args()
    asyncio.run(main(args.mode, args.output))
