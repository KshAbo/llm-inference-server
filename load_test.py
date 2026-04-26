"""
load_test.py — Concurrent load test to demonstrate batching benefits.

Sends N requests concurrently to the /generate/sync endpoint and measures:
  - Individual latencies
  - Overall throughput
  - Effective tokens/sec

Usage:
    # Start the server first:
    python main.py

    # Then in another terminal:
    python load_test.py --n 8 --max-tokens 64

Arguments:
    --n           Number of concurrent requests (default: 8)
    --max-tokens  max_tokens per request (default: 64)
    --url         Server URL (default: http://localhost:8000)
    --mode        "concurrent" or "sequential" (default: concurrent)
"""

import argparse
import asyncio
import statistics
import time

import httpx


PROMPTS = [
    "Explain the concept of entropy in thermodynamics.",
    "What is the difference between RAM and storage?",
    "Describe how neural networks learn.",
    "What causes the seasons on Earth?",
    "How does a compiler differ from an interpreter?",
    "Explain what a hash function does.",
    "What is the purpose of an operating system?",
    "Describe the water cycle briefly.",
    "What is gradient descent?",
    "How does TCP ensure reliable delivery?",
    "Explain recursion with a simple example.",
    "What is the difference between a process and a thread?",
]


async def send_request(client: httpx.AsyncClient, prompt: str, max_tokens: int, url: str) -> dict:
    start = time.monotonic()
    try:
        resp = await client.post(
            f"{url}/generate/sync",
            json={"prompt": prompt, "max_tokens": max_tokens},
            timeout=120.0,
        )
        resp.raise_for_status()
        data = resp.json()
        wall_time = time.monotonic() - start
        data["wall_time"] = wall_time
        return data
    except Exception as e:
        return {"error": str(e), "wall_time": time.monotonic() - start}


async def run_concurrent(n: int, max_tokens: int, url: str):
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(n)]

    print(f"\n{'='*60}")
    print(f"CONCURRENT LOAD TEST")
    print(f"  Requests:   {n}")
    print(f"  max_tokens: {max_tokens}")
    print(f"  Server:     {url}")
    print(f"{'='*60}\n")

    async with httpx.AsyncClient() as client:
        wall_start = time.monotonic()
        tasks = [send_request(client, p, max_tokens, url) for p in prompts]
        results = await asyncio.gather(*tasks)
        total_wall = time.monotonic() - wall_start

    _print_results(results, total_wall, n, max_tokens)


async def run_sequential(n: int, max_tokens: int, url: str):
    prompts = [PROMPTS[i % len(PROMPTS)] for i in range(n)]

    print(f"\n{'='*60}")
    print(f"SEQUENTIAL LOAD TEST")
    print(f"  Requests:   {n}")
    print(f"  max_tokens: {max_tokens}")
    print(f"  Server:     {url}")
    print(f"{'='*60}\n")

    async with httpx.AsyncClient() as client:
        wall_start = time.monotonic()
        results = []
        for p in prompts:
            r = await send_request(client, p, max_tokens, url)
            results.append(r)
            status = "✓" if "result" in r else "✗"
            print(f"  {status} {r.get('wall_time', 0):.2f}s  tokens={r.get('tokens_generated', 0)}")
        total_wall = time.monotonic() - wall_start

    _print_results(results, total_wall, n, max_tokens)


def _print_results(results, total_wall, n, max_tokens):
    successes = [r for r in results if r.get("status") == "done" and "error" not in r]
    failures  = [r for r in results if "error" in r and r["error"] is not None]

    latencies = [r["wall_time"] for r in successes]
    server_latencies = [r["total_latency_sec"] for r in successes if r.get("total_latency_sec")]
    ttfts = [r["ttft_sec"] for r in successes if r.get("ttft_sec")]
    tokens = [r.get("tokens_generated", 0) for r in successes]
    total_tokens = sum(tokens)

    print(f"\n{'─'*60}")
    print(f"RESULTS")
    print(f"{'─'*60}")
    print(f"  Succeeded:         {len(successes)} / {n}")
    print(f"  Failed:            {len(failures)}")
    print(f"  Total wall time:   {total_wall:.2f}s")
    print(f"  Effective RPS:     {len(successes) / total_wall:.2f}")
    print(f"  Total tokens:      {total_tokens}")
    print(f"  Tokens/sec:        {total_tokens / total_wall:.1f}")

    if latencies:
        print(f"\n  Client-side latency (wall clock per request):")
        print(f"    mean:  {statistics.mean(latencies):.3f}s")
        print(f"    min:   {min(latencies):.3f}s")
        print(f"    max:   {max(latencies):.3f}s")
        if len(latencies) > 1:
            print(f"    stdev: {statistics.stdev(latencies):.3f}s")

    if server_latencies:
        print(f"\n  Server-side latency (queue entry → completion):")
        print(f"    mean:  {statistics.mean(server_latencies):.3f}s")
        print(f"    p99:   {sorted(server_latencies)[int(len(server_latencies)*0.99)-1]:.3f}s")

    if ttfts:
        print(f"\n  TTFT (Time to First Token):")
        print(f"    mean:  {statistics.mean(ttfts):.3f}s")

    if failures:
        print(f"\n  Errors:")
        for f in failures[:3]:
            print(f"    {f['error']}")

    print(f"{'─'*60}")


def main():
    parser = argparse.ArgumentParser(description="LLM Inference Server Load Test")
    parser.add_argument("--n", type=int, default=8, help="Number of requests")
    parser.add_argument("--max-tokens", type=int, default=64, help="Tokens per request")
    parser.add_argument("--url", default="http://localhost:8000", help="Server URL")
    parser.add_argument("--mode", choices=["concurrent", "sequential"], default="concurrent")
    args = parser.parse_args()

    if args.mode == "concurrent":
        asyncio.run(run_concurrent(args.n, args.max_tokens, args.url))
    else:
        asyncio.run(run_sequential(args.n, args.max_tokens, args.url))


if __name__ == "__main__":
    main()