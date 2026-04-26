"""
bench_scheduler.py — Benchmark 2: Scheduler fairness & queue latency under load.

Measures how FIFO vs Priority scheduling affects:
  - P99 latency
  - Queue wait time distribution
  - TTFT at different concurrency levels

Simulates a realistic mixed workload: some requests ask for few tokens
(short jobs), some ask for many (long jobs). Priority scheduler (SJF)
should complete short jobs faster; FIFO should be fairer overall.

Usage:
    # Run with FIFO (default):
    python bench_scheduler.py --scheduler fifo --output bench_fifo.json

    # Restart server with SCHEDULER=priority, then:
    python bench_scheduler.py --scheduler priority --output bench_priority.json
"""

import argparse
import asyncio
import json
import statistics
import time

import httpx

SERVER_URL = "http://localhost:8000"

SHORT_PROMPTS = [
    ("What is RAM?", 20),
    ("Define entropy.", 20),
    ("What is TCP?", 20),
    ("What is a mutex?", 20),
]

LONG_PROMPTS = [
    ("Explain how transformers work in detail, including attention mechanisms.", 120),
    ("Describe the Linux kernel scheduler and its scheduling classes.", 120),
]


async def send_request(client, prompt, max_tokens) -> dict:
    start = time.monotonic()
    try:
        resp = await client.post(
            f"{SERVER_URL}/generate/sync",
            json={"prompt": prompt, "max_tokens": max_tokens},
            timeout=180.0,
        )
        resp.raise_for_status()
        data = resp.json()
        data["wall_sec"] = time.monotonic() - start
        data["requested_max_tokens"] = max_tokens
        data["job_type"] = "short" if max_tokens <= 30 else "long"
        return data
    except Exception as e:
        return {"error": str(e), "wall_sec": time.monotonic() - start,
                "job_type": "short" if max_tokens <= 30 else "long"}


async def run_mixed_workload(concurrency: int = 6) -> list:
    """Fire a mix of short and long jobs concurrently."""
    tasks_spec = (SHORT_PROMPTS * 2 + LONG_PROMPTS)[:concurrency]

    async with httpx.AsyncClient() as client:
        # Warmup — retry once to absorb cold-start latency
        for attempt in range(2):
            w = await send_request(client, "Hello", 10)
            if w.get("status") == "done" and not w.get("error"):
                break
            if attempt == 1:
                err = w.get("error") or "(no error field — check server logs)"
                print(f"  [WARN] Warmup request may have failed: {err}")
                print(f"  [WARN] Continuing anyway — check server logs if metrics are empty.")

        tasks = [send_request(client, p, t) for p, t in tasks_spec]
        results = await asyncio.gather(*tasks, return_exceptions=True)

    valid = [r for r in results if r is not None and isinstance(r, dict) and "job_type" in r]
    errors = [r for r in valid if r.get("error") is not None]
    success = [r for r in valid if r.get("status") == "done" and r.get("error") is None]
    if errors:
        first_err = str(errors[0].get("error") or "unknown")
        print(f"  [WARN] {len(errors)}/{len(valid)} requests failed. "
              f"First error: {first_err[:120]}")
    print(f"  Requests: {len(success)} succeeded, {len(errors)} failed")
    return valid


def analyse(results: list, scheduler: str) -> dict:
    # Only include successful requests in stats
    ok = [r for r in results if r.get("status") == "done" and r.get("error") is None]
    short = [r for r in ok if r["job_type"] == "short"]
    long_ = [r for r in ok if r["job_type"] == "long"]

    def stats(group, key):
        vals = [r[key] for r in group if r.get(key) is not None]
        if not vals:
            return {}
        vals_sorted = sorted(vals)
        return {
            "mean": round(statistics.mean(vals), 3),
            "p50": round(vals_sorted[len(vals_sorted) // 2], 3),
            "p99": round(vals_sorted[max(0, int(len(vals_sorted) * 0.99) - 1)], 3),
            "min": round(min(vals), 3),
            "max": round(max(vals), 3),
        }

    return {
        "scheduler": scheduler,
        "short_jobs": {
            "count": len(short),
            "latency": stats(short, "total_latency_sec"),
            "ttft": stats(short, "ttft_sec"),
            "queue_wait": stats(short, "queue_wait_sec"),
        },
        "long_jobs": {
            "count": len(long_),
            "latency": stats(long_, "total_latency_sec"),
            "ttft": stats(long_, "ttft_sec"),
            "queue_wait": stats(long_, "queue_wait_sec"),
        },
        "overall": {
            "latency": stats(ok, "total_latency_sec"),
            "ttft": stats(ok, "ttft_sec"),
        },
    }


async def main(scheduler: str, output: str):
    print(f"\n{'='*60}")
    print(f"SCHEDULER BENCHMARK  |  scheduler={scheduler}")
    print(f"{'='*60}")

    async with httpx.AsyncClient() as client:
        try:
            h = await client.get(f"{SERVER_URL}/health", timeout=5.0)
            health = h.json()
            print(f"Server scheduler : {health.get('scheduler')}")
            print(f"Model            : {health.get('model', '').split('/')[-1]}")
        except Exception as e:
            print(f"Cannot reach server: {e}")
            return

    print(f"\nRunning mixed workload (short + long jobs concurrently)...\n")
    results = await run_mixed_workload(concurrency=6)

    analysis = analyse(results, scheduler)

    # Print summary
    print(f"  Short jobs ({analysis['short_jobs']['count']} requests, max_tokens=20):")
    lat = analysis["short_jobs"]["latency"]
    print(f"    Mean latency: {lat.get('mean')}s  |  P99: {lat.get('p99')}s")
    ttft = analysis["short_jobs"]["ttft"]
    print(f"    Mean TTFT:    {ttft.get('mean')}s")

    print(f"\n  Long jobs ({analysis['long_jobs']['count']} requests, max_tokens=120):")
    lat = analysis["long_jobs"]["latency"]
    print(f"    Mean latency: {lat.get('mean')}s  |  P99: {lat.get('p99')}s")

    print(f"\n  Overall P99 latency: {analysis['overall']['latency'].get('p99')}s")
    print(f"  Overall mean TTFT:   {analysis['overall']['ttft'].get('mean')}s")

    out = {"scheduler": scheduler, "model": health.get("model"), "analysis": analysis}
    with open(output, "w") as f:
        json.dump(out, f, indent=2)
    print(f"\n  Results saved → {output}")
    print(f"{'='*60}\n")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--scheduler", default="fifo")
    parser.add_argument("--output", default="bench_scheduler.json")
    args = parser.parse_args()
    asyncio.run(main(args.scheduler, args.output))