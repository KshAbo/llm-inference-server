"""
bench_summary.py — Reads all benchmark output JSONs and prints a clean
summary table you can use to fill in your CV points.

Usage (after running all three benchmarks):
    python bench_summary.py
"""

import json
import os
import sys


def load(path):
    if not os.path.exists(path):
        return None
    with open(path) as f:
        return json.load(f)


def section(title):
    print(f"\n{'='*62}")
    print(f"  {title}")
    print(f"{'='*62}")


def main():
    batching_static   = load("bench_static.json")
    batching_cont     = load("bench_continuous.json")
    throughput        = load("bench_throughput.json")
    sched_fifo        = load("bench_fifo.json")
    sched_priority    = load("bench_priority.json")

    section("BENCHMARK SUMMARY  —  fill these into your CV")

    # ── Batching comparison ───────────────────────────────────────────────
    print("\n[1] BATCHING — tokens/sec by batch size")
    print(f"  {'Mode':<14} {'batch=1':>10} {'batch=2':>10} {'batch=4':>10}  speedup(1→4)")

    for label, data in [("Static", batching_static), ("Continuous", batching_cont)]:
        if data is None:
            print(f"  {label:<14}  (run bench_batching.py --mode {label.lower()} --output bench_{label.lower()}.json)")
            continue
        results = {r["batch_size"]: r for r in data["results"]}
        b1 = results.get(1, {}).get("tokens_per_sec", "?")
        b2 = results.get(2, {}).get("tokens_per_sec", "?")
        b4 = results.get(4, {}).get("tokens_per_sec", "?")
        speedup = f"{float(b4)/float(b1):.1f}x" if isinstance(b1, (int,float)) and isinstance(b4,(int,float)) else "?"
        print(f"  {label:<14} {str(b1):>10} {str(b2):>10} {str(b4):>10}  {speedup}")

    # ── Continuous vs Static headline ─────────────────────────────────────
    print("\n  Continuous batching advantage (batch=4):")
    if batching_static and batching_cont:
        s_tps = {r["batch_size"]: r["tokens_per_sec"] for r in batching_static["results"]}
        c_tps = {r["batch_size"]: r["tokens_per_sec"] for r in batching_cont["results"]}
        if 4 in s_tps and 4 in c_tps:
            gain = (c_tps[4] - s_tps[4]) / s_tps[4] * 100
            print(f"    Static  batch=4: {s_tps[4]} tok/s")
            print(f"    Cont.   batch=4: {c_tps[4]} tok/s  (+{gain:.0f}%)")
    else:
        print("    (data not available yet)")

    # ── TTFT by batch size ────────────────────────────────────────────────
    print("\n[2] TTFT (Time To First Token)")
    if batching_cont:
        for r in batching_cont["results"]:
            print(f"    batch_size={r['batch_size']}:  {r.get('ttft_mean_sec', '?')}s")
    else:
        print("    (run bench_batching.py first)")

    # ── Sustained throughput ──────────────────────────────────────────────
    print("\n[3] SUSTAINED THROUGHPUT")
    if throughput:
        cfg = throughput["config"]
        res = throughput["results"]
        print(f"    GPU              : {cfg.get('gpu', '?')}")
        print(f"    Model            : {cfg.get('model','?').split('/')[-1]}")
        print(f"    Concurrency      : {cfg.get('concurrency')} workers, {cfg.get('duration_sec')}s")
        print(f"    Requests/sec     : {res.get('requests_per_sec')}")
        print(f"    Tokens/sec       : {res.get('tokens_per_sec')}")
        print(f"    Mean latency     : {res.get('latency_mean_sec')}s")
        print(f"    P99 latency      : {res.get('latency_p99_sec')}s")
        print(f"    Mean TTFT        : {res.get('ttft_mean_sec')}s")
    else:
        print("    (run bench_throughput.py first)")

    # ── Scheduler comparison ──────────────────────────────────────────────
    print("\n[4] SCHEDULER — short-job latency under mixed workload")
    print(f"  {'Scheduler':<12} {'Short mean lat':>16} {'Short P99 lat':>14} {'Long mean lat':>14}")
    for label, data in [("FIFO", sched_fifo), ("Priority", sched_priority)]:
        if data is None:
            print(f"  {label:<12}  (run bench_scheduler.py --scheduler {label.lower()})")
            continue
        a = data["analysis"]
        sl = a["short_jobs"]["latency"]
        ll = a["long_jobs"]["latency"]
        print(f"  {label:<12} {str(sl.get('mean','?')):>16} {str(sl.get('p99','?')):>14} {str(ll.get('mean','?')):>14}")

    # ── CV copy-paste section ─────────────────────────────────────────────
    section("CV POINTS TEMPLATE  (fill in YOUR numbers from above)")

    print("""
  Paste this into your CV Projects section and replace the [X] placeholders:

  ─────────────────────────────────────────────────────────────
  Mini LLM Inference Server
  ─────────────────────────────────────────────────────────────

  • Built a production-style async inference server (FastAPI +
    asyncio) for single-GPU LLM serving, targeting the RTX 4060
    (8 GB VRAM), with explicit separation of API, queueing,
    scheduling, and execution layers.

  • Implemented and benchmarked static vs. continuous batching;
    continuous batching improved sustained throughput by [X]%
    at batch size 4, reaching [X] tokens/sec on TinyLlama-1.1B
    (FP16) with mean TTFT of [X] ms.

  • Designed a pluggable scheduler interface (FIFO, shortest-job-
    first, round-robin); priority scheduling reduced mean latency
    for short jobs by [X]% vs FIFO under a mixed workload.

  • Demonstrated stable multi-user serving at [X] req/s and
    [X] tok/s sustained over 60s with [X] concurrent clients
    and P99 latency of [X] s, within 8 GB VRAM budget.

  • Modelled prefill/decode phase separation and KV cache memory
    constraints; quantisation support (FP16/INT8/INT4) via
    BitsAndBytes for larger model compatibility.

  ─────────────────────────────────────────────────────────────
""")


if __name__ == "__main__":
    main()
