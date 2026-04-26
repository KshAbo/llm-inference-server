"""
metrics.py — Observability and metrics collection.

Tracks:
  - TTFT (Time To First Token) per request
  - Total end-to-end latency per request
  - Queue wait time per request
  - Throughput (requests/sec)
  - Tokens/sec
  - Batch size distribution

Designed for in-process use (no external sink required), but structured so
you could fan out to Prometheus, OTLP, or a file easily.
"""

import logging
import statistics
import time
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, List, Optional

from request import InferenceRequest

logger = logging.getLogger(__name__)


@dataclass
class RequestMetric:
    request_id: str
    ttft_sec: Optional[float]
    total_latency_sec: Optional[float]
    queue_wait_sec: Optional[float]
    tokens_generated: int
    timestamp: float = field(default_factory=time.monotonic)


@dataclass
class BatchMetric:
    batch_size: int
    latency_sec: float
    tokens: int
    tokens_per_sec: float
    timestamp: float = field(default_factory=time.monotonic)


class MetricsCollector:
    """
    Accumulates metrics from the executor and provides summary statistics.

    Uses a rolling window (deque with maxlen) so memory stays bounded even
    for long-running servers.
    """

    def __init__(self, window: int = 1000):
        self._request_metrics: Deque[RequestMetric] = deque(maxlen=window)
        self._batch_metrics: Deque[BatchMetric] = deque(maxlen=window)
        self._server_start: float = time.monotonic()

    # ── Recording ─────────────────────────────────────────────────────────────

    def record_request(self, req: InferenceRequest) -> None:
        self._request_metrics.append(
            RequestMetric(
                request_id=req.request_id,
                ttft_sec=req.ttft,
                total_latency_sec=req.total_latency,
                queue_wait_sec=req.queue_wait,
                tokens_generated=req.tokens_generated,
            )
        )
        logger.info(
            f"[REQUEST] id={req.request_id[:8]} "
            f"latency={req.total_latency:.3f}s "
            f"ttft={req.ttft:.3f}s " if req.ttft else ""
            f"tokens={req.tokens_generated}"
        )

    def record_batch(self, batch_size: int, latency_sec: float, tokens: int) -> None:
        tps = tokens / latency_sec if latency_sec > 0 else 0
        self._batch_metrics.append(
            BatchMetric(
                batch_size=batch_size,
                latency_sec=latency_sec,
                tokens=tokens,
                tokens_per_sec=tps,
            )
        )
        logger.info(
            f"[BATCH] size={batch_size} latency={latency_sec:.3f}s "
            f"tokens={tokens} tok/s={tps:.1f}"
        )

    # ── Summary statistics ────────────────────────────────────────────────────

    def summary(self) -> dict:
        reqs = list(self._request_metrics)
        batches = list(self._batch_metrics)

        uptime = time.monotonic() - self._server_start

        def safe_mean(values):
            vals = [v for v in values if v is not None]
            return round(statistics.mean(vals), 4) if vals else None

        def safe_p99(values):
            vals = sorted(v for v in values if v is not None)
            if not vals:
                return None
            idx = max(0, int(len(vals) * 0.99) - 1)
            return round(vals[idx], 4)

        ttfts = [r.ttft_sec for r in reqs]
        latencies = [r.total_latency_sec for r in reqs]
        queue_waits = [r.queue_wait_sec for r in reqs]
        all_tps = [b.tokens_per_sec for b in batches]
        batch_sizes = [b.batch_size for b in batches]

        total_tokens = sum(r.tokens_generated for r in reqs)
        total_requests = len(reqs)
        rps = total_requests / uptime if uptime > 0 else 0

        return {
            "uptime_sec": round(uptime, 2),
            "total_requests": total_requests,
            "requests_per_sec": round(rps, 3),
            "latency": {
                "mean_sec": safe_mean(latencies),
                "p99_sec": safe_p99(latencies),
            },
            "ttft": {
                "mean_sec": safe_mean(ttfts),
                "p99_sec": safe_p99(ttfts),
            },
            "queue_wait": {
                "mean_sec": safe_mean(queue_waits),
            },
            "throughput": {
                "total_tokens": total_tokens,
                "mean_tokens_per_sec": safe_mean(all_tps),
                "peak_tokens_per_sec": round(max(all_tps), 2) if all_tps else None,
            },
            "batching": {
                "total_batches": len(batches),
                "mean_batch_size": safe_mean(batch_sizes),
            },
        }

    def print_summary(self) -> None:
        """Pretty-print a summary to stdout / logs."""
        s = self.summary()
        logger.info("=" * 60)
        logger.info("METRICS SUMMARY")
        logger.info("=" * 60)
        logger.info(f"  Uptime:            {s['uptime_sec']}s")
        logger.info(f"  Total requests:    {s['total_requests']}")
        logger.info(f"  Requests/sec:      {s['requests_per_sec']}")
        logger.info(f"  Mean latency:      {s['latency']['mean_sec']}s")
        logger.info(f"  P99 latency:       {s['latency']['p99_sec']}s")
        logger.info(f"  Mean TTFT:         {s['ttft']['mean_sec']}s")
        logger.info(f"  Mean queue wait:   {s['queue_wait']['mean_sec']}s")
        logger.info(f"  Mean tokens/sec:   {s['throughput']['mean_tokens_per_sec']}")
        logger.info(f"  Peak tokens/sec:   {s['throughput']['peak_tokens_per_sec']}")
        logger.info(f"  Mean batch size:   {s['batching']['mean_batch_size']}")
        logger.info("=" * 60)
