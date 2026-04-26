"""
queue.py — Thread-safe request queue.

Decouples the API layer (which receives requests at arbitrary times) from the
scheduler/batcher (which processes them in controlled bursts).

Design notes:
- Uses asyncio.Queue so both the FastAPI coroutines and the background
  scheduler loop can interact with it without blocking.
- Keeps a secondary dict for O(1) status lookups by request_id (the API
  needs to poll or await results without scanning the queue).
- The queue is intentionally unbounded here; in production you'd cap it and
  return 503 when full (backpressure).
"""

import asyncio
import time
from typing import Dict, Optional

from request import InferenceRequest, RequestStatus


class RequestQueue:
    def __init__(self, maxsize: int = 0):
        # asyncio.Queue is safe to use from coroutines; maxsize=0 means unbounded
        self._queue: asyncio.Queue[InferenceRequest] = asyncio.Queue(maxsize=maxsize)

        # Registry: request_id → InferenceRequest (all requests, any status)
        self._registry: Dict[str, InferenceRequest] = {}

        # Simple stats
        self._total_enqueued: int = 0
        self._total_dequeued: int = 0

    # ── Enqueue / Dequeue ───────────────────────────────────────────────────

    async def enqueue(self, request: InferenceRequest) -> None:
        """Add a request to the tail of the queue."""
        request.mark_queued()
        self._registry[request.request_id] = request
        self._total_enqueued += 1
        await self._queue.put(request)

    async def dequeue(self) -> InferenceRequest:
        """
        Block until a request is available and return it.
        Called by the scheduler loop.
        """
        req = await self._queue.get()
        self._total_dequeued += 1
        return req

    async def dequeue_batch(self, max_batch_size: int, timeout: float = 0.05) -> list[InferenceRequest]:
        """
        Collect up to `max_batch_size` requests, waiting at most `timeout`
        seconds for the queue to fill after the first item arrives.

        This is the key batching primitive:
        - We block indefinitely for the FIRST item (don't waste CPU spinning).
        - Once we have one item, we drain up to max_batch_size - 1 MORE items
          that are already in the queue (non-blocking), giving them `timeout`
          seconds to accumulate before we give up and process what we have.

        This models a real continuous-batching window: don't wait forever, but
        do amortize the GPU kernel launch cost across as many requests as
        possible.
        """
        batch: list[InferenceRequest] = []

        # Wait (possibly forever) for the first request
        first = await self._queue.get()
        self._total_dequeued += 1
        batch.append(first)

        # Drain additional requests up to the batch limit
        deadline = time.monotonic() + timeout
        while len(batch) < max_batch_size:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            try:
                req = await asyncio.wait_for(self._queue.get(), timeout=remaining)
                self._total_dequeued += 1
                batch.append(req)
            except asyncio.TimeoutError:
                break

        return batch

    # ── Status lookup ────────────────────────────────────────────────────────

    def get_request(self, request_id: str) -> Optional[InferenceRequest]:
        return self._registry.get(request_id)

    # ── Stats ────────────────────────────────────────────────────────────────

    @property
    def pending_count(self) -> int:
        """Number of requests currently waiting in the queue."""
        return self._queue.qsize()

    @property
    def stats(self) -> dict:
        return {
            "pending": self.pending_count,
            "total_enqueued": self._total_enqueued,
            "total_dequeued": self._total_dequeued,
        }
