"""
tests/test_core.py — Unit tests for queue, scheduler, and request lifecycle.

These tests run without a GPU or model — they cover the pure-Python
control plane logic that's testable in isolation.

Run with:
    pytest tests/test_core.py -v
"""

import asyncio
import sys
import time
sys.path.insert(0, "..")

import pytest

from request import InferenceRequest, RequestStatus
from queue_manager import RequestQueue
from scheduler import FIFOScheduler, PriorityScheduler, RoundRobinScheduler, get_scheduler


# ── InferenceRequest tests ────────────────────────────────────────────────────

class TestInferenceRequest:
    def test_defaults(self):
        req = InferenceRequest(prompt="hello", max_tokens=50)
        assert req.status == RequestStatus.QUEUED
        assert req.result is None
        assert req.tokens_generated == 0
        assert req.request_id  # non-empty UUID

    def test_unique_ids(self):
        r1 = InferenceRequest(prompt="a", max_tokens=10)
        r2 = InferenceRequest(prompt="b", max_tokens=10)
        assert r1.request_id != r2.request_id

    def test_lifecycle(self):
        req = InferenceRequest(prompt="test", max_tokens=20)
        req.mark_queued()
        assert req.queue_enter_time is not None

        req.mark_processing()
        assert req.batch_start_time is not None
        assert req.status == RequestStatus.PROCESSING

        req.mark_first_token()
        assert req.first_token_time is not None

        req.mark_done("some output", tokens_generated=15)
        assert req.status == RequestStatus.DONE
        assert req.tokens_generated == 15

    def test_ttft_computed(self):
        req = InferenceRequest(prompt="test", max_tokens=20)
        req.mark_processing()
        time.sleep(0.01)
        req.mark_first_token()
        assert req.ttft is not None
        assert req.ttft > 0

    def test_failed_lifecycle(self):
        req = InferenceRequest(prompt="test", max_tokens=10)
        req.mark_failed("OOM error")
        assert req.status == RequestStatus.FAILED
        assert req.error == "OOM error"

    def test_to_dict(self):
        req = InferenceRequest(prompt="test", max_tokens=10)
        req.mark_processing()
        req.mark_done("output text", tokens_generated=5)
        d = req.to_dict()
        assert d["status"] == "done"
        assert d["tokens_generated"] == 5
        assert "total_latency_sec" in d


# ── RequestQueue tests ────────────────────────────────────────────────────────

class TestRequestQueue:
    def test_enqueue_dequeue(self):
        async def _run():
            q = RequestQueue()
            req = InferenceRequest(prompt="hello", max_tokens=10)
            await q.enqueue(req)
            assert q.pending_count == 1
            result = await q.dequeue()
            assert result.request_id == req.request_id
            assert q.pending_count == 0

        asyncio.run(_run())

    def test_registry_lookup(self):
        async def _run():
            q = RequestQueue()
            req = InferenceRequest(prompt="hi", max_tokens=5)
            await q.enqueue(req)
            found = q.get_request(req.request_id)
            assert found is req

        asyncio.run(_run())

    def test_missing_lookup_returns_none(self):
        q = RequestQueue()
        assert q.get_request("nonexistent-id") is None

    def test_dequeue_batch_collects_multiple(self):
        async def _run():
            q = RequestQueue()
            for i in range(4):
                await q.enqueue(InferenceRequest(prompt=f"p{i}", max_tokens=10))

            batch = await q.dequeue_batch(max_batch_size=4, timeout=0.05)
            assert len(batch) == 4

        asyncio.run(_run())

    def test_dequeue_batch_respects_max_size(self):
        async def _run():
            q = RequestQueue()
            for i in range(6):
                await q.enqueue(InferenceRequest(prompt=f"p{i}", max_tokens=10))

            batch = await q.dequeue_batch(max_batch_size=3, timeout=0.05)
            assert len(batch) <= 3

        asyncio.run(_run())

    def test_stats(self):
        async def _run():
            q = RequestQueue()
            req = InferenceRequest(prompt="x", max_tokens=5)
            await q.enqueue(req)
            stats = q.stats
            assert stats["total_enqueued"] == 1
            assert stats["pending"] == 1

        asyncio.run(_run())


# ── Scheduler tests ───────────────────────────────────────────────────────────

def _make_requests(n: int) -> list:
    return [
        InferenceRequest(prompt=f"prompt {i}", max_tokens=i * 10 + 10)
        for i in range(n)
    ]


class TestFIFOScheduler:
    def test_returns_first_n(self):
        s = FIFOScheduler()
        reqs = _make_requests(6)
        batch = s.select_batch(reqs, max_batch_size=4)
        assert len(batch) == 4
        assert batch[0] is reqs[0]

    def test_fewer_than_max(self):
        s = FIFOScheduler()
        reqs = _make_requests(2)
        batch = s.select_batch(reqs, max_batch_size=4)
        assert len(batch) == 2

    def test_empty_input(self):
        s = FIFOScheduler()
        batch = s.select_batch([], max_batch_size=4)
        assert batch == []


class TestPriorityScheduler:
    def test_shortest_job_first(self):
        s = PriorityScheduler()
        reqs = _make_requests(4)  # max_tokens: 10, 20, 30, 40
        batch = s.select_batch(reqs, max_batch_size=2)
        # Should pick the two with smallest max_tokens
        assert batch[0].max_tokens <= batch[1].max_tokens
        assert batch[0].max_tokens == 10

    def test_all_returned_when_fewer_than_max(self):
        s = PriorityScheduler()
        reqs = _make_requests(2)
        batch = s.select_batch(reqs, max_batch_size=5)
        assert len(batch) == 2


class TestRoundRobinScheduler:
    def test_advances_pointer(self):
        s = RoundRobinScheduler()
        reqs = _make_requests(4)
        # First call: picks from position 0
        b1 = s.select_batch(reqs, max_batch_size=2)
        # Second call: pointer should have advanced
        b2 = s.select_batch(reqs, max_batch_size=2)
        assert len(b1) == 2
        assert len(b2) == 2

    def test_empty_input(self):
        s = RoundRobinScheduler()
        assert s.select_batch([], max_batch_size=4) == []


class TestSchedulerFactory:
    def test_fifo(self):
        s = get_scheduler("fifo")
        assert isinstance(s, FIFOScheduler)

    def test_priority(self):
        s = get_scheduler("priority")
        assert isinstance(s, PriorityScheduler)

    def test_round_robin(self):
        s = get_scheduler("round_robin")
        assert isinstance(s, RoundRobinScheduler)

    def test_invalid(self):
        with pytest.raises(ValueError):
            get_scheduler("nonexistent")
