"""
scheduler.py — Scheduling policies for the inference server.

The scheduler sits between the queue and the batch builder. It decides:
  1. Which requests to promote into the next batch.
  2. In what order (FIFO, priority, etc.)

All schedulers implement the same interface so they're interchangeable.

In a real system (vLLM-style) the scheduler also manages KV-cache slots,
preemption, and swap-in/swap-out. We keep it simpler here but structure it
so those concerns could be layered in.
"""

from abc import ABC, abstractmethod
from typing import List

from request import InferenceRequest


class BaseScheduler(ABC):
    """Abstract base — all schedulers must implement `select_batch`."""

    @abstractmethod
    def select_batch(
        self,
        candidates: List[InferenceRequest],
        max_batch_size: int,
    ) -> List[InferenceRequest]:
        """
        Given a list of candidate requests (already dequeued), return the
        subset that should form the next batch.

        Remaining candidates (if any) are the caller's responsibility to
        re-queue or carry over.
        """
        ...

    @property
    def name(self) -> str:
        return self.__class__.__name__


class FIFOScheduler(BaseScheduler):
    """
    First-In First-Out — simplest and fairest for latency.

    Requests are served in strict arrival order. No request starves, but
    a single long request can delay shorter ones behind it (head-of-line
    blocking). This is the baseline for every real system.
    """

    def select_batch(
        self,
        candidates: List[InferenceRequest],
        max_batch_size: int,
    ) -> List[InferenceRequest]:
        # Already sorted by arrival because the queue is FIFO; just cap size.
        return candidates[:max_batch_size]


class PriorityScheduler(BaseScheduler):
    """
    Priority scheduling based on max_tokens (shortest-job-first).

    Requests asking for fewer tokens are promoted first. This maximises
    throughput (more requests complete per unit time) at the cost of
    potentially starving high-token requests — a classic SJF tradeoff.

    In production you'd use a real priority signal (SLA tier, user type, etc.)
    """

    def select_batch(
        self,
        candidates: List[InferenceRequest],
        max_batch_size: int,
    ) -> List[InferenceRequest]:
        sorted_candidates = sorted(candidates, key=lambda r: r.max_tokens)
        return sorted_candidates[:max_batch_size]


class RoundRobinScheduler(BaseScheduler):
    """
    Round-robin across requests, cycling through them in order.

    Useful for demonstrating fairness when request sizes vary widely. Each
    scheduling round picks the next request in a rotating pointer, so no
    single user can monopolise the GPU even if they have many queued requests.
    """

    def __init__(self):
        self._pointer: int = 0

    def select_batch(
        self,
        candidates: List[InferenceRequest],
        max_batch_size: int,
    ) -> List[InferenceRequest]:
        if not candidates:
            return []

        n = len(candidates)
        selected = []
        seen = set()

        for _ in range(min(max_batch_size, n)):
            idx = self._pointer % n
            if idx not in seen:
                selected.append(candidates[idx])
                seen.add(idx)
            self._pointer = (self._pointer + 1) % n

        return selected


# ── Factory ──────────────────────────────────────────────────────────────────

SCHEDULER_REGISTRY = {
    "fifo": FIFOScheduler,
    "priority": PriorityScheduler,
    "round_robin": RoundRobinScheduler,
}


def get_scheduler(name: str) -> BaseScheduler:
    """Instantiate a scheduler by name string."""
    cls = SCHEDULER_REGISTRY.get(name.lower())
    if cls is None:
        raise ValueError(
            f"Unknown scheduler '{name}'. Choose from: {list(SCHEDULER_REGISTRY)}"
        )
    return cls()
