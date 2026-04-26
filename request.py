"""
request.py — Core request data model.

Every inference request is represented as an InferenceRequest object that
travels through the pipeline: API → Queue → Scheduler → Batcher → Executor.
"""

import uuid
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional


class RequestStatus(str, Enum):
    QUEUED = "queued"
    PROCESSING = "processing"
    DONE = "done"
    FAILED = "failed"


@dataclass
class InferenceRequest:
    """
    Represents a single user inference request.

    Tracks full lifecycle timing so we can compute TTFT, total latency, etc.
    """

    prompt: str
    max_tokens: int

    # Identity
    request_id: str = field(default_factory=lambda: str(uuid.uuid4()))

    # Lifecycle timestamps
    arrival_time: float = field(default_factory=time.monotonic)
    queue_enter_time: Optional[float] = None   # When it entered the queue
    batch_start_time: Optional[float] = None   # When its batch started executing
    first_token_time: Optional[float] = None   # TTFT anchor
    completion_time: Optional[float] = None    # When generation finished

    # State
    status: RequestStatus = RequestStatus.QUEUED
    result: Optional[str] = None
    error: Optional[str] = None

    # Derived from execution
    tokens_generated: int = 0

    def mark_queued(self):
        self.queue_enter_time = time.monotonic()
        self.status = RequestStatus.QUEUED

    def mark_processing(self):
        self.batch_start_time = time.monotonic()
        self.status = RequestStatus.PROCESSING

    def mark_first_token(self):
        if self.first_token_time is None:
            self.first_token_time = time.monotonic()

    def mark_done(self, result: str, tokens_generated: int):
        self.completion_time = time.monotonic()
        self.status = RequestStatus.DONE
        self.result = result
        self.tokens_generated = tokens_generated

    def mark_failed(self, error: str):
        self.completion_time = time.monotonic()
        self.status = RequestStatus.FAILED
        self.error = error

    # ── Metric helpers ──────────────────────────────────────────────────────

    @property
    def ttft(self) -> Optional[float]:
        """Time To First Token (seconds). None if not yet available."""
        if self.first_token_time and self.batch_start_time:
            return self.first_token_time - self.batch_start_time
        return None

    @property
    def total_latency(self) -> Optional[float]:
        """End-to-end latency from arrival to completion (seconds)."""
        if self.completion_time:
            return self.completion_time - self.arrival_time
        return None

    @property
    def queue_wait(self) -> Optional[float]:
        """Time spent waiting in the queue before being batched."""
        if self.batch_start_time and self.arrival_time:
            return self.batch_start_time - self.arrival_time
        return None

    def to_dict(self) -> dict:
        return {
            "request_id": self.request_id,
            "status": self.status.value,
            "result": self.result,
            "error": self.error,
            "tokens_generated": self.tokens_generated,
            "ttft_sec": round(self.ttft, 4) if self.ttft else None,
            "total_latency_sec": round(self.total_latency, 4) if self.total_latency else None,
            "queue_wait_sec": round(self.queue_wait, 4) if self.queue_wait else None,
        }
