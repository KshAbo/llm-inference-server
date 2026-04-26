"""
api.py — FastAPI HTTP layer.

Endpoints:
  POST /generate          — Submit a generation request (async, returns immediately)
  GET  /request/{id}      — Poll for result by request_id
  POST /generate/sync     — Submit and wait for result (convenience, for testing)
  GET  /metrics           — Live metrics summary
  GET  /health            — Health check + device info

Design notes
────────────
The API layer is intentionally thin. It:
  1. Validates input.
  2. Creates an InferenceRequest.
  3. Enqueues it.
  4. Returns the request_id immediately (async flow) or polls until done (sync).

It does NOT touch the model, the scheduler, or the batcher — those are the
executor's domain. This separation means the API can scale independently
(e.g. multiple API workers behind a load balancer, single executor process).

Async vs sync endpoint
───────────────────────
POST /generate returns immediately with a request_id. The client polls
GET /request/{id} until status == "done". This is the pattern used by
OpenAI's batch API and most production serving systems.

POST /generate/sync is a convenience wrapper that does the polling
server-side. Useful for simple clients and load testing.
"""

import asyncio
import logging
from contextlib import asynccontextmanager
from typing import Optional

from fastapi import FastAPI, HTTPException
from fastapi.responses import JSONResponse
from pydantic import BaseModel, Field, field_validator

from config import config
from metrics import MetricsCollector
from model_executor import BatchingMode, ModelExecutor, QuantizationMode
from queue_manager import RequestQueue
from request import InferenceRequest, RequestStatus
from scheduler import get_scheduler
from scheduler_loop import SchedulerLoop

logger = logging.getLogger(__name__)

# ── Global server state ───────────────────────────────────────────────────────
# These are set up in the lifespan handler and injected into route handlers
# via dependency injection or module-level globals (simpler for a single process).

_queue: Optional[RequestQueue] = None
_loop: Optional[SchedulerLoop] = None
_metrics: Optional[MetricsCollector] = None
_executor: Optional[ModelExecutor] = None
_loop_task = None


# ── Lifespan (startup / shutdown) ─────────────────────────────────────────────

@asynccontextmanager
async def lifespan(app: FastAPI):
    global _queue, _loop, _metrics, _executor, _loop_task

    logger.info("Starting inference server...")

    _metrics = MetricsCollector()
    _queue = RequestQueue(maxsize=config.queue_maxsize)

    # Model executor (heavy — loads weights)
    _executor = ModelExecutor(
        model_name=config.model_name,
        quantization=QuantizationMode(config.quantization),
        batching_mode=BatchingMode(config.batching_mode),
        metrics=_metrics,
    )

    scheduler = get_scheduler(config.scheduler)

    _loop = SchedulerLoop(
        queue=_queue,
        executor=_executor,
        scheduler=scheduler,
    )

    # Start the scheduler loop as a background task
    _loop_task = asyncio.create_task(_loop.run())

    logger.info("Server ready.")
    yield

    # Shutdown
    logger.info("Shutting down...")
    _loop.stop()
    if _loop_task:
        _loop_task.cancel()
        try:
            await _loop_task
        except asyncio.CancelledError:
            pass
    _metrics.print_summary()
    logger.info("Shutdown complete.")


# ── App ───────────────────────────────────────────────────────────────────────

app = FastAPI(
    title="Mini LLM Inference Server",
    description=(
        "A systems-focused LLM inference server demonstrating continuous batching, "
        "request scheduling, and multi-user serving on a single GPU."
    ),
    version="1.0.0",
    lifespan=lifespan,
)


# ── Request/Response schemas ──────────────────────────────────────────────────

class GenerateRequest(BaseModel):
    prompt: str = Field(..., min_length=1, max_length=config.max_prompt_length)
    max_tokens: int = Field(
        default=config.default_max_tokens,
        ge=1,
        le=config.max_tokens_limit,
    )

    @field_validator("prompt")
    @classmethod
    def strip_prompt(cls, v):
        return v.strip()


class GenerateResponse(BaseModel):
    request_id: str
    status: str
    message: str = "Request queued. Poll /request/{request_id} for result."


class RequestStatusResponse(BaseModel):
    request_id: str
    status: str
    result: Optional[str] = None
    error: Optional[str] = None
    tokens_generated: int = 0
    ttft_sec: Optional[float] = None
    total_latency_sec: Optional[float] = None
    queue_wait_sec: Optional[float] = None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.post("/generate", response_model=GenerateResponse, status_code=202)
async def generate(req: GenerateRequest):
    """
    Submit a generation request.

    Returns immediately with a request_id.
    Poll GET /request/{request_id} to retrieve the result.

    Status 202 Accepted — request received but not yet processed.
    """
    inference_req = InferenceRequest(
        prompt=req.prompt,
        max_tokens=req.max_tokens,
    )
    await _queue.enqueue(inference_req)
    logger.debug(f"Enqueued {inference_req.request_id[:8]} | queue_depth={_queue.pending_count}")

    return GenerateResponse(
        request_id=inference_req.request_id,
        status="queued",
    )


@app.get("/request/{request_id}", response_model=RequestStatusResponse)
async def get_request_status(request_id: str):
    """
    Poll for the status and result of a previously submitted request.

    Returns status: "queued" | "processing" | "done" | "failed"
    """
    req = _queue.get_request(request_id)
    if req is None:
        raise HTTPException(status_code=404, detail=f"Request '{request_id}' not found.")

    return RequestStatusResponse(**req.to_dict())


@app.post("/generate/sync")
async def generate_sync(req: GenerateRequest, poll_interval: float = 0.1, timeout: float = 120.0):
    """
    Submit a request and wait for the result before returning.

    Useful for testing and simple clients that don't want to implement polling.
    Times out after `timeout` seconds (default 120s).

    Note: In production you'd use WebSockets or SSE for streaming instead.
    """
    inference_req = InferenceRequest(
        prompt=req.prompt,
        max_tokens=req.max_tokens,
    )
    await _queue.enqueue(inference_req)

    elapsed = 0.0
    while elapsed < timeout:
        await asyncio.sleep(poll_interval)
        elapsed += poll_interval
        if inference_req.status == RequestStatus.DONE:
            return JSONResponse(content=inference_req.to_dict())
        if inference_req.status == RequestStatus.FAILED:
            raise HTTPException(status_code=500, detail=inference_req.error)

    raise HTTPException(status_code=504, detail="Request timed out.")


@app.get("/metrics")
async def get_metrics():
    """Live metrics: latency, TTFT, throughput, batch stats."""
    return _metrics.summary()


@app.get("/health")
async def health():
    """Health check + current server configuration."""
    return {
        "status": "ok",
        "model": config.model_name,
        "batching_mode": config.batching_mode,
        "scheduler": config.scheduler,
        "quantization": config.quantization,
        "max_batch_size": config.max_batch_size,
        "queue_stats": _queue.stats,
        "device": _executor.device_info,
    }


@app.get("/")
async def root():
    return {
        "name": "Mini LLM Inference Server",
        "docs": "/docs",
        "health": "/health",
        "metrics": "/metrics",
    }
