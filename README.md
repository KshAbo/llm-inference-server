# Mini LLM Inference Server

A compact LLM inference server focused on serving behavior: batching, scheduling, async request handling, and GPU-bound execution.

## Feature Spec Sheet

- Serving model: single-process, single-GPU inference service.
- API style: async request submission + polling, with optional sync endpoint.
- Queueing: decoupled ingress and execution using `asyncio.Queue`.
- Scheduling policies: FIFO, priority (shortest-job-first by `max_tokens`), round-robin.
- Batching modes: static and continuous.
- Execution backend: Hugging Face causal LM generation.
- Precision/quantization: `fp16`, `int8`, `int4` (model dependent).
- Metrics: TTFT, latency, throughput.
- Testability: unit tests for core orchestration logic (GPU not required).

---

## Architecture

```
Client(s)
   │  POST /generate
   ▼
┌──────────────────────────────────────────────────────┐
│  API Layer  (api.py / FastAPI)                       │
│  • Input validation                                  │
│  • Request creation                                  │
│  • Returns request_id immediately (async)            │
└──────────────────┬───────────────────────────────────┘
                   │ enqueue()
                   ▼
┌──────────────────────────────────────────────────────┐
│  Request Queue  (queue_manager.py)                   │
│  • asyncio.Queue — decouples API from execution      │
│  • Registry dict — O(1) status lookup by request_id  │
│  • dequeue_batch() — collects N items w/ timeout     │
└──────────────────┬───────────────────────────────────┘
                   │ dequeue_batch()
                   ▼
┌──────────────────────────────────────────────────────┐
│  Scheduler Loop  (scheduler_loop.py)                 │
│  • Runs as background asyncio task                   │
│  • Calls scheduler.select_batch() for ordering       │
│  • Dispatches to executor via thread pool            │
└────────────┬─────────────────────────────────────────┘
             │ select_batch()
             ▼
┌──────────────────────────────────────────────────────┐
│  Scheduler  (scheduler.py)                           │
│  • FIFO — arrival order, simplest                    │
│  • Priority — shortest-job-first on max_tokens       │
│  • RoundRobin — rotating pointer for fairness        │
└────────────┬─────────────────────────────────────────┘
             │ execute_batch()
             ▼
┌──────────────────────────────────────────────────────┐
│  Model Executor  (model_executor.py)                 │
│  • Owns model + tokenizer                            │
│  • Dispatches to static or continuous batcher        │
│  • Writes results back into InferenceRequest objects │
└────────────┬─────────────────────────────────────────┘
             │
      ┌──────┴──────┐
      ▼             ▼
┌───────────┐  ┌──────────────────────┐
│  Static   │  │  Continuous          │
│  Batcher  │  │  Batcher             │
│           │  │                      │
│ Pad all → │  │ Prefill all →        │
│ one pass  │  │ Decode step-by-step  │
│           │  │ Retire done seqs     │
└───────────┘  └──────────────────────┘
```

---

## Core Behavior Notes

### Prefill vs Decode phases

- **Prefill**: prompt tokens are processed together in one forward pass (compute-bound).
- **Decode**: one token per active sequence per step (memory-bandwidth-sensitive).
- Implementation location: `ContinuousBatcher` in `batcher.py`.

### Batching and GPU utilization

- Small batches under-utilize matrix compute resources.
- Larger batches improve arithmetic intensity by reusing model weights across more tokens/requests.
- Throughput generally increases with batch size until memory/latency limits are hit.

### Continuous vs Static batching

|               | Static                               | Continuous                             |
| ------------- | ------------------------------------ | -------------------------------------- |
| Batch starts  | When all N slots filled              | When any request arrives               |
| Batch ends    | When the *longest* sequence finishes | Each sequence retires independently    |
| GPU idle time | High (waiting for long sequences)    | Low (short sequences free their slots) |
| Complexity    | Simple                               | Higher (manual decode loop)            |

### KV Cache (conceptual)

KV cache stores key/value tensors from prior decode steps to avoid recomputation. Its size scales as:

```
KV cache ≈ 2 × num_layers × num_heads × head_dim × seq_len × batch_size × dtype_bytes
```

Example (TinyLlama, FP16, batch=4, seq=512):
≈ 2 × 22 × 32 × 64 × 512 × 4 × 2 bytes ≈ ~460 MB

Operational implication:
- Fits within 8 GB with 1B-class weights.
- Larger models/contexts require tighter memory strategy (quantization or paged KV approaches).

---

## File Structure

```
llm-inference-server/
├── main.py               # Entrypoint — starts uvicorn
├── config.py             # All tunables in one place
├── api.py                # FastAPI routes + lifespan
├── request.py            # InferenceRequest data model + lifecycle
├── queue_manager.py      # Thread-safe asyncio queue
├── scheduler.py          # FIFO / Priority / RoundRobin policies
├── scheduler_loop.py     # Background loop: dequeue → schedule → execute
├── batcher.py            # Static + Continuous batching engines
├── model_executor.py     # Model loading + batch dispatch
├── metrics.py            # TTFT, latency, throughput tracking
├── load_test.py          # Concurrent load test client
├── tests/
│   └── test_core.py      # Unit tests (no GPU required)
└── requirements.txt
```

---

## Setup & Running

### 1. Install dependencies

```bash
pip install -r requirements.txt
```

For INT8/INT4 quantization (Phi-2 or memory-constrained environments):
```bash
pip install bitsandbytes>=0.41.0
```

### 2. Start the server

```bash
# Default: TinyLlama, FP16, continuous batching, FIFO scheduler
python main.py

# Phi-2 with 4-bit quantization
MODEL_NAME=microsoft/phi-2 QUANTIZATION=int4 python main.py

# Static batching + priority scheduler for comparison
BATCHING_MODE=static SCHEDULER=priority python main.py
```

### 3. Make requests

```bash
# Async (recommended for production use)
curl -X POST http://localhost:8000/generate \
  -H "Content-Type: application/json" \
  -d '{"prompt": "Explain gradient descent.", "max_tokens": 100}'

# Returns: {"request_id": "...", "status": "queued", ...}

# Poll for result
curl http://localhost:8000/request/<request_id>

# Sync (blocks until done, great for testing)
curl -X POST http://localhost:8000/generate/sync \
  -H "Content-Type: application/json" \
  -d '{"prompt": "What is entropy?", "max_tokens": 50}'
```

### 4. Run load test

```bash
# 8 concurrent requests, 64 tokens each
python load_test.py --n 8 --max-tokens 64

# Sequential for latency baseline comparison
python load_test.py --n 8 --max-tokens 64 --mode sequential
```

### 5. Check metrics

```bash
curl http://localhost:8000/metrics
```

### 6. Run unit tests (no GPU required)

```bash
pytest tests/test_core.py -v
```

---

## Configuration Reference

| Env var             | Default                              | Effect                              |
| ------------------- | ------------------------------------ | ----------------------------------- |
| `MODEL_NAME`        | `TinyLlama/TinyLlama-1.1B-Chat-v1.0` | HuggingFace model ID                |
| `QUANTIZATION`      | `fp16`                               | `none` / `fp16` / `int8` / `int4`   |
| `BATCHING_MODE`     | `continuous`                         | `static` / `continuous`             |
| `SCHEDULER`         | `fifo`                               | `fifo` / `priority` / `round_robin` |
| `MAX_BATCH_SIZE`    | `4`                                  | Max requests per GPU pass           |
| `BATCH_TIMEOUT_SEC` | `0.05`                               | Batch assembly window (seconds)     |
| `MAX_TOKENS_LIMIT`  | `512`                                | Hard cap on max_tokens per request  |
| `PORT`              | `8000`                               | HTTP port                           |

---

## Design Tradeoffs

### Why asyncio.Queue instead of threading.Queue?

- API handlers and scheduler loop are asyncio-native.
- `asyncio.Queue` keeps producer/consumer flow non-blocking in the event loop.
- GPU generation is executed via `run_in_executor` because model calls are blocking.

### Why left-padding?

- Ensures each sequence aligns on generation position in batched decoding.
- Right-padding can misalign effective next-token positions across sequences.

### Why a single worker process?

- Target deployment is one GPU.
- Multi-process design would add IPC/shared-queue overhead.
- Single-process asyncio keeps HTTP concurrency while naturally serializing GPU access.

### BATCH_TIMEOUT_SEC tradeoff

- Lower value: lower queue wait, smaller average batches, lower throughput.
- Higher value: better batch fill and throughput, higher first-token wait.
- Tune against latency and throughput targets.
