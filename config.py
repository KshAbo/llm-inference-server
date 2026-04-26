"""
config.py — Central configuration for the inference server.

All tunables live here so nothing is hardcoded elsewhere.
Loaded once at startup; can be overridden via environment variables.
"""

import os
from dataclasses import dataclass


@dataclass
class ServerConfig:
    # ── Model ──────────────────────────────────────────────────────────────
    model_name: str = os.getenv(
        "MODEL_NAME", "TinyLlama/TinyLlama-1.1B-Chat-v1.0"
    )
    quantization: str = os.getenv("QUANTIZATION", "fp16")
    # Options: "none" | "fp16" | "int8" | "int4"

    # ── Batching ───────────────────────────────────────────────────────────
    batching_mode: str = os.getenv("BATCHING_MODE", "continuous")
    # Options: "static" | "continuous"

    max_batch_size: int = int(os.getenv("MAX_BATCH_SIZE", "4"))
    # Max requests per GPU forward pass. Keep ≤4 for 8 GB VRAM + TinyLlama.
    # Lower = less latency variance; Higher = more throughput.

    batch_timeout_sec: float = float(os.getenv("BATCH_TIMEOUT_SEC", "0.05"))
    # How long to wait for a batch to fill before processing what we have.
    # Lower = lower latency; Higher = larger average batch size (more throughput).

    # ── Scheduling ─────────────────────────────────────────────────────────
    scheduler: str = os.getenv("SCHEDULER", "fifo")
    # Options: "fifo" | "priority" | "round_robin"

    # ── Request limits ─────────────────────────────────────────────────────
    max_prompt_length: int = int(os.getenv("MAX_PROMPT_LENGTH", "512"))
    max_tokens_limit: int = int(os.getenv("MAX_TOKENS_LIMIT", "512"))
    default_max_tokens: int = int(os.getenv("DEFAULT_MAX_TOKENS", "128"))

    # ── Queue ──────────────────────────────────────────────────────────────
    queue_maxsize: int = int(os.getenv("QUEUE_MAXSIZE", "0"))
    # 0 = unbounded. In production, set a cap and return 503 when full.

    # ── Server ─────────────────────────────────────────────────────────────
    host: str = os.getenv("HOST", "0.0.0.0")
    port: int = int(os.getenv("PORT", "8000"))
    log_level: str = os.getenv("LOG_LEVEL", "info")


# Singleton — import this everywhere
config = ServerConfig()
