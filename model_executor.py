"""
model_executor.py — Model loading and execution engine.

Responsibilities:
  - Load the model and tokenizer onto the GPU (with optional quantization).
  - Own the batcher instances (static / continuous).
  - Accept a batch of InferenceRequests, run them, and write results back.

Hardware notes (RTX 4060, 8 GB VRAM)
──────────────────────────────────────
TinyLlama-1.1B in FP16 ≈ 2.2 GB weights + KV cache overhead.
  → Fits comfortably in 8 GB for batches up to ~4 at 200 tokens.

If you want to try Phi-2 (2.7B), enable 4-bit quantization:
  → load_in_4bit=True via BitsAndBytesConfig ≈ ~1.6 GB weights.

We expose a `QuantizationMode` enum so the server config can select at startup.
"""

import logging
import time
from enum import Enum
from typing import List

import torch
from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

from batcher import ContinuousBatcher, StaticBatcher
from metrics import MetricsCollector
from request import InferenceRequest

logger = logging.getLogger(__name__)


class QuantizationMode(str, Enum):
    NONE = "none"       # FP32 (don't use on 8 GB for anything > 1B)
    FP16 = "fp16"       # Half-precision — default for TinyLlama
    INT8 = "int8"       # bitsandbytes 8-bit
    INT4 = "int4"       # bitsandbytes 4-bit (NF4) — for Phi-2


class BatchingMode(str, Enum):
    STATIC = "static"
    CONTINUOUS = "continuous"


class ModelExecutor:
    """
    Owns the model, tokenizer, and batchers.
    `execute_batch()` is the single entry point called by the scheduler loop.
    """

    def __init__(
        self,
        model_name: str = "TinyLlama/TinyLlama-1.1B-Chat-v1.0",
        quantization: QuantizationMode = QuantizationMode.FP16,
        batching_mode: BatchingMode = BatchingMode.CONTINUOUS,
        metrics: MetricsCollector = None,
    ):
        self.model_name = model_name
        self.quantization = quantization
        self.batching_mode = batching_mode
        self.metrics = metrics or MetricsCollector()
        self.device = "cuda" if torch.cuda.is_available() else "cpu"

        logger.info(f"Initialising executor: model={model_name}, quant={quantization}, "
                    f"batching={batching_mode}, device={self.device}")

        self._load_model()
        self._build_batchers()

    # ── Model loading ─────────────────────────────────────────────────────────

    def _load_model(self):
        logger.info("Loading tokenizer...")
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

        logger.info(f"Loading model ({self.quantization})...")
        load_kwargs = {"device_map": "auto"}

        if self.quantization == QuantizationMode.FP16:
            load_kwargs["torch_dtype"] = torch.float16

        elif self.quantization == QuantizationMode.INT8:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(load_in_8bit=True)

        elif self.quantization == QuantizationMode.INT4:
            load_kwargs["quantization_config"] = BitsAndBytesConfig(
                load_in_4bit=True,
                bnb_4bit_compute_dtype=torch.float16,
                bnb_4bit_use_double_quant=True,
                bnb_4bit_quant_type="nf4",
            )

        self.model = AutoModelForCausalLM.from_pretrained(
            self.model_name, **load_kwargs
        )
        self.model.eval()

        vram = torch.cuda.memory_allocated() / 1e9 if self.device == "cuda" else 0
        logger.info(f"Model loaded. VRAM used: {vram:.2f} GB")

    def _build_batchers(self):
        self._static_batcher = StaticBatcher(self.tokenizer, self.model, self.device)
        self._continuous_batcher = ContinuousBatcher(self.tokenizer, self.model, self.device)

    # ── Execution entry point ─────────────────────────────────────────────────

    def execute_batch(self, requests: List[InferenceRequest]) -> None:
        """
        Run one batch of requests through the model and write results back
        into each InferenceRequest object.

        Called synchronously from the scheduler loop (runs in a thread pool
        so it doesn't block the asyncio event loop).
        """
        if not requests:
            return

        batch_start = time.monotonic()

        for req in requests:
            req.mark_processing()

        try:
            if self.batching_mode == BatchingMode.STATIC:
                batcher = self._static_batcher
            else:
                batcher = self._continuous_batcher

            batch_result = batcher.run(requests)

            for i, req in enumerate(requests):
                text = batch_result.texts[i] if i < len(batch_result.texts) else ""
                tokens = batch_result.token_counts[i] if i < len(batch_result.token_counts) else 0
                req.mark_done(result=text, tokens_generated=tokens)
                self.metrics.record_request(req)

        except Exception as e:
            logger.exception(f"Batch execution failed: {e}")
            for req in requests:
                if req.status != req.status.DONE:
                    req.mark_failed(str(e))

        finally:
            batch_latency = time.monotonic() - batch_start
            total_tokens = sum(r.tokens_generated for r in requests)
            self.metrics.record_batch(
                batch_size=len(requests),
                latency_sec=batch_latency,
                tokens=total_tokens,
            )
            vram = torch.cuda.memory_allocated() / 1e9 if self.device == "cuda" else 0
            logger.debug(
                f"Batch done: size={len(requests)}, "
                f"latency={batch_latency:.2f}s, "
                f"tokens={total_tokens}, "
                f"VRAM={vram:.2f}GB"
            )

    @property
    def device_info(self) -> dict:
        info = {"device": self.device}
        if self.device == "cuda":
            info["gpu_name"] = torch.cuda.get_device_name(0)
            info["vram_total_gb"] = round(torch.cuda.get_device_properties(0).total_memory / 1e9, 2)
            info["vram_used_gb"] = round(torch.cuda.memory_allocated() / 1e9, 2)
        return info
