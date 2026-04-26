"""
batcher.py — Batching engine (static + continuous batching).

Key concepts:
─────────────
1. Static batching   — pad all to longest, one model.generate() call.
2. Continuous batching — per-sequence token budgets enforced via a
   LogitsProcessor; short sequences retire independently without holding
   the batch hostage, modelling the core vLLM continuous batching insight.

Cache compatibility
───────────────────
Transformers >= 4.47 requires DynamicCache objects throughout. We use
model.generate() for both batchers and let Transformers manage KV cache.

LogitsProcessor call timing
────────────────────────────
In Transformers >= 4.40, LogitsProcessors may be called during the prefill
pass (once per prompt token) as well as during decode. We detect decode
phase by checking input_ids.shape[1] == 1 (single new token = decode step).
Prefill passes have input_ids.shape[1] == prompt_length > 1.
"""

import time
from typing import List, Optional

import torch
from transformers import LogitsProcessorList

from request import InferenceRequest


class BatchResult:
    def __init__(self):
        self.texts: List[str] = []
        self.token_counts: List[int] = []
        self.first_token_time: Optional[float] = None


def _tokenise(tokenizer, prompts, device):
    prepared_prompts = []
    for prompt in prompts:
        if hasattr(tokenizer, "apply_chat_template") and getattr(tokenizer, "chat_template", None):
            try:
                prepared_prompts.append(
                    tokenizer.apply_chat_template(
                        [{"role": "user", "content": prompt}],
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                )
                continue
            except Exception:
                # Fall back to raw prompt for non-chat-compatible tokenizers.
                pass

        prepared_prompts.append(prompt)

    tokenizer.padding_side = "left"
    return tokenizer(
        prepared_prompts,
        return_tensors="pt",
        padding=True,
        truncation=True,
        max_length=512,
    ).to(device)


# ── Static Batcher ────────────────────────────────────────────────────────────

class StaticBatcher:
    """
    Static batching: pad all prompts, run model.generate() once with
    max_new_tokens = max over the batch.

    Every sequence runs for global_max steps regardless of individual budgets —
    the GPU is idle for the extra steps on short-budget sequences. This is
    the inefficiency that continuous batching addresses.
    """

    def __init__(self, tokenizer, model, device="cuda"):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

    def run(self, requests: List[InferenceRequest]) -> BatchResult:
        result = BatchResult()
        if not requests:
            return result

        inputs = _tokenise(self.tokenizer, [r.prompt for r in requests], self.device)
        global_max = max(r.max_tokens for r in requests)
        eos_id = self.tokenizer.eos_token_id

        with torch.no_grad():
            result.first_token_time = time.monotonic()
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=global_max,
                do_sample=False,
                pad_token_id=eos_id,
            )

        for req in requests:
            req.mark_first_token()

        input_len = inputs["input_ids"].shape[1]
        for i, req in enumerate(requests):
            new_tokens = output_ids[i][input_len:].tolist()
            new_tokens = new_tokens[:req.max_tokens]
            while new_tokens and new_tokens[-1] == eos_id:
                new_tokens.pop()
            result.texts.append(self.tokenizer.decode(new_tokens, skip_special_tokens=True))
            result.token_counts.append(len(new_tokens))

        return result


# ── Continuous Batcher ────────────────────────────────────────────────────────

class ContinuousBatcher:
    """
    Continuous (per-sequence budget) batching.

    Each request has its own max_tokens. A LogitsProcessor retires sequences
    independently once they exhaust their budget, rather than running everyone
    to the batch maximum.

    Decode-phase detection
    ──────────────────────
    Transformers may invoke LogitsProcessors during prefill (prompt processing)
    in addition to decode steps. We must ignore prefill calls — only decode
    steps (where exactly one new token per sequence is being decided) should
    count against the token budget.

    A decode step is identified by: input_ids.shape[1] == 1
    (one token column = one new token being decided per sequence).
    Prefill passes have input_ids.shape[1] > 1 (the full prompt).
    """

    def __init__(self, tokenizer, model, device="cuda"):
        self.tokenizer = tokenizer
        self.model = model
        self.device = device

    def run(self, requests: List[InferenceRequest]) -> BatchResult:
        result = BatchResult()
        if not requests:
            return result

        n = len(requests)
        eos_id = self.tokenizer.eos_token_id
        max_tokens_each = [r.max_tokens for r in requests]
        global_max = max(max_tokens_each)

        inputs = _tokenise(self.tokenizer, [r.prompt for r in requests], self.device)

        # Shared mutable state for the processor
        step_counts = [0] * n       # decode tokens produced per sequence
        retired = [False] * n       # True once budget is exhausted
        ttft_done = [False]

        class PerSequenceBudgetProcessor:
            """
            Enforces per-sequence max_tokens by forcing EOS once a sequence
            exhausts its budget. Only fires logic on decode steps.
            """
            def __call__(self_inner, input_ids, scores):
                # ── Detect decode vs prefill ─────────────────────────────
                # During prefill, input_ids contains the full prompt (many
                # columns). During decode, input_ids has exactly 1 column
                # (the single new token being appended each step).
                # We only count tokens and retire sequences on decode steps.
                is_decode_step = (input_ids.shape[1] == 1)

                if not is_decode_step:
                    # Prefill pass — do not modify scores or count tokens
                    return scores

                # ── TTFT: first real decode step ─────────────────────────
                if not ttft_done[0]:
                    result.first_token_time = time.monotonic()
                    for req in requests:
                        req.mark_first_token()
                    ttft_done[0] = True

                # ── Per-sequence budget enforcement ──────────────────────
                for i in range(n):
                    if retired[i]:
                        # Sequence already retired — keep forcing EOS
                        scores[i] = torch.full_like(scores[i], float("-inf"))
                        scores[i, eos_id] = 0.0
                    else:
                        # Count this decode step as a generated token
                        step_counts[i] += 1
                        # Retire after producing max_tokens real tokens
                        # (next call will force EOS for this sequence)
                        if step_counts[i] >= max_tokens_each[i]:
                            retired[i] = True

                return scores

        with torch.no_grad():
            output_ids = self.model.generate(
                **inputs,
                max_new_tokens=global_max + 1,  # +1 gives retired seqs one EOS step
                do_sample=False,
                pad_token_id=eos_id,
                logits_processor=LogitsProcessorList([PerSequenceBudgetProcessor()]),
            )

        if not ttft_done[0]:
            result.first_token_time = time.monotonic()
            for req in requests:
                req.mark_first_token()

        # Decode: strip prompt prefix, trim to per-request budget, strip trailing EOS
        input_len = inputs["input_ids"].shape[1]
        for i in range(n):
            new_tokens = output_ids[i][input_len:].tolist()
            new_tokens = new_tokens[:max_tokens_each[i]]
            while new_tokens and new_tokens[-1] == eos_id:
                new_tokens.pop()
            result.texts.append(self.tokenizer.decode(new_tokens, skip_special_tokens=True))
            result.token_counts.append(len(new_tokens))

        return result